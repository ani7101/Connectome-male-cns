"""Wiring transformations (Rungs 1-5), Besag-Clifford draws, and lesions."""

from collections import Counter, defaultdict
import hashlib
import logging
import math
from typing import Any, Callable

import numpy as np
import scipy.sparse

from connectome.types import Connectome

logger = logging.getLogger(__name__)


def wiring_fingerprint(conn: Connectome) -> str:
    """Return a deterministic SHA-256 hex digest of the connectome wiring."""
    h, W = hashlib.sha256(), conn.W
    h.update(np.asarray(W.shape, dtype=np.int64).tobytes())
    for arr in (W.data, W.indices, W.indptr, conn.neuron_ids, conn.signs):
        h.update(str(arr.dtype).encode("ascii"))
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def _clone(conn: Connectome, W: scipy.sparse.csr_matrix, meta_update: dict[str, Any]) -> Connectome:
    return Connectome(
        W=W, neuron_ids=conn.neuron_ids, signs=conn.signs, regions=conn.regions,
        cell_types=conn.cell_types, sides=conn.sides, coords=conn.coords,
        meta={**dict(conn.meta), **meta_update},
    )


def _split_edges(W: scipy.sparse.csr_matrix) -> tuple[np.ndarray, ...]:
    coo = W.tocoo()
    nz = coo.data != 0
    r, c, w = coo.row[nz].astype(np.int64), coo.col[nz].astype(np.int64), coo.data[nz]
    diag = r == c
    return r[diag], c[diag], w[diag], r[~diag], c[~diag], w[~diag]


def _build_csr(N: int, r: np.ndarray, c: np.ndarray, w: np.ndarray, dtype: Any) -> scipy.sparse.csr_matrix:
    W = scipy.sparse.csr_matrix((w.astype(dtype, copy=False), (r, c)), shape=(N, N), dtype=dtype)
    W.eliminate_zeros()
    W.sort_indices()
    return W


def _sample_distinct(rng: np.random.Generator, high: int, size: int) -> np.ndarray:
    if size == 0:
        return np.empty(0, dtype=np.int64)
    if size > high:
        raise ValueError(f"Cannot sample {size} distinct positions from {high} slots")
    if high <= 2_000_000:
        return rng.choice(high, size=size, replace=False).astype(np.int64)
    seen: set[int] = set()
    while len(seen) < size:
        for v in rng.integers(0, high, size=int((size - len(seen)) * 1.15) + 16, dtype=np.int64).tolist():
            seen.add(v)
            if len(seen) == size:
                break
    return np.fromiter(seen, dtype=np.int64, count=size)


def _rewire_sample_shuffle(conn: Connectome, rng: np.random.Generator, by_sign: bool, **kwargs: Any) -> tuple[scipy.sparse.csr_matrix, dict[str, Any]]:
    """Sample distinct off-diagonal positions globally (Rung 1) or per sign class (Rung 2)."""
    _ = kwargs
    N = conn.W.shape[0]
    dr, dc, dw, _, oc, ow = _split_edges(conn.W)
    groups = ([(np.flatnonzero(conn.signs == s).astype(np.int64), ow[conn.signs[oc] == s]) for s in np.unique(conn.signs)]
              if by_sign else [(np.arange(N, dtype=np.int64), ow)])
    parts = []
    for cols_g, ow_g in groups:
        if len(ow_g) == 0:
            continue
        idx = _sample_distinct(rng, len(cols_g) * (N - 1), len(ow_g))
        nc_g, nr_raw = cols_g[idx // (N - 1)], idx % (N - 1)
        parts.append((nr_raw + (nr_raw >= nc_g), nc_g, ow_g[rng.permutation(len(ow_g))]))
    nr = np.concatenate([dr] + [p[0] for p in parts])
    nc = np.concatenate([dc] + [p[1] for p in parts])
    nw = np.concatenate([dw] + [p[2] for p in parts])
    logger.debug("sample_shuffle by_sign=%s N=%d off_edges=%d self_loops=%d", by_sign, N, len(ow), len(dw))
    return _build_csr(N, nr, nc, nw, conn.W.dtype), {"swaps_attempted": 0, "swaps_accepted": 0}


_SWAP_CHUNK_SIZE = 65536


def _resolve_spatial(
    conn: Connectome, or_: np.ndarray, oc: np.ndarray, radius: Any
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    if conn.coords is None:
        raise ValueError("rung5_spatial_swap requires conn.coords, got None")
    N, coords = conn.W.shape[0], np.asarray(conn.coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[0] != N:
        raise ValueError(f"Expected conn.coords shape ({N}, D), got {coords.shape}")
    with np.errstate(invalid="ignore"):
        dists = np.linalg.norm(coords[or_] - coords[oc], axis=1) if len(or_) else np.empty(0, dtype=np.float64)
    valid_dist = np.isfinite(dists)
    if radius is None:
        if not np.any(valid_dist):
            logger.warning(
                "rung5_spatial_swap: no edges with finite coordinates; setting radius=0.0 and keeping all edges fixed"
            )
            radius = 0.0
        else:
            finite_dists = dists[valid_dist]
            radius = float(np.percentile(finite_dists, 90))
            if radius == 0.0:
                radius = float(np.max(finite_dists))
    radius = float(radius)
    if not math.isfinite(radius) or radius < 0.0:
        raise ValueError(f"radius must be finite and non-negative, got {radius}")
    return coords, radius, dists, valid_dist


def _bucket_swap_step(conn: Connectome, rng: np.random.Generator, use_regions: bool, use_spatial: bool, **kwargs: Any) -> tuple[scipy.sparse.csr_matrix, dict[str, Any]]:
    """Run equal-bucket reversible edge swaps for Rungs 3, 4, or 5."""
    N = conn.W.shape[0]
    dr, dc, dw, or_, oc, ow = _split_edges(conn.W)
    if use_spatial:
        coords, radius, dists, valid_dist = _resolve_spatial(conn, or_, oc, kwargs.get("radius"))
        r_lim = radius + 1e-12 * max(1.0, radius)
        native_ok = (valid_dist & (dists <= r_lim)) if len(ow) else np.empty(0, dtype=bool)
    else:
        coords, radius, r_lim = None, None, None
        native_ok = np.ones(len(ow), dtype=bool)
    _, reg = np.unique(conn.regions, return_inverse=True) if use_regions else (None, None)
    keys = list(zip(ow.tolist(), reg[oc].tolist(), reg[or_].tolist())) if use_regions else ow.tolist()
    if coords is not None and r_lim is not None:
        r2_bound = r_lim * r_lim
        xyz = coords.tolist()  # Plain floats: per-swap NumPy calls dominated rung 5 on large graphs.

        def in_r(a: int, b: int) -> bool:
            pa, pb = xyz[a], xyz[b]
            d2 = sum((u - v) * (u - v) for u, v in zip(pa, pb))
            return d2 <= r2_bound  # NaN compares False, so missing coordinates never swap.
    else:
        def in_r(a: int, b: int) -> bool:
            return True

    occ = {int(r) * N + int(c) for r, c in zip(or_.tolist(), oc.tolist())}
    fixed_idxs = np.flatnonzero(~native_ok).tolist()
    groups: dict[Any, list[int]] = defaultdict(list)
    for idx in np.flatnonzero(native_ok).tolist():
        groups[keys[idx]].append(idx)
    buckets = []
    for idxs in groups.values():
        if len(idxs) < 2:
            fixed_idxs.extend(idxs)
        else:
            buckets.append((or_[idxs].tolist(), oc[idxs].tolist(), ow[idxs]))

    pair_counts = [len(b[0]) * (len(b[0]) - 1) // 2 for b in buckets]
    total_pairs = sum(pair_counts)
    raw_budget = kwargs.get("max_attempts", kwargs.get("n_swaps"))
    n_attempts = int(raw_budget) if raw_budget is not None else (max(100, 10 * len(ow)) if total_pairs else 0)
    if n_attempts < 0:
        raise ValueError(f"Swap budget must be non-negative, got {n_attempts}")
    n_attempts = n_attempts if total_pairs else 0
    logger.debug("bucket_swaps: buckets=%d swappable=%d pairs=%d attempts=%d radius=%s", len(groups), len(buckets), total_pairs, n_attempts, radius)

    accepted = 0
    if n_attempts > 0:
        probs = np.asarray(pair_counts, dtype=np.float64) / total_pairs
        sizes = np.asarray([len(b[0]) for b in buckets], dtype=np.int64)
        with np.errstate(invalid="ignore"):
            for start in range(0, n_attempts, _SWAP_CHUNK_SIZE):
                chunk = min(_SWAP_CHUNK_SIZE, n_attempts - start)
                # Draw each chunk's bucket and ordered edge pair in vectorized form; the
                # accept/reject pass below stays sequential because swaps change occupancy.
                b_arr = rng.choice(len(buckets), size=chunk, p=probs)
                n_b = sizes[b_arr]
                i_arr = np.minimum((rng.random(chunk) * n_b).astype(np.int64), n_b - 1)
                j_arr = np.minimum((rng.random(chunk) * (n_b - 1)).astype(np.int64), n_b - 2)
                j_arr += j_arr >= i_arr
                for b_idx, i, j in zip(b_arr.tolist(), i_arr.tolist(), j_arr.tolist()):
                    br, bc, _ = buckets[b_idx]
                    r1, c1, r2, c2 = br[i], bc[i], br[j], bc[j]
                    k1, k2 = r1 * N + c2, r2 * N + c1
                    if r1 == r2 or c1 == c2 or r1 == c2 or r2 == c1 or k1 in occ or k2 in occ or not (in_r(r1, c2) and in_r(r2, c1)):
                        continue
                    occ.difference_update((r1 * N + c1, r2 * N + c2))
                    occ.update((k1, k2))
                    bc[i], bc[j] = c2, c1
                    accepted += 1

    f_idx = np.asarray(fixed_idxs, dtype=np.int64)
    nr = np.concatenate([dr, or_[f_idx]] + [np.asarray(b[0], dtype=np.int64) for b in buckets])
    nc = np.concatenate([dc, oc[f_idx]] + [np.asarray(b[1], dtype=np.int64) for b in buckets])
    nw = np.concatenate([dw, ow[f_idx]] + [b[2] for b in buckets])
    info: dict[str, Any] = {"swaps_attempted": n_attempts, "swaps_accepted": accepted}
    if radius is not None:
        info["radius"] = radius
    return _build_csr(N, nr, nc, nw, conn.W.dtype), info


REWIRING_MODES: dict[str, Callable[..., tuple[scipy.sparse.csr_matrix, dict[str, Any]]]] = {
    "standard": lambda c, r, **kw: (c.W.copy(), {"swaps_attempted": 0, "swaps_accepted": 0}),
    "rung1_full_shuffle": lambda c, r, **kw: _rewire_sample_shuffle(c, r, False, **kw),
    "rung2_sign_shuffle": lambda c, r, **kw: _rewire_sample_shuffle(c, r, True, **kw),
    "rung3_degree_strength_swap": lambda c, r, **kw: _bucket_swap_step(c, r, False, False, **kw),
    "rung4_region_swap": lambda c, r, **kw: _bucket_swap_step(c, r, True, False, **kw),
    "rung5_spatial_swap": lambda c, r, **kw: _bucket_swap_step(c, r, True, True, **kw),
}


def rewire(conn: Connectome, mode: str, seed: int = 0, **kwargs: Any) -> Connectome:
    """Apply a wiring transformation mode and return a new Connectome."""
    if mode not in REWIRING_MODES:
        raise ValueError(f"Unknown rewiring mode {mode!r}; expected one of {sorted(REWIRING_MODES)}")
    W_new, info = REWIRING_MODES[mode](conn, np.random.default_rng(seed), **kwargs)
    out = _clone(conn, W_new, {"mode": mode, "seed": int(seed), **info})
    logger.info("rewire mode=%s N=%d nnz=%d self_loops=%d swaps=%d/%d fp=%s", mode, conn.W.shape[0], out.W.nnz,
                int(np.count_nonzero(conn.W.diagonal())), info["swaps_accepted"], info["swaps_attempted"], wiring_fingerprint(out)[:12])
    return out


def make_exchangeable_draws(conn: Connectome, mode: str, n_draws: int, seed: int = 0, **kwargs: Any) -> list[Connectome]:
    """Generate Besag-Clifford exchangeable hub-sampled wiring draws."""
    if n_draws < 1:
        raise ValueError(f"n_draws must be >= 1, got {n_draws}")
    if mode == "rung5_spatial_swap" and kwargs.get("radius") is None:
        raise ValueError("make_exchangeable_draws with mode='rung5_spatial_swap' requires a prespecified 'radius'")
    rng = np.random.default_rng(seed)
    hub = rewire(conn, mode, seed=int(rng.integers(0, 2**31 - 1)), **kwargs)
    draws = [rewire(hub, mode, seed=int(s), **kwargs) for s in rng.integers(0, 2**31 - 1, size=n_draws).tolist()]
    logger.info("make_exchangeable_draws mode=%s n_draws=%d seed=%d hub_fp=%s", mode, n_draws, seed, wiring_fingerprint(hub)[:12])
    return draws


def apply_lesion(conn: Connectome, mask: np.ndarray, mode: str = "outgoing") -> Connectome:
    """Zero outgoing, incoming, or both edges for masked neurons on the whole wiring."""
    N, mask_arr = conn.W.shape[0], np.asarray(mask)
    if mask_arr.dtype != np.bool_ or mask_arr.shape != (N,):
        raise ValueError(f"mask must be boolean with shape ({N},), got {mask_arr.dtype} {mask_arr.shape}")
    if mode not in {"outgoing", "incoming", "both"}:
        raise ValueError(f"mode must be 'outgoing', 'incoming', or 'both', got {mode!r}")
    keep, coo = ~mask_arr, conn.W.tocoo()
    edge_keep = keep[coo.col] if mode == "outgoing" else (keep[coo.row] if mode == "incoming" else keep[coo.row] & keep[coo.col])
    W_new = _build_csr(N, coo.row[edge_keep], coo.col[edge_keep], coo.data[edge_keep], conn.W.dtype)
    removed = int(conn.W.nnz - W_new.nnz)
    out = _clone(conn, W_new, {"lesion_mode": mode, "lesion_neurons": int(mask_arr.sum()), "lesion_edges_removed": removed})
    logger.info("apply_lesion mode=%s neurons=%d edges_removed=%d nnz=%d fp=%s",
                mode, int(mask_arr.sum()), removed, out.W.nnz, wiring_fingerprint(out)[:12])
    return out


def _degree_bins(deg: np.ndarray) -> np.ndarray:
    """Assign quartile degree bins while preserving high-degree tails when quantiles coincide."""
    n = len(deg)
    if n == 0 or int(deg.min()) == int(deg.max()):
        return np.zeros(n, dtype=np.int64)
    q = np.unique(np.quantile(deg, [0.0, 0.25, 0.5, 0.75, 1.0]))
    deg_max = float(deg.max())
    if len(q) <= 2:
        uniq = np.unique(deg)
        cuts = np.unique(np.quantile(uniq, [0.25, 0.5, 0.75])) if len(uniq) > 2 else np.array([0.5 * (float(deg.min()) + deg_max)])
    else:
        cuts = q[1:-1]
        if len(q) < 5 and len(top_vals := np.unique(deg[deg >= cuts[-1]])) > 1:
            cuts = np.append(cuts, 0.5 * (float(top_vals[-2]) + deg_max))
    return np.searchsorted(cuts, deg, side="right")


def make_matched_random_mask(
    conn: Connectome,
    target_mask: np.ndarray,
    seed: int = 0,
    strict: bool = False,
    return_info: bool = False,
    allow_overlap: bool = False,
    exclude: np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, dict[str, int]]:
    """Sample a boolean mask matching target_mask count and (region, degree-bin) strata.

    `exclude` marks cells the control may never use (e.g. readout neurons).
    """
    N, target = conn.W.shape[0], np.asarray(target_mask)
    if target.dtype != np.bool_ or target.shape != (N,):
        raise ValueError(f"target_mask must be boolean with shape ({N},), got {target.dtype} {target.shape}")
    k_target = int(target.sum())
    if k_target == 0:
        empty = np.zeros(N, dtype=bool)
        info = {"exact_matches": 0, "region_mismatches": 0, "degree_bin_mismatches": 0, "max_bin_distance": 0, "target_overlap": 0}
        return (empty, info) if return_info else empty
    n_non_target = int((~target).sum())
    if k_target > n_non_target and not allow_overlap:
        raise ValueError(
            f"Disjoint matched control is infeasible: target has {k_target} neurons "
            f"but only {n_non_target} non-target neurons exist; pass allow_overlap=True if target reuse is intended"
        )

    rng = np.random.default_rng(seed)
    coo = conn.W.tocoo()
    nz = coo.data != 0
    deg = np.bincount(coo.row[nz], minlength=N) + np.bincount(coo.col[nz], minlength=N)
    bins = _degree_bins(deg)
    selected, available = np.zeros(N, dtype=bool), ~target
    if exclude is not None:
        excl = np.asarray(exclude)
        if excl.dtype != np.bool_ or excl.shape != (N,):
            raise ValueError(f"exclude must be boolean with shape ({N},)")
        available &= ~excl

    def _draw(pool_mask: np.ndarray, k: int) -> np.ndarray:
        pool = np.flatnonzero(pool_mask)
        take = min(k, len(pool))
        if take <= 0:
            return np.empty(0, dtype=np.int64)
        chosen = rng.choice(pool, size=take, replace=False)
        selected[chosen], available[chosen] = True, False
        return chosen

    shortfalls: dict[tuple[str, int], int] = {}
    exact_matches = 0
    for reg in np.unique(conn.regions[target]):
        reg_str, reg_mask = str(reg), conn.regions == reg
        for b in np.unique(bins[target & reg_mask]):
            b_int = int(b)
            need = int(np.sum(target & reg_mask & (bins == b_int)))
            taken = len(_draw(available & reg_mask & (bins == b_int), need))
            exact_matches += taken
            if taken < need:
                shortfalls[(reg_str, b_int)] = need - taken

    region_mismatches = degree_bin_mismatches = max_bin_distance = 0
    max_d = int(bins.max()) if N else 0

    for d in range(1, max_d + 1):
        for (reg_str, b_int), need in list(shortfalls.items()):
            if need <= 0:
                continue
            if taken := len(_draw(available & (conn.regions == reg_str) & (np.abs(bins - b_int) == d), need)):
                degree_bin_mismatches += taken
                max_bin_distance = max(max_bin_distance, d)
                shortfalls[(reg_str, b_int)] -= taken

    for d in range(0, max_d + 1):
        for (reg_str, b_int), need in list(shortfalls.items()):
            if need <= 0:
                continue
            if taken := len(_draw(available & (np.abs(bins - b_int) == d), need)):
                region_mismatches += taken
                if d > 0:
                    degree_bin_mismatches += taken
                    max_bin_distance = max(max_bin_distance, d)
                shortfalls[(reg_str, b_int)] -= taken

    if allow_overlap:
        for (reg_str, b_int), need in list(shortfalls.items()):
            if need <= 0:
                continue
            chosen = _draw(~selected, need)
            for u in chosen.tolist():
                if str(conn.regions[u]) != reg_str:
                    region_mismatches += 1
                if (dist := abs(int(bins[u]) - b_int)) > 0:
                    degree_bin_mismatches += 1
                    max_bin_distance = max(max_bin_distance, dist)
            shortfalls[(reg_str, b_int)] -= len(chosen)

    target_overlap = int(np.sum(selected & target))
    info = {
        "exact_matches": exact_matches,
        "region_mismatches": region_mismatches,
        "degree_bin_mismatches": degree_bin_mismatches,
        "max_bin_distance": max_bin_distance,
        "target_overlap": target_overlap,
    }
    if exact_matches < k_target or target_overlap > 0:
        logger.warning(
            "make_matched_random_mask fallback mismatch: exact=%d/%d region_mismatches=%d degree_bin_mismatches=%d max_bin_distance=%d target_overlap=%d",
            exact_matches, k_target, region_mismatches, degree_bin_mismatches, max_bin_distance, target_overlap,
        )
        if strict:
            raise ValueError(
                f"make_matched_random_mask strict mode failed: exact={exact_matches}/{k_target}, "
                f"region_mismatches={region_mismatches}, degree_bin_mismatches={degree_bin_mismatches}, target_overlap={target_overlap}"
            )
    logger.info("make_matched_random_mask count=%d seed=%d exact=%d/%d target_overlap=%d", int(selected.sum()), seed, exact_matches, k_target, target_overlap)
    return (selected, info) if return_info else selected


def wiring_diagnostics(orig: Connectome, rewired: Connectome) -> dict[str, Any]:
    """Compute structural, strength, multiset, region-pair, and turnover diagnostics."""
    if orig.W.shape != rewired.W.shape:
        raise ValueError(f"Shape mismatch: {orig.W.shape} != {rewired.W.shape}")
    N = orig.W.shape[0]
    co, cr = orig.W.tocoo(), rewired.W.tocoo()
    nzo, nzr = co.data != 0, cr.data != 0
    in_o, out_o = np.bincount(co.row[nzo], minlength=N), np.bincount(co.col[nzo], minlength=N)
    in_r, out_r = np.bincount(cr.row[nzr], minlength=N), np.bincount(cr.col[nzr], minlength=N)
    sm_ok = np.array_equal(orig.signs, rewired.signs) and all(
        np.array_equal(np.sort(co.data[nzo][orig.signs[co.col[nzo]] == s]), np.sort(cr.data[nzr][rewired.signs[cr.col[nzr]] == s]))
        for s in np.unique(np.concatenate([orig.signs, rewired.signs]))
    )
    reg_o = Counter(zip(orig.regions[co.col[nzo]].tolist(), orig.regions[co.row[nzo]].tolist()))
    reg_r = Counter(zip(rewired.regions[cr.col[nzr]].tolist(), rewired.regions[cr.row[nzr]].tolist()))
    eo = {(int(r), int(c), float(w)) for r, c, w in zip(co.row[nzo].tolist(), co.col[nzo].tolist(), co.data[nzo].tolist())}
    er = {(int(r), int(c), float(w)) for r, c, w in zip(cr.row[nzr].tolist(), cr.col[nzr].tolist(), cr.data[nzr].tolist())}
    turnover = 0.0 if (not eo and not er) else float(1.0 - len(eo & er) / max(len(eo), len(er)))
    return {
        "nnz_orig": int(orig.W.nnz), "nnz_rewired": int(rewired.W.nnz),
        "self_loops_preserved": bool(np.array_equal(orig.W.diagonal(), rewired.W.diagonal())),
        "max_in_degree_diff": int(np.max(np.abs(in_o - in_r))) if N else 0,
        "max_out_degree_diff": int(np.max(np.abs(out_o - out_r))) if N else 0,
        "max_in_strength_diff": float(np.max(np.abs(np.asarray(orig.W.sum(axis=1, dtype=np.float64)).ravel() - np.asarray(rewired.W.sum(axis=1, dtype=np.float64)).ravel()))) if N else 0.0,
        "max_out_strength_diff": float(np.max(np.abs(np.asarray(orig.W.sum(axis=0, dtype=np.float64)).ravel() - np.asarray(rewired.W.sum(axis=0, dtype=np.float64)).ravel()))) if N else 0.0,
        "sign_multiset_preserved": bool(sm_ok),
        "region_pair_counts_preserved": bool(reg_o == reg_r),
        "edge_turnover_fraction": turnover,
        "fingerprint": wiring_fingerprint(rewired),
    }
