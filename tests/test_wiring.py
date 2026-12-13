"""Standalone unit tests for src/connectome/wiring.py (Layer 1B)."""

import ast
import logging
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse

from connectome.types import Connectome
from connectome.wiring import (
    REWIRING_MODES,
    apply_lesion,
    make_exchangeable_draws,
    make_matched_random_mask,
    rewire,
    wiring_diagnostics,
    wiring_fingerprint,
)


def _make_rich_connectome(seed: int = 0, with_coords: bool = True) -> Connectome:
    """Build a sparse, unequal-weight, multi-sign, multi-region connectome with self-loops."""
    rng = np.random.default_rng(seed)
    N = 36
    regions = np.array(["MB"] * 12 + ["LH"] * 12 + ["OL"] * 12)
    signs = np.tile(np.array([1, -1, 0], dtype=np.int8), N // 3)
    cell_types = np.array([f"CT_{i % 6}" for i in range(N)])
    neuron_ids = np.arange(1000, 1000 + N, dtype=np.int64)
    sides = np.array(["L" if i % 2 == 0 else "R" for i in range(N)])

    # Cluster coordinates per region, with wide spread inside each region so Rung 5 filters long pairs
    coords = None
    if with_coords:
        centers = np.array([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [0.0, 50.0, 0.0]], dtype=np.float32)
        coords = np.zeros((N, 3), dtype=np.float32)
        for idx in range(N):
            reg_i = idx // 12
            # Half neurons near cluster core, half far away to create short vs long intra-region pairs
            offset = (2.0 if (idx % 4) < 2 else 18.0) * rng.normal(size=3)
            coords[idx] = centers[reg_i] + offset.astype(np.float32)

    # Construct sparse edges with repeated unequal weights within (weight, src_reg, dst_reg) buckets
    rows, cols, vals = [], [], []
    # Native self-loops across +1, -1, 0 signs
    for i in (0, 1, 2, 12, 13, 14):
        rows.append(i); cols.append(i); vals.append(1.25 if signs[i] >= 0 else -1.25)

    weight_levels = [0.5, 1.5, 2.5]
    occupied = set(zip(rows, cols))
    # Add within-region and cross-region edges favoring short pairs when coords exist
    for src_reg in range(3):
        for dst_reg in range(3):
            if (src_reg + dst_reg) % 2 == 1 and src_reg != dst_reg:
                continue  # keep some region-pairs empty so Rung 3 breaks region map
            src_nodes = list(range(src_reg * 12, (src_reg + 1) * 12))
            dst_nodes = list(range(dst_reg * 12, (dst_reg + 1) * 12))
            for w_base in weight_levels:
                added = 0
                for _ in range(120):
                    if added >= 6:
                        break
                    c = int(rng.choice(src_nodes))
                    r = int(rng.choice(dst_nodes))
                    if r == c or (r, c) in occupied:
                        continue
                    if coords is not None and added < 4 and np.linalg.norm(coords[r] - coords[c]) > 15.0:
                        continue
                    w = w_base if signs[c] == 1 else (-w_base if signs[c] == -1 else 0.75 * w_base)
                    rows.append(r); cols.append(c); vals.append(w)
                    occupied.add((r, c))
                    added += 1

    W = scipy.sparse.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(N, N))
    return Connectome(
        W=W, neuron_ids=neuron_ids, signs=signs, regions=regions,
        cell_types=cell_types, sides=sides, coords=coords, meta={"source": "synthetic_test"},
    )


def _edge_set(conn: Connectome, off_diag_only: bool = False) -> set[tuple[int, int]]:
    coo = conn.W.tocoo()
    return {
        (int(r), int(c))
        for r, c, w in zip(coo.row.tolist(), coo.col.tolist(), coo.data.tolist())
        if w != 0.0 and (not off_diag_only or r != c)
    }


def test_layer1_boundary_and_no_reference_imports() -> None:
    src = Path(__file__).resolve().parents[1] / "src" / "connectome" / "wiring.py"
    text = src.read_text(encoding="utf-8")
    assert "reference" not in text.lower()
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("connectome"):
            assert node.module == "connectome.types"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("connectome") or alias.name == "connectome.types"


def test_standard_mode_and_immutability() -> None:
    conn = _make_rich_connectome(seed=1)
    fp0 = wiring_fingerprint(conn)
    out = rewire(conn, "standard", seed=7)
    assert out is not conn
    assert out.meta["mode"] == "standard"
    assert out.meta["source"] == "synthetic_test"
    assert wiring_fingerprint(out) == fp0
    diag = wiring_diagnostics(conn, out)
    assert diag["edge_turnover_fraction"] == 0.0
    assert diag["self_loops_preserved"] is True
    assert diag["max_in_degree_diff"] == 0
    assert diag["max_out_strength_diff"] == 0.0


def test_unknown_mode_raises() -> None:
    conn = _make_rich_connectome(seed=0)
    with pytest.raises(ValueError, match="Unknown rewiring mode"):
        rewire(conn, "nonexistent_rung", seed=0)


def test_rung1_full_shuffle_occupies_empty_slots_and_keeps_self_loops() -> None:
    conn = _make_rich_connectome(seed=2)
    orig_off = _edge_set(conn, off_diag_only=True)
    r1 = rewire(conn, "rung1_full_shuffle", seed=11)
    r1_same = rewire(conn, "rung1_full_shuffle", seed=11)
    r1_diff = rewire(conn, "rung1_full_shuffle", seed=12)

    assert wiring_fingerprint(r1) == wiring_fingerprint(r1_same)
    assert wiring_fingerprint(r1) != wiring_fingerprint(r1_diff)
    diag = wiring_diagnostics(conn, r1)
    assert diag["nnz_orig"] == diag["nnz_rewired"]
    assert diag["self_loops_preserved"] is True
    assert diag["edge_turnover_fraction"] > 0.0
    # Must occupy previously empty off-diagonal slots
    new_off = _edge_set(r1, off_diag_only=True)
    assert len(new_off - orig_off) > 0
    # Global off-diagonal weight multiset is preserved
    co, cr = conn.W.tocoo(), r1.W.tocoo()
    assert np.array_equal(np.sort(co.data[co.row != co.col]), np.sort(cr.data[cr.row != cr.col]))


def test_rung2_sign_shuffle_preserves_per_sign_multisets_and_slots() -> None:
    conn = _make_rich_connectome(seed=3)
    orig_off = _edge_set(conn, off_diag_only=True)
    r2 = rewire(conn, "rung2_sign_shuffle", seed=21)
    diag = wiring_diagnostics(conn, r2)
    assert diag["nnz_orig"] == diag["nnz_rewired"]
    assert diag["self_loops_preserved"] is True
    assert diag["sign_multiset_preserved"] is True
    assert diag["edge_turnover_fraction"] > 0.0
    new_off = _edge_set(r2, off_diag_only=True)
    assert len(new_off - orig_off) > 0
    # Verify Rung 1 is genuinely looser (breaks per-sign multiset on mixed-sign graphs)
    r1 = rewire(conn, "rung1_full_shuffle", seed=21)
    assert wiring_diagnostics(conn, r1)["sign_multiset_preserved"] is False


def test_rung3_degree_strength_swap_preserves_unequal_weight_margins() -> None:
    conn = _make_rich_connectome(seed=4)
    r3 = rewire(conn, "rung3_degree_strength_swap", seed=31, n_swaps=400)
    diag = wiring_diagnostics(conn, r3)
    assert r3.meta["swaps_attempted"] == 400
    assert r3.meta["swaps_accepted"] > 0
    assert diag["nnz_orig"] == diag["nnz_rewired"]
    assert diag["self_loops_preserved"] is True
    assert diag["max_in_degree_diff"] == 0
    assert diag["max_out_degree_diff"] == 0
    assert diag["max_in_strength_diff"] < 1e-6
    assert diag["max_out_strength_diff"] < 1e-6
    assert diag["sign_multiset_preserved"] is True
    assert diag["edge_turnover_fraction"] > 0.0
    # Rung 3 can cross region boundaries, breaking macro region-pair counts
    assert diag["region_pair_counts_preserved"] is False


def test_rung4_region_swap_preserves_region_pairs_and_rung3() -> None:
    conn = _make_rich_connectome(seed=5)
    r4 = rewire(conn, "rung4_region_swap", seed=41, n_swaps=400)
    diag = wiring_diagnostics(conn, r4)
    assert r4.meta["swaps_accepted"] > 0
    assert diag["self_loops_preserved"] is True
    assert diag["max_in_degree_diff"] == 0
    assert diag["max_out_degree_diff"] == 0
    assert diag["max_in_strength_diff"] < 1e-6
    assert diag["max_out_strength_diff"] < 1e-6
    assert diag["sign_multiset_preserved"] is True
    assert diag["region_pair_counts_preserved"] is True
    assert diag["edge_turnover_fraction"] > 0.0


def test_rung5_spatial_swap_requires_coords_and_enforces_radius() -> None:
    no_coords = _make_rich_connectome(seed=6, with_coords=False)
    with pytest.raises(ValueError, match="coords"):
        rewire(no_coords, "rung5_spatial_swap", seed=0)

    conn = _make_rich_connectome(seed=6, with_coords=True)
    # Default radius (None)
    r5_auto = rewire(conn, "rung5_spatial_swap", seed=51, n_swaps=500)
    assert "radius" in r5_auto.meta and r5_auto.meta["radius"] > 0.0
    diag_auto = wiring_diagnostics(conn, r5_auto)
    assert diag_auto["region_pair_counts_preserved"] is True
    assert diag_auto["max_in_degree_diff"] == 0
    assert diag_auto["max_out_degree_diff"] == 0
    assert diag_auto["max_in_strength_diff"] < 1e-6
    assert diag_auto["max_out_strength_diff"] < 1e-6

    # Tight explicit radius blocks long-distance swaps while permitting short swaps
    radius = 25.0
    r5 = rewire(conn, "rung5_spatial_swap", seed=52, radius=radius, n_swaps=800)
    assert r5.meta["swaps_accepted"] > 0
    diag = wiring_diagnostics(conn, r5)
    assert diag["region_pair_counts_preserved"] is True
    assert diag["max_in_strength_diff"] < 1e-6
    assert diag["max_out_strength_diff"] < 1e-6
    added_edges = _edge_set(r5, off_diag_only=True) - _edge_set(conn, off_diag_only=True)
    assert len(added_edges) > 0
    for r, c in added_edges:
        dist = float(np.linalg.norm(conn.coords[r] - conn.coords[c]))
        assert dist <= radius + 1e-6


def test_exchangeable_draws_determinism_and_non_degeneracy() -> None:
    conn = _make_rich_connectome(seed=7)
    with pytest.raises(ValueError, match="n_draws"):
        make_exchangeable_draws(conn, "rung1_full_shuffle", n_draws=0)
    with pytest.raises(ValueError, match="radius"):
        make_exchangeable_draws(conn, "rung5_spatial_swap", n_draws=4, seed=99)

    for mode in REWIRING_MODES:
        kw: dict[str, object] = {"n_swaps": 150} if "swap" in mode else {}
        if mode == "rung5_spatial_swap":
            kw["radius"] = 25.0
        d1 = make_exchangeable_draws(conn, mode, n_draws=4, seed=99, **kw)
        d2 = make_exchangeable_draws(conn, mode, n_draws=4, seed=99, **kw)
        assert len(d1) == 4
        assert [wiring_fingerprint(x) for x in d1] == [wiring_fingerprint(x) for x in d2]
        if mode == "rung5_spatial_swap":
            assert {x.meta["radius"] for x in d1} == {25.0}
        if mode != "standard":
            assert len({wiring_fingerprint(x) for x in d1}) > 1

    # Verify exchangeability rank distribution under Rung 3 stationary null is non-degenerate
    g_null = rewire(conn, "rung3_degree_strength_swap", seed=10, n_swaps=400)
    ranks = []
    for s in range(15):
        draws = make_exchangeable_draws(g_null, "rung3_degree_strength_swap", n_draws=9, seed=s, n_swaps=200)
        stat = lambda g: float((g.W @ g.W).diagonal().sum())
        t0, ts = stat(g_null), [stat(d) for d in draws]
        ranks.append(sum(tb >= t0 for tb in ts))
    assert len(set(ranks)) >= 3


def test_apply_lesion_modes_and_whole_wiring_first_order() -> None:
    conn = _make_rich_connectome(seed=8)
    N = conn.W.shape[0]
    mask = np.zeros(N, dtype=bool)
    mask[[0, 1, 2, 12, 13]] = True

    with pytest.raises(ValueError, match="mask"):
        apply_lesion(conn, np.array([1, 0] * (N // 2), dtype=np.int64))
    with pytest.raises(ValueError, match="mode"):
        apply_lesion(conn, mask, mode="invalid")

    l_out = apply_lesion(conn, mask, mode="outgoing")
    l_in = apply_lesion(conn, mask, mode="incoming")
    l_both = apply_lesion(conn, mask, mode="both")
    assert np.all(l_out.W.toarray()[:, mask] == 0.0)
    assert np.all(l_in.W.toarray()[mask, :] == 0.0)
    assert np.all(l_both.W.toarray()[:, mask] == 0.0) and np.all(l_both.W.toarray()[mask, :] == 0.0)
    assert 0.0 not in l_both.W.data

    # Whole-wiring-first: rewire -> apply_lesion preserves lesion zeroing on rewired graph
    rew_then_les = apply_lesion(rewire(conn, "rung3_degree_strength_swap", seed=3, n_swaps=200), mask, mode="outgoing")
    assert np.all(rew_then_les.W.toarray()[:, mask] == 0.0)
    # Rewiring AFTER lesioning would re-populate masked columns via Rung 1
    les_then_r1 = rewire(apply_lesion(conn, mask, mode="outgoing"), "rung1_full_shuffle", seed=3)
    assert np.any(les_then_r1.W.toarray()[:, mask] != 0.0)


def test_make_matched_random_mask_stratification_and_fallback() -> None:
    conn = _make_rich_connectome(seed=9)
    N = conn.W.shape[0]
    with pytest.raises(ValueError, match="target_mask"):
        make_matched_random_mask(conn, np.ones(N - 1, dtype=bool))

    assert not np.any(make_matched_random_mask(conn, np.zeros(N, dtype=bool)))
    all_ones = np.ones(N, dtype=bool)
    with pytest.raises(ValueError, match="allow_overlap=True"):
        make_matched_random_mask(conn, all_ones)
    m_all, info_all = make_matched_random_mask(conn, all_ones, allow_overlap=True, return_info=True)
    assert np.all(m_all)
    assert info_all["target_overlap"] == N

    target = np.zeros(N, dtype=bool)
    target[[0, 1, 12, 13, 24]] = True
    m1 = make_matched_random_mask(conn, target, seed=42)
    m2 = make_matched_random_mask(conn, target, seed=42)
    assert np.array_equal(m1, m2)
    assert m1.dtype == np.bool_ and m1.shape == (N,)
    assert int(m1.sum()) == int(target.sum())
    assert not np.any(m1 & target)
    # Region counts match when enough non-target neurons exist in each region
    for reg in ("MB", "LH", "OL"):
        assert int(np.sum(m1 & (conn.regions == reg))) == int(np.sum(target & (conn.regions == reg)))

    # Fallback when an entire region is targeted (0 available non-target neurons in MB)
    full_mb = conn.regions == "MB"
    m_fb = make_matched_random_mask(conn, full_mb, seed=7)
    assert int(m_fb.sum()) == int(full_mb.sum())
    assert not np.any(m_fb & full_mb)
    # Infeasible disjoint control (>50% of neurons targeted) rejects by default; allow_overlap=True reports overlap
    majority = conn.regions != "OL"
    with pytest.raises(ValueError, match="allow_overlap=True"):
        make_matched_random_mask(conn, majority, seed=8)
    m_maj, info_maj = make_matched_random_mask(conn, majority, seed=8, allow_overlap=True, return_info=True)
    assert int(m_maj.sum()) == int(majority.sum())
    assert info_maj["target_overlap"] == int(majority.sum()) - int((~majority).sum())


def test_logging_and_diagnostics_keys(caplog: pytest.LogCaptureFixture) -> None:
    conn = _make_rich_connectome(seed=10)
    with caplog.at_level(logging.DEBUG, logger="connectome.wiring"):
        r5 = rewire(conn, "rung5_spatial_swap", seed=1, n_swaps=50)
        _ = make_exchangeable_draws(conn, "rung3_degree_strength_swap", n_draws=2, seed=1, n_swaps=20)
        mask = np.zeros(conn.W.shape[0], dtype=bool)
        mask[:3] = True
        _ = apply_lesion(r5, mask, mode="both")
        _ = make_matched_random_mask(conn, mask, seed=1)

    msgs = [rec.getMessage() for rec in caplog.records]
    assert any("rewire mode=rung5_spatial_swap" in m and "fp=" in m for m in msgs)
    assert any("bucket_swaps:" in m and "radius=" in m for m in msgs)
    assert any("apply_lesion mode=both" in m and "edges_removed=" in m for m in msgs)
    assert any("make_exchangeable_draws" in m for m in msgs)
    assert any("make_matched_random_mask" in m for m in msgs)

    diag = wiring_diagnostics(conn, r5)
    expected_keys = {
        "nnz_orig", "nnz_rewired", "self_loops_preserved",
        "max_in_degree_diff", "max_out_degree_diff",
        "max_in_strength_diff", "max_out_strength_diff",
        "sign_multiset_preserved", "region_pair_counts_preserved",
        "edge_turnover_fraction", "fingerprint",
    }
    assert set(diag.keys()) == expected_keys
    assert len(diag["fingerprint"]) == 64


def test_rung5_spatial_swap_partial_and_all_nonfinite_coords(caplog: pytest.LogCaptureFixture) -> None:
    conn = _make_rich_connectome(seed=12, with_coords=True)
    assert conn.coords is not None
    N = conn.W.shape[0]

    # Partial NaN/Inf coords: mark one third of neurons non-finite
    partial_coords = conn.coords.copy()
    bad_nodes = {0, 3, 6, 12, 15, 24}
    for idx in bad_nodes:
        partial_coords[idx] = [np.nan, 0.0, 0.0] if idx % 2 == 0 else [np.inf, 0.0, 0.0]
    partial_conn = Connectome(
        W=conn.W, neuron_ids=conn.neuron_ids, signs=conn.signs, regions=conn.regions,
        cell_types=conn.cell_types, sides=conn.sides, coords=partial_coords, meta=dict(conn.meta),
    )

    r5_partial = rewire(partial_conn, "rung5_spatial_swap", seed=5, n_swaps=600)
    assert np.isfinite(r5_partial.meta["radius"]) and r5_partial.meta["radius"] > 0.0
    assert r5_partial.meta["swaps_accepted"] > 0
    diag = wiring_diagnostics(partial_conn, r5_partial)
    assert diag["max_in_degree_diff"] == 0
    assert diag["max_out_degree_diff"] == 0
    assert diag["region_pair_counts_preserved"] is True

    # Edges touching any non-finite coordinate neuron must remain completely fixed
    orig_off = _edge_set(partial_conn, off_diag_only=True)
    new_off = _edge_set(r5_partial, off_diag_only=True)
    orig_bad = {(r, c) for r, c in orig_off if r in bad_nodes or c in bad_nodes}
    new_bad = {(r, c) for r, c in new_off if r in bad_nodes or c in bad_nodes}
    assert orig_bad == new_bad
    # Explicit radius on partial NaN coords also keeps non-finite edges fixed
    r5_exp = rewire(partial_conn, "rung5_spatial_swap", seed=6, radius=25.0, n_swaps=400)
    assert {(r, c) for r, c in _edge_set(r5_exp, off_diag_only=True) if r in bad_nodes or c in bad_nodes} == orig_bad

    # All NaN coords: logs warning, sets radius=0.0, keeps all edges fixed
    all_nan_coords = np.full((N, 3), np.nan, dtype=np.float32)
    all_nan_conn = Connectome(
        W=conn.W, neuron_ids=conn.neuron_ids, signs=conn.signs, regions=conn.regions,
        cell_types=conn.cell_types, sides=conn.sides, coords=all_nan_coords, meta=dict(conn.meta),
    )
    with caplog.at_level(logging.WARNING, logger="connectome.wiring"):
        r5_nan = rewire(all_nan_conn, "rung5_spatial_swap", seed=7, n_swaps=200)
    assert r5_nan.meta["radius"] == 0.0
    assert r5_nan.meta["swaps_accepted"] == 0
    assert wiring_fingerprint(r5_nan) == wiring_fingerprint(all_nan_conn)
    assert any(rec.levelno == logging.WARNING and "finite" in rec.getMessage() for rec in caplog.records)


def test_matched_random_mask_nearest_bin_strict_and_info(caplog: pytest.LogCaptureFixture) -> None:
    # Build 12 neurons across 2 regions (R0: 0..7, R1: 8..11) with exact total degrees:
    # R0: [0, 0, 2, 2, 4, 4, 6, 6] -> bins [0, 0, 1, 1, 2, 2, 3, 3]
    # R1: [0, 2, 4, 6]             -> bins [0, 1, 2, 3]
    N = 12
    edges = [
        (2, 2), (3, 3), (9, 9),
        (4, 4), (5, 5), (4, 5), (5, 4),
        (10, 10), (10, 11), (11, 10),
        (6, 6), (7, 7), (6, 7), (7, 6), (6, 11), (11, 6), (7, 11), (11, 7),
    ]
    rows = [r for r, _ in edges]
    cols = [c for _, c in edges]
    W = scipy.sparse.csr_matrix((np.ones(len(edges), dtype=np.float32), (rows, cols)), shape=(N, N))
    regions = np.array(["R0"] * 8 + ["R1"] * 4)
    conn = Connectome(
        W=W,
        neuron_ids=np.arange(N, dtype=np.int64),
        signs=np.ones(N, dtype=np.int8),
        regions=regions,
        cell_types=np.array(["T"] * N),
    )

    # Exact match: target 1 neuron in (R0, bin 0) -> matches another (R0, bin 0) neuron
    exact_target = np.zeros(N, dtype=bool)
    exact_target[0] = True
    m_exact, info_exact = make_matched_random_mask(conn, exact_target, seed=0, strict=True, return_info=True)
    assert int(m_exact.sum()) == 1
    assert info_exact == {"exact_matches": 1, "region_mismatches": 0, "degree_bin_mismatches": 0, "max_bin_distance": 0, "target_overlap": 0}

    # Nearest-bin same-region fallback (a): target ALL bin-0 neurons in R0 (neurons 0 and 1).
    # R0 still has bins 1, 2, 3 available; R1 has bin 0 available, so stage (a) must prefer R0 bin 1 over R1 bin 0.
    same_reg_fb = np.zeros(N, dtype=bool)
    same_reg_fb[[0, 1]] = True
    with pytest.raises(ValueError, match="strict"):
        make_matched_random_mask(conn, same_reg_fb, seed=1, strict=True)
    with caplog.at_level(logging.WARNING, logger="connectome.wiring"):
        m_a, info_a = make_matched_random_mask(conn, same_reg_fb, seed=1, return_info=True)
    assert int(m_a.sum()) == 2
    assert np.all(conn.regions[m_a] == "R0")
    assert set(np.flatnonzero(m_a).tolist()) == {2, 3}
    assert info_a["exact_matches"] == 0
    assert info_a["region_mismatches"] == 0
    assert info_a["degree_bin_mismatches"] == 2
    assert info_a["max_bin_distance"] == 1
    assert any(rec.levelno == logging.WARNING and "fallback" in rec.getMessage() for rec in caplog.records)

    # Cross-region fallback (b): target all R1 neurons (8..11) -> must draw matching degree bins from R0
    full_r1 = regions == "R1"
    m_b, info_b = make_matched_random_mask(conn, full_r1, seed=2, return_info=True)
    assert int(m_b.sum()) == 4
    assert not np.any(m_b & full_r1)
    assert info_b["region_mismatches"] == 4
    assert info_b["degree_bin_mismatches"] == 0
    assert info_b["max_bin_distance"] == 0

    # Global remaining fallback (c): >50% targeted -> raises by default, allow_overlap=True reports target_overlap
    majority = np.arange(N) < 9
    with pytest.raises(ValueError, match="allow_overlap=True"):
        make_matched_random_mask(conn, majority, seed=3)
    with pytest.raises(ValueError, match="strict"):
        make_matched_random_mask(conn, majority, seed=3, strict=True, allow_overlap=True)
    m_c, info_c = make_matched_random_mask(conn, majority, seed=3, return_info=True, allow_overlap=True)
    assert int(m_c.sum()) == 9
    assert info_c["exact_matches"] < 9
    assert info_c["target_overlap"] == 6


def test_matched_random_mask_high_degree_tail_bin_preservation() -> None:
    # 18-neuron single-region star: hub (node 0) has degree 17, 17 leaves have degree 1 ([1]*17 + [17])
    n_star = 18
    rows = list(range(1, n_star))
    cols = [0] * (n_star - 1)
    W_star = scipy.sparse.csr_matrix((np.ones(n_star - 1, dtype=np.float32), (rows, cols)), shape=(n_star, n_star))
    star_conn = Connectome(
        W=W_star,
        neuron_ids=np.arange(n_star, dtype=np.int64),
        signs=np.ones(n_star, dtype=np.int8),
        regions=np.array(["OL"] * n_star),
        cell_types=np.array(["T"] * n_star),
    )
    hub_mask = np.zeros(n_star, dtype=bool)
    hub_mask[0] = True
    with pytest.raises(ValueError, match="strict"):
        make_matched_random_mask(star_conn, hub_mask, seed=0, strict=True)
    m_star, info_star = make_matched_random_mask(star_conn, hub_mask, seed=0, return_info=True)
    assert int(m_star.sum()) == 1 and not m_star[0]
    assert info_star == {
        "exact_matches": 0,
        "region_mismatches": 0,
        "degree_bin_mismatches": 1,
        "max_bin_distance": 1,
        "target_overlap": 0,
    }

    # Collapsed multi-tier quartiles ([1]*11 + [2]*10 + [17]): hub (deg 17) must not merge with deg-2 nodes
    n_tail = 22
    t_rows = [21] * 17
    t_cols = list(range(17))
    extra_edges = [(11, 12), (13, 14), (15, 16), (17, 18), (18, 19), (19, 20), (20, 17)]
    t_rows.extend(r for r, _ in extra_edges)
    t_cols.extend(c for _, c in extra_edges)
    W_tail = scipy.sparse.csr_matrix((np.ones(len(t_rows), dtype=np.float32), (t_rows, t_cols)), shape=(n_tail, n_tail))
    tail_conn = Connectome(
        W=W_tail,
        neuron_ids=np.arange(n_tail, dtype=np.int64),
        signs=np.ones(n_tail, dtype=np.int8),
        regions=np.array(["OL"] * n_tail),
        cell_types=np.array(["T"] * n_tail),
    )
    tail_hub = np.zeros(n_tail, dtype=bool)
    tail_hub[21] = True
    with pytest.raises(ValueError, match="strict"):
        make_matched_random_mask(tail_conn, tail_hub, seed=0, strict=True)
    m_tail, info_tail = make_matched_random_mask(tail_conn, tail_hub, seed=0, return_info=True)
    assert int(m_tail.sum()) == 1 and not m_tail[21]
    assert info_tail["exact_matches"] == 0
    assert info_tail["degree_bin_mismatches"] == 1
    assert info_tail["target_overlap"] == 0


def test_explicit_zero_degree_handling_and_chunked_swaps(monkeypatch: pytest.MonkeyPatch) -> None:
    import connectome.wiring as wiring_mod

    conn = _make_rich_connectome(seed=14)
    N = conn.W.shape[0]
    # Build manually so explicit zeros stay in W.data
    coo = conn.W.tocoo()
    W_explicit = scipy.sparse.csr_matrix(
        (
            np.concatenate([coo.data, np.zeros(20, dtype=np.float32)]),
            (np.concatenate([coo.row, np.zeros(20, dtype=np.int32)]), np.concatenate([coo.col, np.arange(10, 30, dtype=np.int32)])),
        ),
        shape=(N, N),
    )
    conn_z = Connectome(
        W=W_explicit, neuron_ids=conn.neuron_ids, signs=conn.signs, regions=conn.regions,
        cell_types=conn.cell_types, sides=conn.sides, coords=conn.coords, meta=dict(conn.meta),
    )
    # Bypass FrozenCSRMatrix zero-elimination in test fixture so W.data truly holds explicit zeros
    object.__setattr__(conn_z, "W", W_explicit)
    assert np.any(conn_z.W.data == 0.0)
    # wiring_diagnostics compares nonzero degrees against clean Rung 3 rewire
    r3 = rewire(conn_z, "rung3_degree_strength_swap", seed=3, n_swaps=100)
    diag = wiring_diagnostics(conn_z, r3)
    assert diag["max_in_degree_diff"] == 0
    assert diag["max_out_degree_diff"] == 0

    # make_matched_random_mask ignores explicit zeros when computing degree bins:
    # nonzero degrees [0, 1, 2, 5] -> bins [0, 1, 2, 3]; neuron 0 has 5 explicit zeros and 0 nonzero edges
    W_deg = scipy.sparse.csr_matrix(
        (
            np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            (np.array([0, 0, 0, 1, 2, 2, 3, 1, 3], dtype=np.int32), np.array([1, 2, 3, 0, 0, 3, 2, 3, 3], dtype=np.int32)),
        ),
        shape=(4, 4),
    )
    c_deg = Connectome(
        W=W_deg,
        neuron_ids=np.arange(4, dtype=np.int64),
        signs=np.ones(4, dtype=np.int8),
        regions=np.array(["R"] * 4),
        cell_types=np.array(["T"] * 4),
    )
    object.__setattr__(c_deg, "W", W_deg)
    assert np.any(c_deg.W.data == 0.0)
    # Neuron 3 is uniquely in bin 3 (nonzero degree 5); neuron 0 is in bin 0 (nonzero degree 0 despite 5 explicit zeros)
    t3 = np.zeros(4, dtype=bool)
    t3[3] = True
    with pytest.raises(ValueError, match="strict"):
        make_matched_random_mask(c_deg, t3, seed=0, strict=True)

    # Chunked swap loop runs across multiple chunks with small chunk size
    monkeypatch.setattr(wiring_mod, "_SWAP_CHUNK_SIZE", 17)
    r3_chunked = rewire(conn, "rung3_degree_strength_swap", seed=19, n_swaps=100)
    assert r3_chunked.meta["swaps_attempted"] == 100
    assert r3_chunked.meta["swaps_accepted"] > 0
    assert wiring_diagnostics(conn, r3_chunked)["max_in_strength_diff"] < 1e-6


def test_empty_wiring_diagnostics_zero_turnover() -> None:
    empty_W = scipy.sparse.csr_matrix((6, 6), dtype=np.float32)
    c1 = Connectome(
        W=empty_W, neuron_ids=np.arange(6, dtype=np.int64), signs=np.ones(6, dtype=np.int8),
        regions=np.array(["R"] * 6), cell_types=np.array(["T"] * 6),
    )
    c2 = rewire(c1, "rung1_full_shuffle", seed=0)
    diag = wiring_diagnostics(c1, c2)
    assert diag["edge_turnover_fraction"] == 0.0
    assert diag["max_in_degree_diff"] == 0
    assert diag["max_out_degree_diff"] == 0

    zero_N_W = scipy.sparse.csr_matrix((0, 0), dtype=np.float32)
    c0 = Connectome(
        W=zero_N_W, neuron_ids=np.empty(0, dtype=np.int64), signs=np.empty(0, dtype=np.int8),
        regions=np.empty(0, dtype=str), cell_types=np.empty(0, dtype=str),
    )
    assert wiring_diagnostics(c0, c0)["edge_turnover_fraction"] == 0.0


@pytest.mark.parametrize("mode,kwargs", [("rung3_degree_strength_swap", {}), ("rung4_region_swap", {}),
                                         ("rung5_spatial_swap", {"radius": 0.7})])
def test_swap_kernel_detailed_balance(mode: str, kwargs: dict) -> None:
    """One-swap moves x -> y and y -> x are equally likely, so the chain is reversible.

    Besag-Clifford exchangeability (make_exchangeable_draws) relies on this property.
    """
    from collections import Counter

    rng = np.random.default_rng(3)
    n = 7
    edges = rng.random((n, n)) < 0.45
    np.fill_diagonal(edges, False)
    signs = np.array([1, 1, -1, 1, -1, 1, 1])
    x = Connectome(scipy.sparse.csr_matrix(edges * signs), np.arange(n), signs.astype(np.int8),
                   np.array(list("AABABBA")), np.full(n, "cell"), coords=rng.random((n, 3)))
    fx, k = wiring_fingerprint(x), 3000

    def one_step(g):
        counts, graphs = Counter(), {}
        for s in range(k):
            out = rewire(g, mode, seed=s, max_attempts=1, **kwargs)
            f = wiring_fingerprint(out)
            counts[f] += 1
            graphs.setdefault(f, out)
        return counts, graphs

    forward, graphs = one_step(x)
    moves = sorted((f for f in forward if f != fx), key=lambda f: -forward[f])[:3]
    assert moves, "the kernel never moved"
    for f in moves:
        back = one_step(graphs[f])[0][fx]
        assert back > 0
        assert abs(forward[f] - back) <= 4 * np.sqrt(forward[f] + back)
