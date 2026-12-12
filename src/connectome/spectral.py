"""Erdos-Renyi baselines, graph eigenspectra, and activation spectral theory (Layer 3B)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import scipy.sparse
import scipy.sparse.linalg

from connectome.types import Connectome, PairedSimResult, SimResult

logger = logging.getLogger(__name__)
MAX_DENSE_N = 2048


def _sample_distinct(rng: np.random.Generator, high: int, size: int) -> np.ndarray:
    """Sample `size` distinct integers from `[0, high)` without replacement."""
    if size == 0:
        return np.empty(0, dtype=np.int64)
    if high <= 2_000_000:
        return rng.choice(high, size=size, replace=False).astype(np.int64)
    seen: set[int] = set()
    while len(seen) < size:
        for val in rng.integers(0, high, size=int((size - len(seen)) * 1.15) + 16, dtype=np.int64).tolist():
            seen.add(val)
            if len(seen) == size:
                break
    return np.fromiter(seen, dtype=np.int64, count=size)


def erdos_renyi_baseline(conn: Connectome, seed: int = 0) -> Connectome:
    """Construct a matched directed Erdos-Renyi G(N, p) connectome with zero diagonal."""
    if not isinstance(conn, Connectome):
        raise TypeError(f"Expected Connectome, got {type(conn).__name__}")
    n, coo = conn.W.shape[0], conn.W.tocoo()
    off_w = coo.data[(coo.row != coo.col) & (coo.data != 0)]
    n_off, n_slots = int(off_w.size), n * (n - 1)
    p = float(n_off / n_slots) if (n > 1 and n_off > 0) else 0.0
    m_sampled = 0
    w_er = scipy.sparse.csr_matrix((n, n), dtype=conn.W.dtype)
    if p > 0.0:
        rng = np.random.default_rng(seed)
        m_sampled = int(rng.binomial(n_slots, p))
        if m_sampled > 0:
            idx = _sample_distinct(rng, n_slots, m_sampled)
            cols, rows_raw = idx // (n - 1), idx % (n - 1)
            rows = rows_raw + (rows_raw >= cols)
            weights = off_w[rng.integers(0, n_off, size=m_sampled)].astype(conn.W.dtype, copy=False)
            w_er = scipy.sparse.csr_matrix((weights, (rows, cols)), shape=(n, n), dtype=conn.W.dtype)
            w_er.eliminate_zeros()
            w_er.sort_indices()
    logger.info("erdos_renyi_baseline N=%d n_off=%d p=%.6g sampled=%d seed=%d", n, n_off, p, m_sampled, seed)
    return Connectome(
        W=w_er, neuron_ids=conn.neuron_ids, signs=conn.signs, regions=conn.regions,
        cell_types=conn.cell_types, sides=conn.sides, coords=conn.coords,
        meta={**dict(conn.meta), "mode": "erdos_renyi", "p": p, "seed": int(seed)},
    )


def _off_diag_stats(mat: scipy.sparse.csr_matrix | np.ndarray) -> tuple[float, float, float, float]:
    """Return `(p, mean_entry, var_entry, var_sym)` over off-diagonal matrix slots."""
    n = mat.shape[0]
    if n < 2:
        return 0.0, 0.0, 0.0, 0.0
    n_slots = n * (n - 1)
    if scipy.sparse.issparse(mat):
        w_off = mat.tocsr().astype(np.float64) - scipy.sparse.diags(mat.diagonal().astype(np.float64), format="csr")
        w_off.eliminate_zeros()
        n_off, sum_w, sum_w2, sum_wwt = int(w_off.nnz), float(w_off.sum()), float(w_off.power(2).sum()), float(w_off.multiply(w_off.T).sum())
    else:
        arr, mask = np.asarray(mat, dtype=np.float64), ~np.eye(n, dtype=bool)
        vals = arr[mask]
        n_off, sum_w, sum_w2 = int(np.count_nonzero(vals)), float(vals.sum()), float(np.square(vals).sum())
        sum_wwt = float(np.sum(np.where(mask, arr * arr.T, 0.0)))
    mean_e = sum_w / n_slots
    return float(n_off / n_slots), mean_e, max(0.0, sum_w2 / n_slots - mean_e ** 2), max(0.0, (0.5 * sum_w2 + 0.5 * sum_wwt) / n_slots - mean_e ** 2)


def _arpack_top(mat: scipy.sparse.csr_matrix, k: int, seed: int, singular: bool) -> tuple[np.ndarray, bool]:
    """Compute top-`k` eigenvalues or singular values via ARPACK with bounded dense fallback."""
    n = mat.shape[0]
    dtype = np.float64 if singular else np.complex128
    if mat.nnz == 0:
        return np.zeros(k, dtype=dtype), True
    v0 = np.random.default_rng(seed).standard_normal(n)
    fn = scipy.sparse.linalg.svds if singular else scipy.sparse.linalg.eigs
    for kw in ({"k": k, "which": "LM", "v0": v0},
               {"k": k, "which": "LM", "v0": v0, "ncv": min(n - 1, max(4 * k + 1, 40)), "maxiter": max(2000, 20 * n), "tol": 1e-6}):
        try:
            if singular:
                return np.sort(np.asarray(fn(mat, return_singular_vectors=False, **kw), dtype=np.float64))[::-1][:k], True
            vals = fn(mat, **kw)[0]
            return vals[np.argsort(np.abs(vals))[::-1]][:k], True
        except (scipy.sparse.linalg.ArpackNoConvergence, scipy.sparse.linalg.ArpackError) as exc:
            logger.debug("ARPACK %s failed (N=%d, k=%d): %s", "svds" if singular else "eigs", n, k, exc)
    if n > MAX_DENSE_N:
        logger.warning("ARPACK %s did not converge (N=%d > MAX_DENSE_N=%d, k=%d); returning NaNs without dense fallback",
                       "svds" if singular else "eigs", n, MAX_DENSE_N, k)
        return np.full(k, np.nan, dtype=dtype), False
    logger.warning("Falling back to dense %s for N=%d, k=%d", "svd" if singular else "eigvals", n, k)
    dense = mat.toarray()
    if singular:
        return np.linalg.svd(dense, compute_uv=False)[:k], True
    vals = np.linalg.eigvals(dense)
    return vals[np.argsort(np.abs(vals))[::-1]][:k], True


def _algebraic_connectivity(mat: scipy.sparse.csr_matrix | np.ndarray, seed: int) -> tuple[float, bool]:
    """Compute second-smallest eigenvalue of symmetrized unsigned Laplacian."""
    n = mat.shape[0]
    if n < 2:
        return 0.0, True
    if not scipy.sparse.issparse(mat) or n <= min(512, MAX_DENSE_N):
        arr = mat.toarray().astype(np.float64) if scipy.sparse.issparse(mat) else np.asarray(mat, dtype=np.float64)
        a_sym = 0.5 * (np.abs(arr) + np.abs(arr).T)
        return float(max(0.0, np.linalg.eigvalsh(np.diag(a_sym.sum(axis=1)) - a_sym)[1])), True
    a_abs = abs(mat.astype(np.float64))
    a_sym = 0.5 * (a_abs + a_abs.T)
    if a_sym.nnz == 0:
        return 0.0, True
    lap = scipy.sparse.diags(np.asarray(a_sym.sum(axis=1)).ravel(), format="csr") - a_sym
    try:
        vals = scipy.sparse.linalg.eigsh(lap, k=2, sigma=-1e-6, which="LM", v0=np.random.default_rng(seed).standard_normal(n), return_eigenvectors=False)
        return float(max(0.0, np.sort(vals)[1])), True
    except Exception as exc:  # pragma: no cover
        if n > MAX_DENSE_N:
            logger.warning("Sparse algebraic connectivity eigsh failed (N=%d > MAX_DENSE_N=%d): %s; returning NaN without dense fallback",
                           n, MAX_DENSE_N, exc)
            return float("nan"), False
        logger.warning("Sparse algebraic connectivity eigsh failed (N=%d): %s; falling back to dense", n, exc)
        return float(max(0.0, np.linalg.eigvalsh(lap.toarray())[1])), True


def spectral_radii(conn: Connectome, seed: int = 0) -> dict:
    """Compute only the two reported radii, avoiding SVD and Laplacian factorization."""
    def radius(matrix):
        if matrix.shape[0] <= 66:
            return float(np.max(np.abs(np.linalg.eigvals(matrix.toarray().astype(float))), initial=0)), True
        values, ok = _arpack_top(matrix.astype(float), 1, seed, False)
        return (float(np.abs(values[0])) if ok else float("nan")), ok

    rho, ok = radius(conn.W)
    er, er_ok = radius(erdos_renyi_baseline(conn, seed).W)
    logger.info("Reported radii original=%g ER=%g", rho, er)
    return {"spectral_radius": rho, "er_spectral_radius": er, "converged": ok and er_ok}


def graph_spectrum(W: Connectome | scipy.sparse.spmatrix | np.ndarray, k: int = 50, seed: int = 0) -> dict[str, Any]:
    """Compute top-k eigenspectrum, singular values, algebraic connectivity, and RMT baselines."""
    if isinstance(k, bool) or int(k) < 1 or int(k) != k:
        raise ValueError(f"k must be a positive integer, got {k}")
    k, conn_obj = int(k), (W if isinstance(W, Connectome) else None)
    mat = W.W.tocsr() if conn_obj is not None else (W.tocsr() if scipy.sparse.issparse(W) else np.asarray(W, dtype=np.float64))
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Expected square 2D matrix, got shape {mat.shape}")
    if not np.all(np.isfinite(mat.data if scipy.sparse.issparse(mat) else mat)):
        raise ValueError("Input matrix contains non-finite values")
    n = mat.shape[0]
    if n == 0:
        out: dict[str, Any] = {"top_eigenvalues": np.empty(0, dtype=np.complex128), "top_singular_values": np.empty(0, dtype=np.float64),
                               "spectral_radius": 0.0, "spectral_norm": 0.0, "algebraic_connectivity": 0.0,
                               "girko_radius": 0.0, "wigner_edge": 0.0, "er_mean_outlier": 0.0, "spectral_radius_vs_girko": 0.0,
                               "converged": True}
        return {**out, "er_spectral_radius": 0.0} if conn_obj is not None else out
    k_eff = min(k, n)
    if scipy.sparse.issparse(mat) and n > MAX_DENSE_N and k_eff >= n - 1:
        raise ValueError(f"Sparse eigensolver requires k <= {n - 2} for n={n}, got {k}")
    if not scipy.sparse.issparse(mat) or (n <= MAX_DENSE_N and n <= max(64, k + 2)):
        arr = mat.toarray().astype(np.float64) if scipy.sparse.issparse(mat) else np.asarray(mat, dtype=np.float64)
        eigs = np.linalg.eigvals(arr)
        top_eigs, eigs_conv = eigs[np.argsort(np.abs(eigs))[::-1]][:k_eff], True
        top_svs, svs_conv = np.linalg.svd(arr, compute_uv=False)[:k_eff], True
    else:
        m_f = mat.astype(np.float64)
        top_eigs, eigs_conv = _arpack_top(m_f, k_eff, seed, False)
        top_svs, svs_conv = _arpack_top(m_f, k_eff, seed, True)
    alg_conn, alg_conv = _algebraic_connectivity(mat, seed)
    rho = float(np.max(np.abs(top_eigs))) if eigs_conv else float("nan")
    sigma_1 = float(top_svs[0]) if svs_conv else float("nan")
    p_off, mean_e, var_e, var_sym = _off_diag_stats(mat)
    girko, wigner, er_out = float(np.sqrt(n * var_e)), float(2.0 * np.sqrt(n * var_sym)), float((n - 1) * mean_e)
    rho_vs_girko = (float(rho / girko) if girko > 0.0 else 0.0) if eigs_conv else float("nan")
    converged = eigs_conv and svs_conv and alg_conv
    result: dict[str, Any] = {
        "top_eigenvalues": top_eigs, "top_singular_values": top_svs, "spectral_radius": rho,
        "spectral_norm": sigma_1, "algebraic_connectivity": alg_conn, "girko_radius": girko,
        "wigner_edge": wigner, "er_mean_outlier": er_out, "spectral_radius_vs_girko": rho_vs_girko,
        "converged": converged,
    }
    if conn_obj is not None:
        er_m = erdos_renyi_baseline(conn_obj, seed=seed).W.astype(np.float64) if n >= 2 else None
        if er_m is None:
            er_eigs, er_conv = np.empty(0), True
        elif n <= min(66, MAX_DENSE_N):
            er_eigs, er_conv = np.linalg.eigvals(er_m.toarray()), True
        else:
            er_eigs, er_conv = _arpack_top(er_m, 1, seed, False)
        result["er_spectral_radius"] = (float(np.max(np.abs(er_eigs))) if er_eigs.size else 0.0) if er_conv else float("nan")
        result["converged"] = bool(converged and er_conv)
    logger.info("graph_spectrum N=%d p=%.4f rho=%.4f sigma1=%.4f alg_conn=%.4f girko=%.4f converged=%s",
                n, p_off, rho, sigma_1, alg_conn, girko, result["converged"])
    return result


def _to_activity_matrix(x: np.ndarray | SimResult | PairedSimResult, name: str) -> np.ndarray:
    """Convert dense array, SimResult, or PairedSimResult into finite float64 `(T, N)`."""
    if isinstance(x, SimResult):
        arr = x.counts.toarray().astype(np.float64)
    elif isinstance(x, PairedSimResult):
        stim, blank = x.stimulus.counts.toarray().astype(np.float64), x.blank.counts.toarray().astype(np.float64)
        if stim.shape != blank.shape:
            raise ValueError(f"{name} stimulus/blank shapes differ: {stim.shape} vs {blank.shape}")
        arr = stim - blank
    else:
        arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 2D (T, N) array, got shape {arr.shape}")
    return arr


def _zero_activation(n_comp: int, with_held_out: bool) -> dict[str, Any]:
    """Return zeroed activation spectrum metrics for trivial or constant inputs."""
    zeros = np.zeros(n_comp, dtype=np.float64)
    out: dict[str, Any] = {"eigenvalues": zeros, "explained_variance_ratio": zeros.copy(),
                           "participation_ratio": 0.0, "mp_sigma2": 0.0, "mp_bulk_edge": 0.0, "n_above_mp": 0}
    if with_held_out:
        out.update({"held_out_variance_ratio": zeros.copy(), "held_out_reconstruction_r2": 0.0, "held_out_spectrum_corr": 0.0})
    return out


def activation_spectrum(
    X: np.ndarray | SimResult | PairedSimResult,
    held_out_X: np.ndarray | SimResult | PairedSimResult | None = None,
) -> dict[str, Any]:
    """Compute PCA eigenspectrum, participation ratio, Marchenko-Pastur edge, and held-out R^2."""
    arr = _to_activity_matrix(X, "X")
    t_len, n_feat = arr.shape
    ho = _to_activity_matrix(held_out_X, "held_out_X") if held_out_X is not None else None
    if ho is not None and (ho.shape[1] != n_feat or ho.shape[0] < 2):
        raise ValueError(f"held_out_X must have shape (T>=2, {n_feat}), got {ho.shape}")
    if t_len < 2 or n_feat == 0:
        logger.debug("activation_spectrum trivial shape=(%d, %d)", t_len, n_feat)
        return _zero_activation(0, ho is not None)
    x_c = arr - arr.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(x_c / np.sqrt(t_len - 1.0), full_matrices=False)
    eigs = (s ** 2).astype(np.float64)
    total_var = float(eigs.sum())
    if total_var <= 0.0:
        logger.debug("activation_spectrum zero-variance T=%d N=%d", t_len, n_feat)
        return _zero_activation(eigs.size, ho is not None)
    evr, sum_l2 = eigs / total_var, float(np.square(eigs).sum())
    t_eff = max(1, t_len - 1)
    pr, mp_sigma2 = float((total_var ** 2) / sum_l2) if sum_l2 > 0.0 else 0.0, float(total_var / n_feat)
    mp_edge = float(mp_sigma2 * (1.0 + np.sqrt(n_feat / t_eff)) ** 2)
    result: dict[str, Any] = {"eigenvalues": eigs, "explained_variance_ratio": evr, "participation_ratio": pr,
                              "mp_sigma2": mp_sigma2, "mp_bulk_edge": mp_edge, "n_above_mp": int(np.sum(eigs > mp_edge))}
    if ho is not None:
        ho_c = ho - ho.mean(axis=0, keepdims=True)
        ho_ss_tot = float(np.square(ho_c).sum())
        if ho_ss_tot <= 0.0:
            ho_evr, r2, corr = np.zeros_like(eigs), 0.0, 0.0
        else:
            ho_evr = (np.square(ho_c @ vt.T).sum(axis=0) / (ho.shape[0] - 1.0)) / float(ho_ss_tot / (ho.shape[0] - 1.0))
            active = eigs > max(t_len, n_feat) * np.finfo(np.float64).eps * eigs[0]
            r2 = float(np.square(ho_c @ vt[active].T).sum() / ho_ss_tot)
            corr = float(np.corrcoef(evr, ho_evr)[0, 1]) if evr.size >= 2 and np.std(evr) > 0.0 and np.std(ho_evr) > 0.0 else 0.0
        result.update({"held_out_variance_ratio": ho_evr, "held_out_reconstruction_r2": r2, "held_out_spectrum_corr": corr})
    logger.info("activation_spectrum T=%d N=%d PR=%.3f mp_edge=%.4f n_above_mp=%d", t_len, n_feat, pr, mp_edge, result["n_above_mp"])
    return result
