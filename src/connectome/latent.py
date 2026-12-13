"""Layer 4E. NMF latent space: reduce whole-network responses before statistical tests.

Each archived job holds one signed response per neuron (stimulus minus paired blank, Hz).
Neurons are pooled by cell type (or region), then split into rectified positive and negative
parts so the matrix is nonnegative: X = [max(f, 0), max(-f, 0)]. One NMF basis is fitted to
every valid job of the design. Every graph contributes the same job grid, so the fitted
basis is a symmetric function of the original and its surrogates and conditional ranks stay
exchangeable. Tests then use a few latent loadings instead of ~10^5 correlated neurons.
"""

from __future__ import annotations

import logging
from typing import Any
import warnings

import numpy as np
import pandas as pd
import scipy.sparse
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning

from connectome.results import iter_archives
from connectome.types import Connectome

logger = logging.getLogger(__name__)
_JOB = ["rung", "draw_id", "experiment", "lesion", "seed_idx"]


def pooling_matrix(conn: Connectome, group_by: str = "cell_types",
                   exclude: np.ndarray | None = None) -> tuple[scipy.sparse.csr_matrix, np.ndarray]:
    """Return an (N, G) averaging matrix over cell types, regions or single neurons, plus names.

    `exclude` drops neurons (e.g. directly stimulated inputs, whose response is set by the drive
    rather than the wiring); groups left empty disappear.
    """
    if group_by not in ("cell_types", "regions", "neurons"):
        raise ValueError(f"group_by must be cell_types, regions or neurons, got {group_by!r}")
    n = len(conn.neuron_ids)
    keep = np.ones(n, dtype=bool) if exclude is None else ~np.asarray(exclude, dtype=bool)
    if keep.shape != (n,) or not keep.any():
        raise ValueError("exclude must be a length-N mask that keeps at least one neuron")
    if group_by == "neurons":
        labels = np.asarray(conn.neuron_ids).astype(str)
    else:
        labels = np.asarray(getattr(conn, group_by)).astype(str)
        labels = np.where(labels == "", "untyped", labels)
    idx = np.flatnonzero(keep)
    names, inv = np.unique(labels[idx], return_inverse=True)
    counts = np.bincount(inv, minlength=names.size).astype(np.float64)
    pool = scipy.sparse.csr_matrix((1.0 / counts[inv], (idx, inv)), shape=(n, names.size))
    return pool, names


def split_sign(features: np.ndarray, names: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nonnegative embedding of signed features: [positive part, negative part]."""
    f = np.asarray(features, dtype=np.float64)
    return np.hstack([np.maximum(f, 0.0), np.maximum(-f, 0.0)]), np.concatenate([np.char.add(names, "+"),
                                                                                 np.char.add(names, "-")])


def load_response_matrix(run_dir, conn: Connectome, group_by: str = "cell_types",
                         exclude: np.ndarray | None = None, min_region_cells: int | None = None) -> dict[str, Any]:
    """Read verified archives into job metadata and a pooled, sign-split nonnegative matrix."""
    pool, names = pooling_matrix(conn, group_by, exclude)
    meta, feats = [], []
    for job, wired, valid, delta in iter_archives(run_dir, conn, min_region_cells):
        meta.append({**{k: job[k] for k in _JOB}, "valid": valid, "wired_fingerprint": wired})
        feats.append(pool.T @ delta.astype(np.float64))
    if not meta:
        raise FileNotFoundError(f"No completed sweep jobs in {run_dir}")
    X, feature_names = split_sign(np.vstack(feats), names)
    logger.info("Response matrix jobs=%d features=%d (%s, sign split)", X.shape[0], X.shape[1], group_by)
    return {"meta": pd.DataFrame(meta), "X": X, "features": feature_names}


def fit_nmf(X: np.ndarray, n_components: int | None = None, max_components: int = 12,
            target_explained: float = 0.9, seed: int = 0, max_iter: int = 1000) -> dict[str, Any]:
    """Fit NMF; without `n_components`, choose the smallest k explaining `target_explained`.

    Explained fraction is 1 - ||X - WH||_F^2 / ||X||_F^2.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.size == 0 or not np.isfinite(X).all() or (X < 0).any():
        raise ValueError("NMF needs a finite, nonnegative 2D matrix")
    total = float(np.square(X).sum())
    if total == 0.0:
        raise ValueError("All responses are zero; nothing to factorize")
    k_cap = max(1, min(X.shape))
    grid = [min(int(n_components), k_cap)] if n_components else range(1, min(max_components, k_cap) + 1)
    curve, best = [], None
    for k in grid:
        model = NMF(n_components=k, init="nndsvda", random_state=seed, max_iter=max_iter, tol=1e-5)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)  # Reported per k as `converged`.
            W = model.fit_transform(X)
        explained = 1.0 - float(model.reconstruction_err_) ** 2 / total
        curve.append({"k": k, "explained": explained, "n_iter": int(model.n_iter_),
                      "converged": bool(model.n_iter_ < max_iter)})
        best = (model, W, explained)
        if not n_components and explained >= target_explained:
            break
    model, W, explained = best
    logger.info("NMF k=%d explained=%.3f curve=%s", model.n_components_, explained, curve)
    return {"k": int(model.n_components_), "W": W, "H": model.components_, "explained": explained,
            "curve": curve, "model": model}


def participation_ratio(Z: np.ndarray) -> float:
    """Effective number of latent dimensions used, (sum l)^2 / sum l^2 over covariance eigenvalues."""
    Z = np.asarray(Z, dtype=np.float64)
    if Z.shape[0] < 2:
        return 0.0
    eig = np.clip(np.linalg.eigvalsh(np.cov(Z, rowvar=False).reshape(Z.shape[1], Z.shape[1])), 0.0, None)
    return float(eig.sum() ** 2 / np.square(eig).sum()) if eig.sum() > 0 else 0.0


def task_separability(Z: np.ndarray, meta: pd.DataFrame, min_rel_norm: float = 0.1) -> pd.DataFrame:
    """Per intact graph: mean pairwise cosine distance between task centroids in latent space.

    High values mean distinct behaviours recruit distinct latent components (separate regions
    of a shared manifold). Cosine ignores response size, so a near-silent task would get an
    arbitrary direction and could score the maximum. A graph is therefore invalid when any
    task centroid is below `min_rel_norm` times the median task-centroid norm pooled over
    all intact graphs (a symmetric rule), or when any intact job failed the guards. Invalid
    graphs count as exceedances in the rank test.
    """
    m = meta.reset_index(drop=True)
    graphs = []
    for (rung, draw), grp in m.loc[m.lesion == "intact"].groupby(["rung", "draw_id"]):
        cents = np.vstack([Z[g.index].mean(axis=0) for _, g in grp.groupby("experiment")])
        if len(cents) < 2:
            raise ValueError("Task separability needs at least two tasks")
        graphs.append((rung, draw, grp, cents, np.linalg.norm(cents, axis=1)))
    # An invalid graph must not move the responsiveness cutoff for the others.
    eligible = [norms for _, _, grp, _, norms in graphs if grp.valid.all()]
    floor = min_rel_norm * float(np.median(np.concatenate(eligible))) if eligible else np.inf
    rows = []
    for rung, draw, grp, cents, norms in graphs:
        unit = np.divide(cents, norms[:, None], out=np.zeros_like(cents), where=norms[:, None] > 0)
        cos = unit @ unit.T
        iu = np.triu_indices(len(cents), 1)
        responsive = bool(norms.min() > floor)
        rows.append({"rung": rung, "draw_id": draw, "score": float(np.mean(1.0 - cos[iu])),
                     "valid": bool(grp.valid.all()) and responsive, "responsive": responsive,
                     "min_norm": float(norms.min()), "pr": participation_ratio(Z[grp.index])})
    return pd.DataFrame(rows).set_index(["rung", "draw_id"]).sort_index()


def latent_deficits(Z: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    """Euclidean latent distance between each lesioned job and its paired intact job.

    Columns match `dissociation.lesion_deficits` (deficit, valid), so the DDI applies unchanged.
    """
    m = meta.reset_index(drop=True)
    keys = ["rung", "draw_id", "experiment", "seed_idx"]
    intact = m.loc[m.lesion == "intact"].reset_index().set_index(keys)
    rows = []
    for i, row in m.loc[m.lesion != "intact"].iterrows():
        key = tuple(row[k] for k in keys)
        if key not in intact.index:
            continue
        j = intact.loc[key]
        rows.append({**{k: row[k] for k in keys}, "lesion": row.lesion,
                     "valid": bool(row.valid and j.valid),
                     "deficit": float(np.linalg.norm(Z[int(j["index"])] - Z[i]))})
    return pd.DataFrame(rows, columns=keys + ["lesion", "valid", "deficit"])


def component_profiles(H: np.ndarray, features: np.ndarray, top: int = 5) -> pd.DataFrame:
    """Top-weighted pooled features (cell type plus sign) for every NMF component."""
    rows = []
    for c, h in enumerate(np.asarray(H)):
        for rank, j in enumerate(np.argsort(h)[::-1][:top]):
            rows.append({"component": c, "rank": rank, "feature": str(features[j]), "weight": float(h[j])})
    return pd.DataFrame(rows)
