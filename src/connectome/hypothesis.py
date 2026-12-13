"""Layer 5A. Conditional graph tests, known-null diagnostics and KC comparison."""

import logging
from math import comb

import numpy as np
from scipy import stats

from connectome.types import Connectome
from connectome.wiring import REWIRING_MODES, make_exchangeable_draws

logger = logging.getLogger(__name__)
RUNGS = tuple(mode for mode in REWIRING_MODES if mode != "standard")


def _vector(values, minimum=1):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or x.size < minimum or not np.isfinite(x).all():
        raise ValueError(f"Expected at least {minimum} finite scalar observations")
    return x


def holm_adjust(p_values):
    """Return step-down adjusted p-values keyed by hypothesis."""
    p = _vector(list(p_values.values()))
    if np.any((p < 0) | (p > 1)):
        raise ValueError("Expected probabilities in [0, 1]")
    adjusted, previous = {}, 0.
    for i, name in enumerate(sorted(p_values, key=p_values.get)):
        previous = max(previous, min(1., (len(p) - i) * p_values[name]))
        adjusted[name] = previous
    return adjusted


def test_wiring_null(real_score, rung_scores, rush_hour_flags=None, *, smoke=False):
    """Upper-tail Monte Carlo tests of one score per entire wiring, Holm FWER .05.

    Unusable draws count as exceedances, bounding the complete-data p from
    above. Require 99 usable draws for decisions. Smoke runs give ranks only.
    """
    if not np.isscalar(real_score) or not np.isfinite(real_score):
        raise ValueError("Expected a finite native score")
    if set(rung_scores) != set(RUNGS) or (rush_hour_flags is not None and set(rush_hour_flags) != set(RUNGS)):
        raise ValueError("Supply all five rungs")
    results = {}
    for mode in RUNGS:
        x = _vector(rung_scores[mode])
        if not smoke and len(x) < 99:
            raise ValueError("Inference requires >= 99 draws per rung")
        flags = np.ones(len(x), bool) if rush_hour_flags is None else np.asarray(rush_hour_flags[mode])
        if flags.dtype != bool or flags.shape != x.shape:
            raise ValueError(f"Expected one boolean guard per draw for {mode}")
        valid = x[flags]
        failed = len(x) - len(valid)
        higher = int(np.count_nonzero(valid >= real_score))
        mean = float(valid.mean()) if valid.size else np.nan
        sd = float(valid.std(ddof=1)) if valid.size > 1 else np.nan
        results[mode] = {
            "native": float(real_score), "n": len(x), "failed": failed, "exceedances": higher,
            "null_mean": mean, "effect": float(real_score - mean),
            "z": float((real_score - mean) / sd) if sd > 0 else np.nan,
            "percentile": 100 * (1 - higher / len(valid)) if valid.size else np.nan,
            "p": (1 + higher + failed) / (len(x) + 1),
        }
    corrected = holm_adjust({name: row["p"] for name, row in results.items()})
    for mode, row in results.items():
        adjusted = corrected[mode]
        eligible = not smoke and row["n"] - row["failed"] >= 99
        row.update(p_holm=adjusted, reject=adjusted <= .05 if eligible else None)
        logger.info("Wiring %s %s", mode, row)
    return results


def calibrate_shuffle(conn, rung, metric_fn, n_draws=20, seed=0, **kwargs):
    """One-graph smoke check or rank calibration over independent null graphs."""
    if rung not in RUNGS:
        raise ValueError("Expected a wiring null rung")
    rng = np.random.default_rng(seed)
    ranks, p_values, changed = [], [], 0
    graphs = [conn] if isinstance(conn, Connectome) else conn
    for graph in graphs:
        draws = make_exchangeable_draws(graph, rung, n_draws, int(rng.integers(2**32)), **kwargs)
        scores = _vector([metric_fn(g) for g in [graph, *draws]])
        higher = int(np.sum(scores > scores[0]))
        tied = int(np.sum(scores == scores[0]))
        ranks.append(higher + int(rng.integers(tied)))
        p_values.append((higher + tied) / len(scores))
        changed += int(tied < len(scores))
    m = len(ranks)
    if not m:
        raise ValueError("No calibration graphs")
    if m == 1:
        return {"p": p_values[0], "smoke": True, "changed": bool(changed),
                "passed": bool(changed and p_values[0] > .05)}
    # Random tie-breaking is only for the uniform-rank diagnostic.
    bins = min(5, n_draws + 1, m // 5)
    if bins < 2 or n_draws < 19:
        raise ValueError("Calibration needs >=10 graphs and >=19 draws")
    groups = np.arange(n_draws + 1) * bins // (n_draws + 1)
    counts = np.bincount(groups[ranks], minlength=bins)
    expected = m * np.bincount(groups) / (n_draws + 1)
    uniform_p = float(stats.chisquare(counts, expected).pvalue)
    rejections = int(np.sum(np.asarray(p_values) <= .05))
    excess_p = float(stats.binomtest(rejections, m, .05, alternative="greater").pvalue)
    result = {"graphs": m, "draws": n_draws, "rank_counts": counts.tolist(),
              "uniformity_p": uniform_p, "rejection_rate": rejections / m, "varying": changed,
              "excess_p": excess_p,
              "passed": changed > 0 and min(uniform_p, excess_p) >= .01}
    logger.info("Known null %s %s", rung, result)
    return result


def test_sim_vs_real_null(sim_vals, real_vals, n_perm=1000, seed=0):
    """Compare independent unit scores by label permutation of 1D Wasserstein distance."""
    sim, real = _vector(sim_vals, 2), _vector(real_vals, 2)
    if isinstance(n_perm, bool) or not isinstance(n_perm, (int, np.integer)) or n_perm < 1:
        raise ValueError("n_perm must be a positive integer")
    partitions = comb(len(sim) + len(real), len(real))
    # SciPy enumerates all partitions when the requested budget allows.
    perm = stats.permutation_test((sim, real), stats.wasserstein_distance, vectorized=False,
                                   alternative="greater", n_resamples=n_perm, batch=128,
                                   random_state=np.random.default_rng(seed))
    ks = stats.ks_2samp(sim, real)
    u = stats.mannwhitneyu(sim, real, alternative="two-sided")
    result = {"n_sim": len(sim), "n_real": len(real), "ks": float(ks.statistic), "ks_p": float(ks.pvalue),
              "u": float(u.statistic), "u_p": float(u.pvalue), "wasserstein": float(perm.statistic),
              "permutation_p": float(perm.pvalue), "exact": partitions <= n_perm,
              "partitions_tested": min(partitions, n_perm), "reject": bool(perm.pvalue <= .05)}
    logger.info("KC comparison %s", result)
    return result


# These are public statistical APIs, including when imported by a pytest module.
test_wiring_null.__test__ = test_sim_vs_real_null.__test__ = False


def _raster(raster):
    x = np.asarray(raster)
    if x.ndim != 2 or not np.isin(x, [0, 1]).all():
        raise ValueError("Expected binary (neurons, frames) raster")
    return x


def isi_shuffle(raster, seed=0):
    """Mode E. Shuffle within-row intervals and randomize the feasible start."""
    x, rng = _raster(raster), np.random.default_rng(seed)
    out = np.zeros_like(x)
    for i, row in enumerate(x):
        events = np.flatnonzero(row)
        if events.size:
            start = rng.integers(len(row) - (events[-1] - events[0]))
            out[i, start + np.r_[0, rng.permutation(np.diff(events)).cumsum()]] = 1
    return out


def identity_shuffle(raster, seed=0):
    """Mode F. Independently shuffle neuron identities in every frame."""
    return np.random.default_rng(seed).permuted(_raster(raster), axis=0)


def margin_swap(raster, seed=0, max_attempts=None):
    """Mode G. Fixed-budget symmetric proposals over pairs of occupied entries."""
    out, rng = _raster(raster).copy(), np.random.default_rng(seed)
    rows, cols = np.nonzero(out)
    budget = 10 * len(rows) if max_attempts is None else max_attempts
    if not isinstance(budget, (int, np.integer)) or budget < 0:
        raise ValueError("Expected nonnegative integer proposal budget")
    accepted = 0
    for _ in range(budget if len(rows) > 1 else 0):
        i, j = rng.choice(len(rows), 2, replace=False)
        a, b, c, d = rows[i], rows[j], cols[i], cols[j]
        if not out[a, d] and not out[b, c]:
            out[a, c] = out[b, d] = 0
            out[a, d] = out[b, c] = 1
            cols[i], cols[j] = d, c
            accepted += 1
    logger.debug("Raster %s proposals=%d accepted=%d", out.shape, budget, accepted)
    return out, accepted


def known_null_calibration(graphs=500, seed=0, max_attempts=None):
    """Probe each kernel on independent 20-node graphs with a continuous edge score.

    Defaults follow the pre-registered rule: 500 graphs and the production swap budget
    (`max_attempts=None`, 10 x edges per rewire). An integer caps swap attempts per rewire.
    """
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(seed)
    n = 20
    probe = rng.normal(size=(n, n))

    def network(mode):
        signs = rng.choice([-1, 1], n)
        edges = rng.random((n, n)) < .2
        np.fill_diagonal(edges, False)
        # Rung 1 conditions only on the signed multiset. Higher rungs also
        # condition on the source class, so use a sign-consistent generator.
        weights = rng.choice([-1, 1], (n, n)) if mode == RUNGS[0] else signs
        return Connectome(csr_matrix(edges * weights), np.arange(n), signs.astype(np.int8),
                          rng.choice(["A", "B"], n), np.full(n, "cell"), coords=rng.random((n, 3)))

    def metric(g):
        return np.sum(g.W.toarray() * probe)

    return {mode: calibrate_shuffle((network(mode) for _ in range(graphs)), mode, metric,
                                   n_draws=19, seed=int(rng.integers(2**32)), radius=.8,
                                   **({} if max_attempts is None else {"max_attempts": max_attempts}))
            for mode in RUNGS}
