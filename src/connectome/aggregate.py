"""Layer 4A trial summaries and descriptive variance decomposition."""

import logging

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

logger = logging.getLogger(__name__)


def _trials(values: ArrayLike) -> np.ndarray:
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1 or not data.size or not np.isfinite(data).all():
        raise ValueError("Expected a nonempty finite 1D trial vector")
    return data


def _bootstrap_means(x, n_boot, rng):
    # Bound temporary resamples even for large sweeps.
    batch = max(1, 262144 // x.size)
    means = np.empty(n_boot)
    for start in range(0, n_boot, batch):
        chunk = means[start:start + batch]
        chunk[:] = rng.choice(x, size=(chunk.size, x.size)).mean(axis=1)
    return means


def integrate_readouts(native: pd.DataFrame, experiments, n_seeds: int, seed: int = 0) -> dict:
    """Combine one intact, matched readout per task and seed on a fixed graph.

    Resample paired deltas independently within each fixed task. Withhold
    the composite if any guard fails and intervals for singleton designs.
    """
    tasks = sorted(experiments)
    expected = pd.MultiIndex.from_product([tasks, range(n_seeds)])
    rows = native.set_index(["experiment", "seed_idx"]).sort_index()
    if expected.empty or not expected.is_unique or not rows.index.equals(expected):
        raise ValueError("Expected one readout per experiment and seed index")
    if not pd.api.types.is_bool_dtype(rows.valid) or rows.valid.isna().any():
        raise ValueError("Expected boolean guard outcomes")
    rng = np.random.default_rng(seed)
    n_boot = 2000
    draws = np.zeros(n_boot)
    summaries = {}
    for task in tasks:
        group = rows.loc[task]
        values = _trials(group.delta_rates_hz)
        failed = int((~group.valid).sum())
        stats = {"n": n_seeds, "failed": failed, "mean_hz": None, "ci95_hz": None}
        if not failed:
            stats["mean_hz"] = float(values.mean())
            if n_seeds > 1:
                sample = _bootstrap_means(values, n_boot, rng)
                stats["ci95_hz"] = np.percentile(sample, [2.5, 97.5]).tolist()
                draws += sample
        summaries[task] = stats
    result = {"tasks": summaries, "mean_hz": None, "ci95_hz": None}
    if rows.valid.all():
        result["mean_hz"] = float(np.mean([v["mean_hz"] for v in summaries.values()]))
        if n_seeds > 1:
            result["ci95_hz"] = np.percentile(draws / len(tasks), [2.5, 97.5]).tolist()
    logger.info("Integrated tasks=%s seeds=%d mean_hz=%s", tasks, n_seeds, result["mean_hz"])
    return result


def aggregate_trials(values: ArrayLike, n_boot: int = 2000, seed: int = 0) -> dict[str, float | int]:
    """Summarize independent trials with a percentile bootstrap 95% CI for the mean.

    Supply draw means for wiring-level uncertainty. SD and SEM use the sample
    correction and are undefined for a singleton. CV is SD / abs(mean) and
    undefined for zero means. Undefined statistics are returned as NaN.
    """
    x = _trials(values)
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    rng = np.random.default_rng(seed)
    n, mean = x.size, float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else float("nan")
    q1, median, q3 = np.percentile(x, [25, 50, 75])
    low, high = np.percentile(_bootstrap_means(x, n_boot, rng), [2.5, 97.5])
    logger.debug("Trial summary n=%d mean=%g sd=%g bootstrap=%d seed=%d CI=(%g,%g)",
                 n, mean, sd, n_boot, seed, low, high)
    return {
        "n": n, "mean": mean, "sd": sd, "sem": sd / n**0.5,
        "median": float(median), "iqr": float(q3 - q1),
        "ci_low": float(low), "ci_high": float(high),
        "cv": sd / abs(mean) if mean else float("nan"),
    }


def variation_across_experiments(df: pd.DataFrame, value_col: str) -> dict[str, float]:
    """Partition empirical population variance using one row per seed trial.

    Only valid trials enter the partition when a guard flag is present.
    Draws are nested within experiments. Each row has equal weight, including
    in unbalanced sweeps. Components describe observed variation in residuals,
    draw means and experiment means. Draw means include finite-seed noise.
    """
    if "valid" in df:
        if not pd.api.types.is_bool_dtype(df["valid"]):
            raise ValueError("Expected boolean valid flags")
        df = df.loc[df["valid"].fillna(False)]
        if df.empty:
            raise ValueError("No valid trials for variance decomposition")
    draw = "draw_id" if "draw_id" in df else "draw"
    keys = ["experiment", draw]
    missing = {*keys, value_col}.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    for col in ("rung", "lesion", "lesion_mode", "roi"):
        if col in df and df[col].nunique(dropna=False) > 1:
            raise ValueError(f"Select one {col} before decomposing variance")
    seed_col = "seed_idx" if "seed_idx" in df else "seed"
    trial = keys + [seed_col] if seed_col in df else keys
    if df[trial].isna().any().any():
        raise ValueError("Missing experiment, draw or seed identifiers")
    if seed_col in df and df.duplicated(trial).any():
        raise ValueError("Duplicate seed within experiment and draw")
    x = _trials(df[value_col])
    values = pd.Series(x, index=df.index)
    draw_mean = values.groupby([df[k] for k in keys], observed=True).transform("mean").to_numpy()
    exp_mean = values.groupby(df["experiment"], observed=True).transform("mean").to_numpy()
    components = {
        "within_draw_seed_variance": float(np.mean((x - draw_mean) ** 2)),
        "between_draw_wiring_variance": float(np.mean((draw_mean - exp_mean) ** 2)),
        "between_experiment_variance": float(np.mean((exp_mean - x.mean()) ** 2)),
        "total_variance": float(np.var(x)),
    }
    logger.info("Variance for %s trials=%d experiments=%d components=%s",
                value_col, len(df), df["experiment"].nunique(), components)
    return components
