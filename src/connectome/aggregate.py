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
    low = high = mean
    if n > 1:
        # Bound temporary resamples even for large sweeps.
        batch = max(1, 262144 // n)
        means = np.empty(n_boot)
        for start in range(0, n_boot, batch):
            chunk = means[start:start + batch]
            chunk[:] = rng.choice(x, size=(chunk.size, n)).mean(axis=1)
        low, high = np.percentile(means, [2.5, 97.5])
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
