"""Layer 4C. Compare onset-aligned γ Kenyon cell population responses."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

logger = logging.getLogger(__name__)


def load_empirical_kc(path: str | Path | None = None) -> pd.DataFrame:
    """Read a long CSV of onset-relative time_s/time_ms, rate_hz or dff, optional cell_id.

    Return a time-by-cell frame indexed in seconds, with signal and source in attrs.
    Without a path, supply a synthetic smoke fixture only.
    """
    if path is None:
        t = np.arange(-5, 35) / 20
        data = pd.DataFrame({"kc": np.where((t >= 0) & (t < 1), 5.0, 0.5)}, index=t)
        signal, source = "rate_hz", "synthetic"
        logger.warning("Using synthetic gamma KC smoke fixture")
    else:
        raw = pd.read_csv(path)
        times = {"time_s", "time_ms"}.intersection(raw)
        signals = {"rate_hz", "dff"}.intersection(raw)
        if len(times) != 1 or len(signals) != 1:
            raise ValueError("Expected one time_s/time_ms and one rate_hz/dff column")
        time, signal, source = times.pop(), signals.pop(), str(path)
        raw[time] = pd.to_numeric(raw[time]) / (1000 if time == "time_ms" else 1)
        if "cell_id" not in raw:
            raw["cell_id"] = "kc"
        if raw.cell_id.isna().any():
            raise ValueError("Missing cell_id")
        data = raw.pivot(index=time, columns="cell_id", values=signal).sort_index().astype(float)
    data.index.name = "time_s"
    data.attrs.update(signal=signal, source=source)
    _trace(data, 50, 250)
    logger.info("gamma KC source=%s signal=%s shape=%s", source, signal, data.shape)
    return data


def calcium_filter(rates_hz, bin_ms=50.0, tau_rise=0.15, tau_decay=1.0) -> np.ndarray:
    """Causal unit-sum difference of exponentials along time, with taus in seconds."""
    x = np.asarray(rates_hz, dtype=float)
    if x.ndim not in (1, 2) or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite (time,) or (time, cells) input")
    if not np.isfinite([bin_ms, tau_rise, tau_decay]).all() or not (bin_ms > 0 and 0 < tau_rise < tau_decay):
        raise ValueError("Require bin_ms > 0 and 0 < tau_rise < tau_decay")
    rise, decay = np.exp(-bin_ms / 1000 / np.array([tau_rise, tau_decay]))
    logger.debug("calcium_filter shape=%s bin_ms=%g rise=%g decay=%g", x.shape, bin_ms, rise, decay)
    return lfilter([0, (1 - rise) * (1 - decay)], [1, -rise - decay, rise * decay], x, axis=0)


def _trace(value, bin_ms, onset_ms):
    if isinstance(value, pd.DataFrame):
        times = value.index.to_numpy(dtype=float)
        signal = value.attrs.get("signal", "rate_hz")
    else:
        times = (np.arange(np.shape(value)[0]) * bin_ms - onset_ms) / 1000 if np.ndim(value) else []
        signal = "rate_hz"
    x = np.asarray(value, dtype=float)
    if x.ndim not in (1, 2) or len(times) < 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite KC traces with at least two samples")
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("KC times must be finite and strictly increasing")
    if signal not in ("rate_hz", "dff") or (signal == "rate_hz" and np.any(x < 0)):
        raise ValueError("Expected nonnegative rates or dff")
    return times, x.reshape(len(times), -1), signal


def _sparseness(response):
    """Normalized population sparseness of positive evoked cell responses."""
    x = np.maximum(response, 0)
    if x.size < 2 or not x.any():
        return np.nan
    return float((1 - x.mean() ** 2 / np.mean(x**2)) / (1 - 1 / x.size))


def _align(sim_kc, real_kc, bin_ms, onset_ms):
    ts, sim, unit = _trace(sim_kc, bin_ms, onset_ms)
    tr, real, signal = _trace(real_kc, bin_ms, onset_ms)
    if unit != "rate_hz":
        raise ValueError("Simulated input must be in Hz")
    if signal == "dff":
        dt = np.diff(ts)
        if not np.allclose(dt, dt[0]):
            raise ValueError("Calcium filtering requires uniformly sampled simulated rates")
        if not np.any(ts < 0):
            raise ValueError("Need overlapping baseline for calcium filtering")
        # Filtering deviations assumes a steady prehistory at each cell's baseline.
        baseline = sim[ts < 0].mean(axis=0)
        sim = baseline + calcium_filter(sim - baseline, bin_ms=1000 * dt[0])
    common = (tr >= ts[0]) & (tr <= ts[-1])
    t, real = tr[common], real[common]
    pre, post = (t >= -1) & (t < 0), (t >= 0) & (t < 1)
    if not pre.any() or not post.any():
        raise ValueError("Need overlapping baseline and first-second response samples")
    sim = np.column_stack([np.interp(t, ts, cell) for cell in sim.T])
    return t, sim, real, pre, post, unit, signal


def compare_sim_vs_real(sim_kc, real_kc, *, bin_ms=50.0, onset_ms=250.0) -> dict:
    """Compare time-first Hz arrays or onset-indexed frames from load_empirical_kc.

    For fluorescence, filter simulated Hz and report deltas in each signal's own
    units. Score samples shared in time, using up to 1 s each side of onset.
    """
    t, sim, real, pre, post, unit, signal = _align(sim_kc, real_kc, bin_ms, onset_ms)
    a, b = sim.mean(axis=1), real.mean(axis=1)
    r = float(np.corrcoef(a, b)[0, 1]) if np.ptp(a) and np.ptp(b) else np.nan
    ds = sim[post].mean(axis=0) - sim[pre].mean(axis=0)
    dr = real[post].mean(axis=0) - real[pre].mean(axis=0)
    ss, sr = _sparseness(ds), _sparseness(dr)
    logger.info("gamma KC aligned=%d pre=%d post=%d shape_r=%g signal=%s", len(t), pre.sum(), post.sum(), r, signal)
    return {
        "time_s": t, "sim_trace": a, "real_trace": b, "shape_r": r,
        "source": getattr(real_kc, "attrs", {}).get("source", "provided"),
        "sim_signal": "filtered_hz" if signal == "dff" else unit, "real_signal": signal,
        "sim_delta": float(ds.mean()), "real_delta": float(dr.mean()),
        "response_samples": int(post.sum()), "last_response_time_s": float(t[post][-1]),
        "rate_mae_hz": float(np.abs(a - b).mean()) if signal == "rate_hz" else np.nan,
        "sim_sparseness": ss, "real_sparseness": sr, "sparseness_gap": abs(ss - sr),
    }


def kc_response_scores(sim_batches, recorded, *, bin_ms=50., onset_ms=1000.):
    """Compare independent trial-averaged population traces with one column per unit.

    Each recorded column must represent a separate fly. Simulated columns
    represent independent batches on one fixed graph. Return signed correlations
    with the odor step on the common [-1, 1) second grid.
    """
    x = np.asarray(sim_batches, dtype=float)
    if x.ndim != 2 or not isinstance(recorded, pd.DataFrame):
        raise ValueError("Expected (time, batches) rates and an indexed fly table")
    t, model, flies, pre, post, _, _ = _align(x, recorded, bin_ms, onset_ms)
    t = t[pre | post]
    if min(np.sum(t < 0), np.sum(t >= 0)) < 2:
        raise ValueError("Need at least two shared time points on each side of onset")
    step = (t >= 0).astype(float)
    step -= step.mean()

    def score(traces):
        centered = traces - traces.mean(axis=0)
        norm = np.linalg.norm(centered, axis=0) * np.linalg.norm(step)
        # An exactly flat trace contains no odor modulation.
        return np.divide(step @ centered, norm, out=np.zeros_like(norm), where=np.ptp(traces, axis=0) > 0)

    logger.info("KC scores batches=%d flies=%d shared samples=%d", x.shape[1], recorded.shape[1], len(t))
    return score(model[pre | post]), score(flies[pre | post])
