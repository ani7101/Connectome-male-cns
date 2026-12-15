"""Pure CPU vectorized sparse LIF simulation engine and rush-hour guard (Layer 2A)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
import time
from typing import Any, Callable, NamedTuple

import numpy as np
import scipy.sparse

from connectome.types import Connectome, SimResult

logger = logging.getLogger(__name__)
DriveFn = Callable[[float, Connectome], np.ndarray]
# Recurrent-input kernel; it enters sweep provenance so caches from another kernel are never mixed.
SIM_KERNEL = "event-csc-1"


@dataclass(frozen=True)
class SimConfig:
    """Configuration for the vectorized CPU leaky integrate-and-fire engine."""

    dt_ms: float = 0.5
    bin_ms: float = 50.0
    duration_ms: float = 1000.0
    onset_ms: float = 250.0
    tau_mem_ms: float = 20.0
    tau_syn_ms: float = 5.0
    v_rest: float = -52.0
    v_reset: float = -52.0
    v_thresh: float = -45.0
    t_ref_ms: float = 2.0
    w_scale: float = 0.25
    inh_gain: float = 1.0
    bg_rate_hz: float = 10.0
    bg_amp: float = 2.0
    noise_std: float = 0.5
    adapt_inc: float = 0.0
    tau_adapt_ms: float = 100.0

    def __post_init__(self) -> None:
        for name, val in asdict(self).items():
            if not np.isfinite(val):
                raise ValueError(f"SimConfig.{name} must be finite, got {val}")
        for name in ("dt_ms", "bin_ms", "duration_ms", "tau_mem_ms", "tau_syn_ms", "tau_adapt_ms"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"SimConfig.{name} must be > 0, got {getattr(self, name)}")
        for name in ("t_ref_ms", "inh_gain", "bg_rate_hz", "noise_std"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"SimConfig.{name} must be >= 0, got {getattr(self, name)}")
        if not (0.0 <= self.onset_ms < self.duration_ms):
            raise ValueError(f"Require 0 <= onset_ms < duration_ms, got {self.onset_ms}, {self.duration_ms}")
        n_steps, _t_grid, stim_steps = _step_grid(self.dt_ms, self.duration_ms, self.onset_ms)
        if stim_steps == 0:
            raise ValueError(
                f"Time grid has no sampled stimulus step: stim_steps={stim_steps}, n_steps={n_steps} "
                f"(dt_ms={self.dt_ms}, onset_ms={self.onset_ms}, duration_ms={self.duration_ms})"
            )
        if self.v_thresh <= self.v_rest:
            raise ValueError(f"Require v_thresh > v_rest, got {self.v_thresh} <= {self.v_rest}")


@dataclass(frozen=True)
class RhythmDrive:
    """Picklable sinusoidal field drive `amp * sin(2*pi*freq_hz*t + phase)` (mV-equivalent).

    Models an analog oscillation that routes spikes (abstract hypothesis). `regions` restricts
    the field to neurons whose region label is listed; empty applies it network-wide.
    """

    freq_hz: float = 8.0
    amp: float = 1.0
    phase: float = 0.0
    regions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not (np.isfinite(self.freq_hz) and self.freq_hz > 0 and np.isfinite(self.amp) and np.isfinite(self.phase)):
            raise ValueError(f"RhythmDrive needs finite freq_hz > 0, amp and phase, got {self}")
        object.__setattr__(self, "regions", tuple(str(r) for r in self.regions))

    def mask(self, conn: Connectome) -> np.ndarray:
        n = len(conn.neuron_ids)
        return np.ones(n, dtype=bool) if not self.regions else np.isin(conn.regions.astype(str), self.regions)

    def bind(self, conn: Connectome) -> DriveFn:
        """Precompute the region mask once and return a fast drive callback."""
        mask, n = self.mask(conn), len(conn.neuron_ids)
        w = 2.0 * np.pi * self.freq_hz / 1000.0

        def _drive(t_ms: float, _conn: Connectome) -> np.ndarray:
            out = np.zeros(n, dtype=np.float64)
            out[mask] = self.amp * np.sin(w * t_ms + self.phase)
            return out

        return _drive

    def __call__(self, t_ms: float, conn: Connectome) -> np.ndarray:
        return self.bind(conn)(t_ms, conn)


def _step_grid(dt_ms: float, duration_ms: float, onset_ms: float) -> tuple[int, np.ndarray, int]:
    """Return `(n_steps, t_grid, stim_steps)` using the `t_ms >= onset_ms` boundary predicate."""
    n_steps = int(np.ceil(duration_ms / dt_ms - 1e-12))
    t_grid = np.arange(n_steps, dtype=np.float64) * dt_ms
    stim_steps = int(np.count_nonzero(t_grid >= onset_ms))
    return n_steps, t_grid, stim_steps


def _eval_drive(fn: DriveFn, t_ms: float, conn: Connectome, n: int, name: str) -> np.ndarray:
    """Evaluate a drive hook and validate finite shape (N,)."""
    arr = np.asarray(fn(t_ms, conn), dtype=np.float64)
    if arr.shape != (n,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} at t={t_ms} ms must return finite array of shape ({n},), got {arr.shape}")
    return arr


def _flush_bin(bin_idx: int, accum: np.ndarray, rows: list[np.ndarray], cols: list[np.ndarray], vals: list[np.ndarray]) -> None:
    """Store nonzero binned spike counts into sparse triplet buffers."""
    if (nz := np.flatnonzero(accum)).size:
        rows.append(np.full(nz.size, bin_idx, dtype=np.int32))
        cols.append(nz.astype(np.int32, copy=False))
        vals.append(accum[nz])
    logger.debug("sim bin=%d spikes=%d active=%d", bin_idx, int(accum.sum()), int(nz.size))


class _EventInput:
    """Recurrent input W @ (spikes * gain) that touches only the columns of neurons that fired.

    Summing each row over the fired columns in ascending column order repeats the additions
    a CSR mat-vec makes (silent columns add exact zeros), so results match `W @ x` (exactly
    without an inhibitory gain; to rounding with one, where a fused multiply-add in SciPy may
    round once instead of twice) while a step costs O(synapses of spiking cells), not O(all).
    """

    def __init__(self, W: scipy.sparse.spmatrix, gain: np.ndarray | None):
        csc = scipy.sparse.csc_matrix(W)
        csc.sum_duplicates()
        csc.sort_indices()
        self.n = W.shape[0]
        self.indptr, self.indices = csc.indptr.astype(np.int64), csc.indices
        self.weights = csc.data.astype(np.float64)
        if gain is not None:
            self.weights = self.weights * np.repeat(gain, np.diff(self.indptr))

    def __call__(self, fired_idx: np.ndarray) -> np.ndarray:
        starts = self.indptr[fired_idx]
        lens = self.indptr[fired_idx + 1] - starts
        total = int(lens.sum())
        if total == 0:
            return np.zeros(self.n, dtype=np.float64)
        pos = np.arange(total, dtype=np.int64) + np.repeat(starts - (np.cumsum(lens) - lens), lens)
        return np.bincount(self.indices[pos], weights=self.weights[pos], minlength=self.n)


def simulate(
    conn: Connectome,
    drive_fn: DriveFn | None = None,
    cfg: SimConfig | None = None,
    seed: int = 0,
    rhythm_drive: DriveFn | None = None,
) -> SimResult:
    """Run a deterministic CPU sparse LIF simulation on `conn` without mutating it."""
    t0, cfg = time.perf_counter(), cfg or SimConfig()
    n = int(len(conn.neuron_ids))
    if conn.W.shape != (n, n) or len(conn.signs) != n:
        raise ValueError(f"Inconsistent connectome shapes: W={conn.W.shape}, N={n}, signs={len(conn.signs)}")
    n_steps, t_grid, stim_steps = _step_grid(cfg.dt_ms, cfg.duration_ms, cfg.onset_ms)
    n_bins = max(1, int(np.ceil(cfg.duration_ms / cfg.bin_ms - 1e-12)))
    assert stim_steps > 0
    stim_dur_s = stim_steps * cfg.dt_ms / 1000.0
    base_meta: dict[str, Any] = {"seed": int(seed), "n_neurons": n, "n_steps": n_steps, "n_bins": n_bins, "config": asdict(cfg)}
    if n == 0:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info("simulate: N=0, n_bins=%d, total_spikes=0, elapsed_ms=%.2f", n_bins, elapsed_ms)
        return SimResult(
            counts=scipy.sparse.csr_matrix((n_bins, 0), dtype=np.int32), rates_hz=np.zeros(0, dtype=np.float32),
            dt_ms=cfg.dt_ms, bin_ms=cfg.bin_ms, duration_ms=cfg.duration_ms, onset_ms=cfg.onset_ms,
            meta={**base_meta, "total_spikes": 0, "stim_spikes": 0, "elapsed_ms": elapsed_ms},
        )

    if isinstance(rhythm_drive, RhythmDrive):
        rhythm_drive = rhythm_drive.bind(conn)
    rng = np.random.default_rng(seed)
    a_mem, a_syn = float(np.exp(-cfg.dt_ms / cfg.tau_mem_ms)), float(np.exp(-cfg.dt_ms / cfg.tau_syn_ms))
    a_adapt, ref_steps = float(np.exp(-cfg.dt_ms / cfg.tau_adapt_ms)), int(round(cfg.t_ref_ms / cfg.dt_ms))
    bg_lam = cfg.bg_rate_hz * (cfg.dt_ms / 1000.0)
    inh_mult = None if cfg.inh_gain == 1.0 else np.where(conn.signs < 0, float(cfg.inh_gain), 1.0)
    event_input = _EventInput(conn.W, inh_mult)
    fired_idx = np.empty(0, dtype=np.int64)
    v, g, adapt = np.full(n, cfg.v_rest, dtype=np.float64), np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
    ref = np.zeros(n, dtype=np.int32)
    stim_spikes, bin_accum = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int32)
    rows, cols, vals = [], [], []
    cur_bin, total_spikes = 0, 0

    for k in range(n_steps):
        t_ms = float(t_grid[k])
        if (b := min(n_bins - 1, int((t_ms + 1e-9) // cfg.bin_ms))) != cur_bin:
            _flush_bin(cur_bin, bin_accum, rows, cols, vals)
            bin_accum.fill(0)
            cur_bin = b
        ext = _eval_drive(drive_fn, t_ms, conn, n, "drive_fn") if drive_fn is not None else 0.0
        if rhythm_drive is not None:
            ext = ext + _eval_drive(rhythm_drive, t_ms, conn, n, "rhythm_drive")
        rec = cfg.w_scale * event_input(fired_idx)
        bg = cfg.bg_amp * rng.poisson(bg_lam, size=n) if bg_lam > 0.0 and cfg.bg_amp != 0.0 else 0.0
        g = a_syn * g + rec + bg
        noise = cfg.noise_std * rng.normal(size=n) if cfg.noise_std > 0.0 else 0.0
        v = cfg.v_rest + (v - cfg.v_rest) * a_mem + (1.0 - a_mem) * (g + ext - adapt) + noise
        if ref_steps > 0:
            v = np.where(ref > 0, cfg.v_reset, v)
            ref = np.maximum(ref - 1, 0)
        fired = (v >= cfg.v_thresh) & (ref == 0)
        fired_idx = np.flatnonzero(fired)
        if fired_idx.size:
            v[fired_idx] = cfg.v_reset
            if ref_steps > 0:
                ref[fired_idx] = ref_steps
            total_spikes += fired_idx.size
            bin_accum[fired_idx] += 1
            if t_ms >= cfg.onset_ms:
                stim_spikes[fired_idx] += 1
        if cfg.adapt_inc != 0.0:
            adapt *= a_adapt
            adapt[fired_idx] += cfg.adapt_inc

    _flush_bin(cur_bin, bin_accum, rows, cols, vals)
    counts = scipy.sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))) if rows else ([], ([], [])),
        shape=(n_bins, n), dtype=np.int32,
    )
    rates_hz = (stim_spikes / stim_dur_s).astype(np.float32)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "simulate: N=%d steps=%d bins=%d total_spikes=%d mean_rate_hz=%.3f max_rate_hz=%.3f elapsed_ms=%.2f",
        n, n_steps, n_bins, total_spikes, float(rates_hz.mean()), float(rates_hz.max()), elapsed_ms,
    )
    return SimResult(
        counts=counts, rates_hz=rates_hz, dt_ms=cfg.dt_ms, bin_ms=cfg.bin_ms, duration_ms=cfg.duration_ms,
        onset_ms=cfg.onset_ms, meta={**base_meta, "total_spikes": total_spikes, "stim_spikes": int(stim_spikes.sum()), "elapsed_ms": elapsed_ms},
    )


def rush_hour_check(
    sim_res: SimResult,
    baseline_res: SimResult,
    min_ratio: float = 0.25,
    max_ratio: float = 2.5,
    conn: Connectome | None = None,
    min_active_frac: float = 0.01,
    max_mean_rate_hz: float = 200.0,
    min_region_cells: int = 0,
) -> dict[str, Any]:
    """Verify simulated activity stays within physiological bounds vs baseline (Step 3 guard)."""
    if conn is not None and len(conn.regions) != np.asarray(sim_res.rates_hz).size:
        raise ValueError(f"conn.regions length {len(conn.regions)} != rates length {np.asarray(sim_res.rates_hz).size}")
    return rush_hour_check_rates(
        sim_res.rates_hz, baseline_res.rates_hz, None if conn is None else conn.regions, min_ratio=min_ratio,
        max_ratio=max_ratio, min_active_frac=min_active_frac, max_mean_rate_hz=max_mean_rate_hz,
        min_region_cells=min_region_cells,
    )


class RegionIndex(NamedTuple):
    """Per-region cell indices, computed once and reused across many guard checks."""

    names: tuple[str, ...]
    members: tuple[np.ndarray, ...]
    n_cells: int


def region_index(regions: np.ndarray) -> RegionIndex:
    """Index region labels in sorted order (the order `np.unique` gives)."""
    labels = np.asarray(regions)
    names, inverse = np.unique(labels, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.cumsum(np.bincount(inverse, minlength=len(names)))[:-1]
    return RegionIndex(tuple(str(n) for n in names), tuple(np.split(order, bounds)), int(labels.size))


def rush_hour_check_rates(
    rates_hz: np.ndarray,
    baseline_rates_hz: np.ndarray,
    regions: np.ndarray | RegionIndex | None = None,
    *,
    min_ratio: float = 0.25,
    max_ratio: float = 2.5,
    min_active_frac: float = 0.01,
    max_mean_rate_hz: float = 200.0,
    min_region_cells: int = 0,
) -> dict[str, Any]:
    """Rate-level guard shared by live runs and archive re-evaluation.

    Regions with fewer than `min_region_cells` cells are skipped in the per-region check;
    whole-brain checks always apply. The default (0) checks every region.
    """
    if isinstance(min_region_cells, bool) or not isinstance(min_region_cells, (int, np.integer)) or min_region_cells < 0:
        raise ValueError(f"min_region_cells must be a non-negative integer, got {min_region_cells!r}")
    rates, base = np.asarray(rates_hz, dtype=np.float64), np.asarray(baseline_rates_hz, dtype=np.float64)
    if rates.shape != base.shape:
        raise ValueError(f"Shape mismatch: rates={rates.shape} vs baseline={base.shape}")
    if rates.size == 0 or not (np.all(np.isfinite(rates)) and np.all(np.isfinite(base))):
        reason = "empty_network" if rates.size == 0 else "non_finite_rates"
        val = 0.0 if rates.size == 0 else float("nan")
        logger.info("rush_hour_check: passed=False reason=%s", reason)
        return {"passed": False, "reason": reason, "mean_rate_hz": val, "baseline_mean_rate_hz": val, "rate_ratio": val, "active_frac": 0.0, "region_ratios": None, "region_rates_hz": None}

    mean_rate, base_mean, active_frac = float(np.mean(rates)), float(np.mean(base)), float(np.mean(rates > 0.0))
    rate_ratio = (mean_rate / base_mean) if base_mean > 0.0 else (0.0 if mean_rate == 0.0 else float("inf"))
    failures: list[str] = []
    if mean_rate > max_mean_rate_hz:
        failures.append(f"seizure_mean_rate({mean_rate:.2f}>{max_mean_rate_hz})")
    if active_frac < min_active_frac:
        failures.append(f"silent_active_frac({active_frac:.4f}<{min_active_frac})")
    if rate_ratio < min_ratio:
        failures.append(f"silent_rate_ratio({rate_ratio:.3f}<{min_ratio})")
    elif rate_ratio > max_ratio:
        failures.append(f"seizure_rate_ratio({rate_ratio:.3f}>{max_ratio})")

    region_ratios: dict[str, float] | None = None
    region_rates: dict[str, float] | None = None
    if regions is not None:
        index = regions if isinstance(regions, RegionIndex) else region_index(regions)
        if index.n_cells != rates.size:
            raise ValueError(f"regions length {index.n_cells} != rates length {rates.size}")
        region_ratios, region_rates = {}, {}
        for reg, members in zip(index.names, index.members):
            if members.size < min_region_cells:  # Too few cells for a stable rate ratio.
                continue
            reg_mean, reg_base = float(np.mean(rates[members])), float(np.mean(base[members]))
            reg_ratio = (reg_mean / reg_base) if reg_base > 0.0 else (0.0 if reg_mean == 0.0 else float("inf"))
            region_rates[str(reg)], region_ratios[str(reg)] = reg_mean, reg_ratio
            if reg_mean > max_mean_rate_hz or (reg_base > 0.0 and reg_ratio > max_ratio):
                failures.append(f"region_blowup:{reg}({reg_ratio:.3f})")
            elif reg_base > 0.0 and reg_ratio < min_ratio:
                failures.append(f"region_collapse:{reg}({reg_ratio:.3f})")
        logger.debug("rush_hour_check regions: ratios=%s rates=%s", region_ratios, region_rates)

    passed, reason = len(failures) == 0, ("ok" if not failures else "; ".join(failures))
    logger.info("rush_hour_check: passed=%s reason=%s mean=%.3fHz base=%.3fHz ratio=%.3f active=%.3f", passed, reason, mean_rate, base_mean, rate_ratio, active_frac)
    return {
        "passed": passed, "reason": reason, "mean_rate_hz": mean_rate, "baseline_mean_rate_hz": base_mean,
        "rate_ratio": rate_ratio, "active_frac": active_frac, "region_ratios": region_ratios, "region_rates_hz": region_rates,
    }
