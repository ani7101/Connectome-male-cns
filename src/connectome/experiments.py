"""Layer 2B: Paired stimulus-vs-blank experiments and calibration gate."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import logging
from typing import Any

import numpy as np

from connectome.data import select_population
from connectome.sim import SimConfig, simulate
from connectome.types import Connectome, PairedSimResult

logger = logging.getLogger(__name__)
DEFAULT_SIM_CFG = SimConfig(bg_rate_hz=25.0, bg_amp=4.5, noise_std=1.0, w_scale=0.15, inh_gain=1.1)


@dataclass(frozen=True)
class ExperimentSpec:
    """Declarative specification for a paired stimulus-vs-blank experiment."""

    name: str
    input_pattern: str
    readout_pattern: str
    drive_amp: float = 6.5
    mod_pattern: str | None = None
    mod_amp: float = 0.0
    ramp: bool = False
    ramp_start: float = 0.3
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("ExperimentSpec.name must be non-empty")
        if not self.input_pattern or not self.readout_pattern:
            raise ValueError("ExperimentSpec input_pattern and readout_pattern must be non-empty")
        if not (np.isfinite(self.drive_amp) and np.isfinite(self.mod_amp) and np.isfinite(self.ramp_start)):
            raise ValueError("ExperimentSpec amplitudes and ramp_start must be finite")
        if not (0.0 <= self.ramp_start <= 1.0):
            raise ValueError(f"ExperimentSpec.ramp_start must be in [0, 1], got {self.ramp_start}")


EXPERIMENTS: dict[str, ExperimentSpec] = {}


def register_experiment(spec: ExperimentSpec) -> None:
    """Register or replace an ExperimentSpec in the global EXPERIMENTS registry."""
    if not isinstance(spec, ExperimentSpec):
        raise TypeError(f"Expected ExperimentSpec, got {type(spec).__name__}")
    EXPERIMENTS[spec.name] = spec
    logger.debug("Registered experiment %r (input=%r, readout=%r)", spec.name, spec.input_pattern, spec.readout_pattern)


for _spec in (
    ExperimentSpec("looming_threat", r"^LPLC2$", r"^DN_escape$|^DNp01$", drive_amp=8.5, ramp=True, ramp_start=0.3,
                   description="Expanding visual looming threat ramp onto LPLC2 -> escape DNs."),
    ExperimentSpec("vinegar", r"^ORN_vinegar$|^ORN_(?:DM1|VA2)$", r"^KCg(?:-|$)|^MBON", drive_amp=5.0,
                   description="Bilateral vinegar olfactory drive onto ORNs -> gamma KC / MBON."),
    ExperimentSpec("female_fly", r"^LC10a$", r"^DN_approach$|^DNa02$|^pIP10$", drive_amp=6.5, mod_pattern=r"^pC1_",
                   mod_amp=3.0, description="Courtship visual target onto LC10a + optional pC1 arousal -> approach DNs."),
):
    register_experiment(_spec)


def _build_drive_fn(
    spec: ExperimentSpec, input_mask: np.ndarray, mod_mask: np.ndarray, cfg: SimConfig, drive_amp: float, mod_amp: float,
) -> Callable[[float, Connectome], np.ndarray]:
    """Build deterministic time-dependent drive callback for `simulate`."""
    n_neurons, has_in, has_mod = int(len(input_mask)), bool(input_mask.any()), bool(mod_mask.any()) and mod_amp != 0.0
    denom = max(cfg.duration_ms - cfg.onset_ms, cfg.dt_ms)

    def _drive_fn(t_ms: float, _conn: Connectome) -> np.ndarray:
        drive = np.zeros(n_neurons, dtype=np.float64)
        if t_ms < cfg.onset_ms:
            return drive
        scale = spec.ramp_start + (1.0 - spec.ramp_start) * min(1.0, max(0.0, (t_ms - cfg.onset_ms) / denom)) if spec.ramp else 1.0
        if has_in:
            drive[input_mask] = drive_amp * scale
        if has_mod:
            drive[mod_mask] += mod_amp
        return drive

    return _drive_fn


def run_experiment(
    conn: Connectome, name: str, seed: int = 0, sim_cfg: SimConfig | None = None,
    rhythm_drive: Callable[[float, Connectome], np.ndarray] | None = None, **kwargs: Any,
) -> PairedSimResult:
    """Run paired stimulus-vs-blank simulation for a registered experiment."""
    if name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {name!r}; registered={sorted(EXPERIMENTS)}")
    spec = EXPERIMENTS[name]
    require_inputs = bool(kwargs.pop("require_inputs", False))
    drive_amp = float(kwargs.pop("drive_amp", spec.drive_amp))
    mod_amp = float(kwargs.pop("mod_amp", spec.mod_amp))
    if kwargs:
        raise TypeError(f"Unexpected keyword arguments for run_experiment: {sorted(kwargs)}")

    cfg, n_neurons = sim_cfg or DEFAULT_SIM_CFG, int(len(conn.neuron_ids))
    input_mask = select_population(conn, spec.input_pattern)
    n_input = int(input_mask.sum())
    if n_input == 0:
        logger.warning("run_experiment(%s): matched 0 input neurons for %r", name, spec.input_pattern)
        if require_inputs:
            raise ValueError(f"Experiment {name!r} matched 0 input neurons for pattern {spec.input_pattern!r}")

    mod_mask = select_population(conn, spec.mod_pattern) if spec.mod_pattern else np.zeros(n_neurons, dtype=bool)
    readout_mask = select_population(conn, spec.readout_pattern)
    n_readout = int(readout_mask.sum())
    drive_fn = _build_drive_fn(spec, input_mask, mod_mask, cfg, drive_amp, mod_amp)
    stimulus = simulate(conn, drive_fn=drive_fn, cfg=cfg, seed=seed, rhythm_drive=rhythm_drive)
    blank = simulate(conn, drive_fn=None, cfg=cfg, seed=seed, rhythm_drive=rhythm_drive)
    delta = (stimulus.rates_hz - blank.rates_hz).astype(np.float32)

    stim_mean = float(np.mean(stimulus.rates_hz)) if n_neurons else 0.0
    blank_mean = float(np.mean(blank.rates_hz)) if n_neurons else 0.0
    delta_mean = float(np.mean(delta)) if n_neurons else 0.0
    readout_delta = float(np.mean(delta[readout_mask])) if n_readout else float("nan")
    logger.info(
        "run_experiment: experiment=%s seed=%d n_input=%d n_readout=%d "
        "stim_mean_hz=%.3f blank_mean_hz=%.3f delta_mean_hz=%.3f readout_delta_hz=%.3f",
        name, int(seed), n_input, n_readout, stim_mean, blank_mean, delta_mean, readout_delta,
    )
    return PairedSimResult(stimulus=stimulus, blank=blank, delta_rates_hz=delta, experiment=name, seed=int(seed))


def _score_paired_result(res: PairedSimResult, conn: Connectome | None, readout_pattern: str | None) -> float:
    """Compute evoked mean delta firing rate (Hz) on readout or responsive neurons."""
    delta = np.asarray(res.delta_rates_hz, dtype=np.float64)
    if delta.size == 0 or not np.all(np.isfinite(delta)):
        return 0.0 if delta.size == 0 else float("nan")
    if conn is not None:
        if len(conn.cell_types) != delta.size:
            raise ValueError(f"Connectome length {len(conn.cell_types)} != delta_rates_hz length {delta.size}")
        pat = readout_pattern if readout_pattern is not None else (EXPERIMENTS[res.experiment].readout_pattern if res.experiment in EXPERIMENTS else None)
        if pat is not None:
            mask = select_population(conn, pat)
            if mask.any():
                return float(np.mean(delta[mask]))
            logger.warning("check_calibration_gate(%s): 0 neurons matched readout pattern %r", res.experiment, pat)
            return 0.0
    pos = delta[delta > 0.0]
    return float(np.mean(pos)) if pos.size else float(np.max(delta))


def check_calibration_gate(
    paired_results: PairedSimResult | Sequence[PairedSimResult] | Mapping[str, PairedSimResult],
    min_delta_hz: float = 1.0,
    conn: Connectome | None = None,
    readout_pattern: str | None = None,
) -> dict[str, Any]:
    """Verify paired intact responses exceed `min_delta_hz` across experiments."""
    if isinstance(paired_results, PairedSimResult):
        items = [(paired_results.experiment, paired_results)]
    elif isinstance(paired_results, Mapping):
        items = [(str(k), v) for k, v in paired_results.items()]
    else:
        items = [(res.experiment, res) for res in paired_results]
    if not items:
        logger.warning("check_calibration_gate: received empty paired_results")
        return {"passed": False, "min_delta_hz": float(min_delta_hz), "min_observed_delta_hz": 0.0, "per_experiment": {}}

    grouped: dict[str, list[float]] = {}
    for label, res in items:
        grouped.setdefault(label, []).append(_score_paired_result(res, conn, readout_pattern))
    per_experiment = {k: float(np.mean(vals)) for k, vals in grouped.items()}
    vals = list(per_experiment.values())
    all_finite = all(np.isfinite(v) for v in vals)
    min_observed = float(min(vals)) if all_finite else float("nan")
    passed = bool(all_finite and min_observed >= float(min_delta_hz))
    logger.info("check_calibration_gate: passed=%s min_delta_hz=%.3f min_observed_delta_hz=%.3f per_experiment=%s", passed, float(min_delta_hz), min_observed, per_experiment)
    return {"passed": passed, "min_delta_hz": float(min_delta_hz), "min_observed_delta_hz": min_observed, "per_experiment": per_experiment}
