"""Layer 2B: Paired stimulus-vs-blank experiments and calibration gate."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import logging
from typing import Any

import numpy as np

from connectome.data import select_population
from connectome.sim import SimConfig, rush_hour_check, simulate
from connectome.types import Connectome, PairedSimResult, SimResult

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

CORE_EXPERIMENTS: tuple[str, ...] = ("looming_threat", "vinegar", "female_fly")
# Extended battery: selectors verified against MaleCNS cell types (direct or two-hop input -> readout paths).
for _spec in (
    ExperimentSpec("lc4_escape", r"^LC4$", r"^DNp0[124]$", drive_amp=6.5,
                   description="LC4 looming-velocity channel onto giant fiber and escape DNs (Ache et al. 2019)."),
    ExperimentSpec("co2_avoidance", r"^ORN_V$", r"^V_ilPN$|^V_l2PN$", drive_amp=5.0,
                   description="CO2-sensing ORN_V onto V-glomerulus projection neurons (Suh et al. 2004)."),
    ExperimentSpec("reward_dan", r"^PAM\d", r"^MBON", drive_amp=5.0,
                   description="Appetitive PAM dopaminergic drive onto mushroom body output neurons (Liu et al. 2012)."),
    ExperimentSpec("punishment_dan", r"^PPL1\d", r"^MBON", drive_amp=5.0,
                   description="Aversive PPL1 dopaminergic drive onto mushroom body output neurons (Claridge-Chang et al. 2009)."),
    ExperimentSpec("courtship_song", r"^pIP10$", r"^dPR1$|^TN1a|^vPR9", drive_amp=6.5,
                   description="Song command pIP10 onto VNC song premotor cells (von Philipsborn et al. 2011)."),
    ExperimentSpec("backward_walk", r"^MDN$", r"^LBL40$|^DNa13$", drive_amp=6.5,
                   description="Moonwalker descending drive onto backward-walking partners (Bidaye et al. 2014; Feng et al. 2020)."),
):
    register_experiment(_spec)
EXTENDED_EXPERIMENTS: tuple[str, ...] = CORE_EXPERIMENTS + (
    "lc4_escape", "co2_avoidance", "reward_dan", "punishment_dan", "courtship_song", "backward_walk")
# Motivational category per task (proposal: reward seeking, threat avoidance, social, locomotion).
TASK_CATEGORIES: dict[str, str] = {
    "vinegar": "reward", "reward_dan": "reward",
    "looming_threat": "threat", "lc4_escape": "threat", "co2_avoidance": "threat", "punishment_dan": "threat",
    "female_fly": "social", "courtship_song": "social", "backward_walk": "locomotion",
}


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


def _run_rush_hour_guard(
    conn: Connectome,
    name: str,
    stimulus: SimResult,
    blank: SimResult,
    baseline: SimResult | PairedSimResult | None,
) -> dict[str, Any]:
    """Evaluate rush_hour_check against an explicit baseline or paired blank."""
    if isinstance(baseline, PairedSimResult):
        stim_rh = rush_hour_check(stimulus, baseline.stimulus, conn=conn)
        blank_rh = rush_hour_check(blank, baseline.blank, conn=conn)
        reasons = [
            f"{lbl}: {chk['reason']}"
            for lbl, chk in (("stimulus", stim_rh), ("blank", blank_rh))
            if not chk["passed"]
        ]
        return {
            **stim_rh,
            "evaluated": True,
            "passed": bool(stim_rh["passed"] and blank_rh["passed"]),
            "reason": "ok" if not reasons else "; ".join(reasons),
            "stimulus": stim_rh,
            "blank": blank_rh,
            "baseline_source": "paired_baseline",
        }
    if isinstance(baseline, SimResult):
        return {
            **rush_hour_check(stimulus, baseline, conn=conn),
            "evaluated": True,
            "baseline_source": "sim_baseline",
        }

    self_rh = rush_hour_check(stimulus, blank, conn=conn)
    if (mode := conn.meta.get("mode")) not in (None, "standard"):
        logger.warning(
            "run_experiment(%s): wiring mode=%r without an intact baseline; "
            "rush_hour guard not evaluated (self_check passed=%s, ratio=%.3f)",
            name, mode, self_rh["passed"], self_rh["rate_ratio"],
        )
        return {
            "evaluated": False,
            "passed": False,
            "reason": "missing_intact_baseline",
            "baseline_source": "none_shuffled",
            "self_check": self_rh,
        }
    return {**self_rh, "evaluated": True, "baseline_source": "self_blank"}


def run_experiment(
    conn: Connectome,
    name: str,
    seed: int = 0,
    sim_cfg: SimConfig | None = None,
    rhythm_drive: Callable[[float, Connectome], np.ndarray] | None = None,
    baseline: SimResult | PairedSimResult | None = None,
    enforce_rush_hour: bool = False,
    **kwargs: Any,
) -> PairedSimResult:
    """Run paired stimulus-vs-blank simulation for a registered experiment."""
    if name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {name!r}; registered={sorted(EXPERIMENTS)}")
    if baseline is not None and not isinstance(baseline, (SimResult, PairedSimResult)):
        raise TypeError(f"baseline must be SimResult, PairedSimResult, or None, got {type(baseline).__name__}")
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
    if n_readout == 0:
        logger.warning("run_experiment(%s): matched 0 readout neurons for %r", name, spec.readout_pattern)
    drive_fn = _build_drive_fn(spec, input_mask, mod_mask, cfg, drive_amp, mod_amp)
    stimulus = simulate(conn, drive_fn=drive_fn, cfg=cfg, seed=seed, rhythm_drive=rhythm_drive)
    blank = simulate(conn, drive_fn=None, cfg=cfg, seed=seed, rhythm_drive=rhythm_drive)
    delta = (stimulus.rates_hz - blank.rates_hz).astype(np.float32)

    stim_mean = float(np.mean(stimulus.rates_hz)) if n_neurons else 0.0
    blank_mean = float(np.mean(blank.rates_hz)) if n_neurons else 0.0
    delta_mean = float(np.mean(delta)) if n_neurons else 0.0
    readout_delta = float(np.mean(delta[readout_mask])) if n_readout else 0.0
    input_rate = float(np.mean(stimulus.rates_hz[input_mask])) if n_input else 0.0
    rh_outcome = _run_rush_hour_guard(conn, name, stimulus, blank, baseline)
    stimulus = SimResult(
        counts=stimulus.counts,
        rates_hz=stimulus.rates_hz,
        dt_ms=stimulus.dt_ms,
        bin_ms=stimulus.bin_ms,
        duration_ms=stimulus.duration_ms,
        onset_ms=stimulus.onset_ms,
        meta={
            **dict(stimulus.meta),
            "readout_pattern": spec.readout_pattern,
            "n_readout": n_readout,
            "readout_delta_hz": readout_delta,
            "n_input": n_input,
            "input_rate_hz": input_rate,
            "rush_hour": rh_outcome,
        },
    )
    if enforce_rush_hour and not rh_outcome["passed"]:
        if not rh_outcome.get("evaluated", True):
            raise ValueError(
                f"Cannot enforce rush_hour_check for rewired wiring mode={conn.meta.get('mode')!r} "
                "without an intact baseline (pass baseline=<intact SimResult or PairedSimResult>)"
            )
        raise RuntimeError(f"rush_hour_check failed: {rh_outcome['reason']}")
    logger.info(
        "run_experiment: experiment=%s seed=%d n_input=%d n_readout=%d "
        "stim_mean_hz=%.3f blank_mean_hz=%.3f delta_mean_hz=%.3f readout_delta_hz=%.3f rush_hour=%s",
        name, int(seed), n_input, n_readout, stim_mean, blank_mean, delta_mean, readout_delta, rh_outcome["passed"],
    )
    return PairedSimResult(stimulus=stimulus, blank=blank, delta_rates_hz=delta, experiment=name, seed=int(seed))


def _score_paired_result(res: PairedSimResult, conn: Connectome | None, readout_pattern: str | None) -> float:
    """Compute evoked mean delta firing rate (Hz) on the registered or explicit readout population."""
    delta = np.asarray(res.delta_rates_hz, dtype=np.float64)
    if conn is not None:
        if len(conn.cell_types) != delta.size:
            raise ValueError(f"Connectome length {len(conn.cell_types)} != delta_rates_hz length {delta.size}")
        pat = readout_pattern if readout_pattern is not None else (EXPERIMENTS[res.experiment].readout_pattern if res.experiment in EXPERIMENTS else None)
        if pat is None:
            raise ValueError(f"No readout_pattern provided and experiment {res.experiment!r} is not registered")
        if delta.size == 0 or not np.all(np.isfinite(delta)):
            return 0.0 if delta.size == 0 else float("nan")
        mask = select_population(conn, pat)
        if mask.any():
            return float(np.mean(delta[mask]))
        logger.warning("check_calibration_gate(%s): 0 neurons matched readout pattern %r", res.experiment, pat)
        return 0.0

    if readout_pattern is not None:
        raise ValueError("readout_pattern requires conn")
    meta = res.stimulus.meta
    if "readout_delta_hz" not in meta:
        raise ValueError("Cannot evaluate calibration gate without conn or recorded readout_delta_hz")
    if delta.size == 0 or not np.all(np.isfinite(delta)):
        return 0.0 if delta.size == 0 else float("nan")
    if meta.get("n_readout") == 0:
        return 0.0
    return float(meta["readout_delta_hz"])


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


def calibrate_drive(
    conn: Connectome,
    name: str,
    gains: Sequence[float] = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
    seeds: Sequence[int] = (0,),
    target_input_hz: float = 40.0,
    sim_cfg: SimConfig | None = None,
) -> dict[str, Any]:
    """Pick the smallest drive gain whose stimulated input population reaches `target_input_hz`.

    The rule depends on sensory firing only, never on the downstream readout, so the chosen
    intensity does not favour the intact wiring over its surrogates. Readout responses and
    activity guards are reported for every gain as diagnostics.
    """
    if name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {name!r}")
    if not gains or any(not np.isfinite(g) or g <= 0 for g in gains) or not seeds:
        raise ValueError("Require positive finite gains and at least one seed")
    spec, rows = EXPERIMENTS[name], []
    for gain in sorted(float(g) for g in gains):
        runs = [run_experiment(conn, name, seed=int(s), sim_cfg=sim_cfg, drive_amp=spec.drive_amp * gain,
                               mod_amp=spec.mod_amp) for s in seeds]
        rows.append({
            "gain": gain, "drive_amp": spec.drive_amp * gain,
            "input_rate_hz": float(np.mean([r.stimulus.meta["input_rate_hz"] for r in runs])),
            "readout_delta_hz": float(np.mean([r.stimulus.meta["readout_delta_hz"] for r in runs])),
            "guard_passed": bool(all(r.stimulus.meta["rush_hour"]["passed"] for r in runs)),
        })
    ok = [r for r in rows if r["input_rate_hz"] >= target_input_hz and r["guard_passed"]]
    chosen = ok[0] if ok else max(rows, key=lambda r: (r["guard_passed"], r["input_rate_hz"]))
    logger.info("calibrate_drive(%s): chosen gain=%.2f input=%.2f Hz readout=%.3f Hz reached=%s",
                name, chosen["gain"], chosen["input_rate_hz"], chosen["readout_delta_hz"], bool(ok))
    return {"experiment": name, "target_input_hz": float(target_input_hz), "reached": bool(ok),
            "drive_amp": chosen["drive_amp"], "gain": chosen["gain"], "grid": rows}


def apply_drive_calibration(drive_amps: Mapping[str, float]) -> dict[str, ExperimentSpec]:
    """Re-register experiments with calibrated drive amplitudes; returns the new specs."""
    out = {}
    for name, amp in drive_amps.items():
        if name not in EXPERIMENTS:
            raise ValueError(f"Unknown experiment {name!r} in drive calibration")
        if not np.isfinite(amp) or amp <= 0:
            raise ValueError(f"Calibrated drive_amp for {name!r} must be positive, got {amp}")
        out[name] = replace(EXPERIMENTS[name], drive_amp=float(amp))
        register_experiment(out[name])
    return out
