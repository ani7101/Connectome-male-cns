"""Unit tests for src/connectome/experiments.py (Layer 2B)."""

from __future__ import annotations

import ast
import logging
from pathlib import Path

import numpy as np
import pytest

from connectome.data import make_synthetic_connectome, select_population
from connectome.experiments import (
    DEFAULT_SIM_CFG,
    EXPERIMENTS,
    ExperimentSpec,
    check_calibration_gate,
    register_experiment,
    run_experiment,
)
from connectome.sim import SimConfig, rush_hour_check, simulate
from connectome.types import PairedSimResult


def test_layer2b_boundary_and_no_reference_imports() -> None:
    expt_path = Path(__file__).resolve().parents[1] / "src" / "connectome" / "experiments.py"
    tree = ast.parse(expt_path.read_text())
    imported_modules: list[str] = []
    imported_names: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)
            imported_names.setdefault(node.module, set()).update(alias.name for alias in node.names)

    connectome_imports = sorted(m for m in imported_modules if m.startswith("connectome"))
    assert connectome_imports == ["connectome.data", "connectome.sim", "connectome.types"]
    assert imported_names["connectome.types"] == {"Connectome", "PairedSimResult"}
    assert imported_names["connectome.data"] == {"select_population"}
    assert imported_names["connectome.sim"] == {"SimConfig", "simulate"}
    assert not any("reference" in m for m in imported_modules)


def test_registry_register_and_unknown_errors() -> None:
    assert {"looming_threat", "vinegar", "female_fly"}.issubset(EXPERIMENTS)
    conn = make_synthetic_connectome(60, seed=0)

    custom_name = "_test_custom_olfactory"
    custom = ExperimentSpec(
        name=custom_name,
        input_pattern=r"^ORN_vinegar$",
        readout_pattern=r"^KCg(?:-|$)",
        drive_amp=5.0,
    )
    try:
        register_experiment(custom)
        assert EXPERIMENTS[custom_name] is custom
        res = run_experiment(conn, custom_name, seed=1)
        assert res.experiment == custom_name
    finally:
        EXPERIMENTS.pop(custom_name, None)

    with pytest.raises(ValueError, match="Unknown experiment"):
        run_experiment(conn, "nonexistent_experiment")

    with pytest.raises(ValueError):
        ExperimentSpec(name="", input_pattern="^LPLC2$", readout_pattern="^DN_escape$")
    with pytest.raises(ValueError):
        ExperimentSpec(name="bad_ramp", input_pattern="^LPLC2$", readout_pattern="^DN_escape$", ramp_start=1.5)


def test_determinism_paired_structure_and_rhythm_drive() -> None:
    conn = make_synthetic_connectome(150, seed=0)
    r1 = run_experiment(conn, "looming_threat", seed=3)
    r2 = run_experiment(conn, "looming_threat", seed=3)
    r_other = run_experiment(conn, "looming_threat", seed=4)

    assert isinstance(r1, PairedSimResult)
    assert r1.experiment == "looming_threat"
    assert r1.seed == 3
    assert np.array_equal(r1.stimulus.counts.toarray(), r2.stimulus.counts.toarray())
    assert np.array_equal(r1.blank.counts.toarray(), r2.blank.counts.toarray())
    assert np.array_equal(r1.delta_rates_hz, r2.delta_rates_hz)
    assert not np.array_equal(r1.delta_rates_hz, r_other.delta_rates_hz)

    expected_blank = simulate(conn, drive_fn=None, cfg=DEFAULT_SIM_CFG, seed=3)
    assert np.array_equal(r1.blank.counts.toarray(), expected_blank.counts.toarray())
    assert np.array_equal(r1.blank.rates_hz, expected_blank.rates_hz)
    assert np.allclose(r1.delta_rates_hz, r1.stimulus.rates_hz - r1.blank.rates_hz)

    with pytest.raises(ValueError):
        r1.delta_rates_hz[0] = 0.0

    # Verify rhythm_drive is forwarded identically to both stimulus and blank
    rhythm = lambda t_ms, c: np.full(len(c.neuron_ids), 2.0 if t_ms >= DEFAULT_SIM_CFG.onset_ms else 0.0)
    r_rhythm = run_experiment(conn, "vinegar", seed=3, rhythm_drive=rhythm)
    expected_rhythm_blank = simulate(conn, drive_fn=None, cfg=DEFAULT_SIM_CFG, seed=3, rhythm_drive=rhythm)
    assert np.array_equal(r_rhythm.blank.rates_hz, expected_rhythm_blank.rates_hz)


def test_all_three_experiments_evoke_targets_readouts_and_pass_gates() -> None:
    conn = make_synthetic_connectome(150, seed=0)
    results = {name: run_experiment(conn, name, seed=0) for name in ("looming_threat", "vinegar", "female_fly")}

    for name, res in results.items():
        spec = EXPERIMENTS[name]
        in_mask = select_population(conn, spec.input_pattern)
        out_mask = select_population(conn, spec.readout_pattern)
        assert in_mask.any() and out_mask.any()
        assert float(res.delta_rates_hz[in_mask].mean()) > 1.0
        assert float(res.delta_rates_hz[out_mask].mean()) > 1.0

        rh_global = rush_hour_check(res.stimulus, res.blank)
        rh_regional = rush_hour_check(res.stimulus, res.blank, conn=conn)
        assert rh_global["passed"] is True, rh_global
        assert rh_regional["passed"] is True, rh_regional

    kcg_mask = select_population(conn, r"^KCg(?:-|$)")
    assert kcg_mask.any()
    assert float(results["vinegar"].delta_rates_hz[kcg_mask].mean()) > 1.0

    gate_with_conn = check_calibration_gate(results, min_delta_hz=1.0, conn=conn)
    assert gate_with_conn["passed"] is True
    assert gate_with_conn["min_observed_delta_hz"] > 1.0
    assert set(gate_with_conn["per_experiment"]) == {"looming_threat", "vinegar", "female_fly"}

    gate_no_conn = check_calibration_gate(list(results.values()), min_delta_hz=1.0)
    assert gate_no_conn["passed"] is True
    assert gate_no_conn["min_observed_delta_hz"] > 1.0

    # Custom female_fly override disabling pC1 arousal still works cleanly
    res_no_mod = run_experiment(conn, "female_fly", seed=0, mod_amp=0.0)
    assert check_calibration_gate(res_no_mod, min_delta_hz=1.0, conn=conn)["passed"] is True


def test_calibration_gate_failure_modes() -> None:
    conn = make_synthetic_connectome(150, seed=0)
    res = run_experiment(conn, "vinegar", seed=0)

    high_thresh = check_calibration_gate(res, min_delta_hz=1e6, conn=conn)
    assert high_thresh["passed"] is False
    assert high_thresh["min_observed_delta_hz"] < 1e6

    empty_gate = check_calibration_gate([], min_delta_hz=1.0)
    assert empty_gate["passed"] is False
    assert empty_gate["per_experiment"] == {}

    zero_res = PairedSimResult(
        stimulus=res.blank,
        blank=res.blank,
        delta_rates_hz=np.zeros_like(res.delta_rates_hz),
        experiment="vinegar",
        seed=0,
    )
    zero_gate = check_calibration_gate(zero_res, min_delta_hz=1.0, conn=conn)
    assert zero_gate["passed"] is False
    assert zero_gate["min_observed_delta_hz"] == pytest.approx(0.0)
    assert check_calibration_gate(zero_res, min_delta_hz=1.0)["passed"] is False


def test_zero_input_warning_require_inputs_and_logging(caplog: pytest.LogCaptureFixture) -> None:
    conn = make_synthetic_connectome(150, seed=0)
    empty_spec_name = "_test_missing_input"
    register_experiment(
        ExperimentSpec(
            name=empty_spec_name,
            input_pattern=r"^NO_SUCH_NEURON$",
            readout_pattern=r"^KCg(?:-|$)",
        )
    )
    try:
        with pytest.raises(ValueError, match="matched 0 input neurons"):
            run_experiment(conn, empty_spec_name, require_inputs=True)

        with caplog.at_level(logging.INFO, logger="connectome.experiments"):
            res = run_experiment(conn, empty_spec_name, seed=0, sim_cfg=SimConfig(duration_ms=100.0, onset_ms=20.0))
            gate = check_calibration_gate(res, min_delta_hz=1.0, conn=conn)
        assert gate["passed"] is False
    finally:
        EXPERIMENTS.pop(empty_spec_name, None)

    msgs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "matched 0 input neurons" in msgs
    assert "run_experiment: experiment=" in msgs
    assert "readout_delta_hz=" in msgs
    assert "check_calibration_gate: passed=" in msgs
