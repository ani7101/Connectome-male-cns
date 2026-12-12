"""Unit tests for src/connectome/experiments.py (Layer 2B)."""

from __future__ import annotations

import ast
import logging
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse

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
from connectome.types import Connectome, PairedSimResult
from connectome.wiring import rewire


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
    assert imported_names["connectome.types"] == {"Connectome", "PairedSimResult", "SimResult"}
    assert imported_names["connectome.data"] == {"select_population"}
    assert imported_names["connectome.sim"] == {"SimConfig", "rush_hour_check", "simulate"}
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
    with pytest.raises(ValueError, match="readout_delta_hz"):
        check_calibration_gate(zero_res, min_delta_hz=1.0)
    with pytest.raises(ValueError, match="requires conn"):
        check_calibration_gate(res, min_delta_hz=1.0, readout_pattern=r"^KCg(?:-|$)")


def test_disconnected_circuit_fails_calibration_gate_with_and_without_conn() -> None:
    base_18 = make_synthetic_connectome(18, seed=0)
    disconnected = Connectome(
        W=scipy.sparse.csr_matrix((18, 18), dtype=np.float32),
        neuron_ids=base_18.neuron_ids,
        signs=base_18.signs,
        regions=base_18.regions,
        cell_types=base_18.cell_types,
        sides=base_18.sides,
        coords=base_18.coords,
        meta=dict(base_18.meta),
    )
    res = run_experiment(disconnected, "vinegar", seed=0)
    assert res.stimulus.meta["readout_pattern"] == EXPERIMENTS["vinegar"].readout_pattern
    assert res.stimulus.meta["n_readout"] > 0
    assert res.stimulus.meta["readout_delta_hz"] == pytest.approx(0.0)
    # Direct stimulation still excites ORN_vinegar, so global positive delta > 0 would fool an unguarded score
    assert float(res.delta_rates_hz[res.delta_rates_hz > 0.0].mean()) > 1.0

    for gate in (
        check_calibration_gate(res, min_delta_hz=1.0, conn=disconnected),
        check_calibration_gate(res, min_delta_hz=1.0),
    ):
        assert gate["passed"] is False
        assert gate["min_observed_delta_hz"] == pytest.approx(0.0)


def test_run_experiment_rush_hour_guard_and_enforcement(caplog: pytest.LogCaptureFixture) -> None:
    conn = make_synthetic_connectome(150, seed=0)
    intact_res = run_experiment(conn, "vinegar", seed=0)
    assert intact_res.stimulus.meta["rush_hour"]["evaluated"] is True
    assert intact_res.stimulus.meta["rush_hour"]["passed"] is True
    assert intact_res.stimulus.meta["rush_hour"]["baseline_source"] == "self_blank"

    shuf = rewire(conn, "rung1_full_shuffle", seed=0)
    with caplog.at_level(logging.WARNING, logger="connectome.experiments"):
        shuf_res = run_experiment(shuf, "vinegar", seed=0)
    rh = shuf_res.stimulus.meta["rush_hour"]
    assert rh["evaluated"] is False
    assert rh["passed"] is False
    assert rh["reason"] == "missing_intact_baseline"
    assert rh["baseline_source"] == "none_shuffled"
    assert isinstance(rh["self_check"]["passed"], bool)
    assert np.isfinite(rh["self_check"]["rate_ratio"])
    assert isinstance(dict(rh["self_check"]["region_ratios"]), dict)
    assert "without an intact baseline" in "\n".join(r.getMessage() for r in caplog.records)

    shuf_vs_paired = run_experiment(shuf, "vinegar", seed=0, baseline=intact_res)
    rh_paired = shuf_vs_paired.stimulus.meta["rush_hour"]
    expected_stim_rh = rush_hour_check(shuf_vs_paired.stimulus, intact_res.stimulus, conn=shuf)
    assert rh_paired["evaluated"] is True
    assert rh_paired["baseline_source"] == "paired_baseline"
    assert rh_paired["rate_ratio"] == pytest.approx(expected_stim_rh["rate_ratio"])
    assert dict(rh_paired["region_ratios"]) == pytest.approx(expected_stim_rh["region_ratios"])
    assert "stimulus" in rh_paired and "blank" in rh_paired

    shuf_vs_sim = run_experiment(shuf, "vinegar", seed=0, baseline=intact_res.stimulus)
    assert shuf_vs_sim.stimulus.meta["rush_hour"]["evaluated"] is True
    assert shuf_vs_sim.stimulus.meta["rush_hour"]["baseline_source"] == "sim_baseline"
    assert shuf_vs_sim.stimulus.meta["rush_hour"]["rate_ratio"] == pytest.approx(expected_stim_rh["rate_ratio"])

    silent_cfg = SimConfig(duration_ms=100.0, onset_ms=20.0, bg_rate_hz=0.0, noise_std=0.0, v_thresh=100.0)
    with pytest.raises(ValueError, match="without an intact baseline"):
        run_experiment(shuf, "vinegar", seed=0, sim_cfg=silent_cfg, enforce_rush_hour=True)
    with pytest.raises(RuntimeError, match="rush_hour_check failed"):
        run_experiment(conn, "vinegar", seed=0, sim_cfg=silent_cfg, enforce_rush_hour=True)

    runaway_cfg = SimConfig(duration_ms=100.0, onset_ms=20.0, bg_rate_hz=500.0, bg_amp=25.0, w_scale=5.0, inh_gain=0.0)
    with pytest.raises(RuntimeError, match="rush_hour_check failed"):
        run_experiment(shuf, "vinegar", seed=0, sim_cfg=runaway_cfg, baseline=intact_res, enforce_rush_hour=True)


def test_shuffled_global_elevation_requires_intact_baseline() -> None:
    n = 24
    regions = np.array(["AL"] * 12 + ["MB"] * 12, dtype=str)
    signs = np.array([1] * 18 + [-1] * 6, dtype=np.int8)
    cell_types = np.array(["ORN_vinegar"] * 4 + ["KCg"] * 14 + ["LN"] * 6, dtype=str)
    W = np.zeros((n, n), dtype=np.float32)
    for i in range(18):
        for j in range(18):
            if i != j:
                W[i, j] = 12.0
        for j in range(18, 24):
            W[i, j] = -40.0
            W[j, i] = 20.0
    conn = Connectome(
        W=scipy.sparse.csr_matrix(W),
        neuron_ids=np.arange(n, dtype=np.int64),
        signs=signs,
        regions=regions,
        cell_types=cell_types,
        meta={"mode": "standard"},
    )
    cfg = SimConfig(duration_ms=250.0, onset_ms=50.0, bg_rate_hz=25.0, bg_amp=4.5, noise_std=1.0, w_scale=0.4, inh_gain=1.0)
    intact_res = run_experiment(conn, "vinegar", seed=0, sim_cfg=cfg)
    assert intact_res.stimulus.rates_hz.mean() < 15.0

    shuf = rewire(conn, "rung1_full_shuffle", seed=0)
    shuf_no_base = run_experiment(shuf, "vinegar", seed=0, sim_cfg=cfg)
    # Both stimulus and blank jump well above intact (~80 Hz < 200 Hz ceiling), fooling self-blank
    assert 40.0 < float(shuf_no_base.stimulus.rates_hz.mean()) < 200.0
    assert 40.0 < float(shuf_no_base.blank.rates_hz.mean()) < 200.0
    rh_no_base = shuf_no_base.stimulus.meta["rush_hour"]
    assert rh_no_base["self_check"]["passed"] is True
    assert rh_no_base["evaluated"] is False
    assert rh_no_base["passed"] is False
    assert rh_no_base["reason"] == "missing_intact_baseline"
    assert rh_no_base["baseline_source"] == "none_shuffled"

    with pytest.raises(ValueError, match="without an intact baseline"):
        run_experiment(shuf, "vinegar", seed=0, sim_cfg=cfg, enforce_rush_hour=True)

    shuf_with_base = run_experiment(shuf, "vinegar", seed=0, sim_cfg=cfg, baseline=intact_res)
    rh_with_base = shuf_with_base.stimulus.meta["rush_hour"]
    assert rh_with_base["evaluated"] is True
    assert rh_with_base["passed"] is False
    assert rh_with_base["rate_ratio"] > 2.5
    assert "seizure_rate_ratio" in rh_with_base["reason"]
    with pytest.raises(RuntimeError, match="rush_hour_check failed"):
        run_experiment(shuf, "vinegar", seed=0, sim_cfg=cfg, baseline=intact_res, enforce_rush_hour=True)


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


def test_extended_battery_registry_and_categories() -> None:
    from connectome.experiments import CORE_EXPERIMENTS, EXTENDED_EXPERIMENTS, TASK_CATEGORIES
    assert EXTENDED_EXPERIMENTS[:3] == CORE_EXPERIMENTS == ("looming_threat", "vinegar", "female_fly")
    assert len(EXTENDED_EXPERIMENTS) == len(set(EXTENDED_EXPERIMENTS)) == 9
    assert set(EXTENDED_EXPERIMENTS) <= set(EXPERIMENTS) and set(TASK_CATEGORIES) == set(EXTENDED_EXPERIMENTS)
    assert {"reward", "threat", "social", "locomotion"} == set(TASK_CATEGORIES.values())
    labels = np.array(["LC4", "DNp01", "ORN_V", "V_ilPN", "PAM01", "PPL101", "MBON05", "pIP10", "dPR1", "MDN", "LBL40"])
    conn = Connectome(W=scipy.sparse.csr_matrix((labels.size, labels.size), dtype=np.float32),
                      neuron_ids=np.arange(labels.size, dtype=np.int64), signs=np.ones(labels.size, dtype=np.int8),
                      regions=np.full(labels.size, "x"), cell_types=labels)
    for name in EXTENDED_EXPERIMENTS[3:]:
        spec = EXPERIMENTS[name]
        assert select_population(conn, spec.input_pattern).any(), name
        assert select_population(conn, spec.readout_pattern).any(), name


def test_calibrate_drive_targets_input_rate_not_readout() -> None:
    from connectome.experiments import calibrate_drive
    conn = make_synthetic_connectome(150, seed=0)
    out = calibrate_drive(conn, "looming_threat", gains=(2.0, 0.5, 1.0), target_input_hz=20.0)
    gains = [row["gain"] for row in out["grid"]]
    assert gains == sorted(gains)
    passing = [r for r in out["grid"] if r["input_rate_hz"] >= 20.0 and r["guard_passed"]]
    assert out["reached"] and out["gain"] == passing[0]["gain"]
    assert out["drive_amp"] == pytest.approx(EXPERIMENTS["looming_threat"].drive_amp * out["gain"])
    unreachable = calibrate_drive(conn, "looming_threat", gains=(0.1,), target_input_hz=1e6)
    assert not unreachable["reached"] and unreachable["gain"] == 0.1
    with pytest.raises(ValueError):
        calibrate_drive(conn, "looming_threat", gains=(0.0,))


def test_apply_drive_calibration_reregisters_and_validates() -> None:
    from connectome.experiments import apply_drive_calibration
    original = EXPERIMENTS["vinegar"]
    try:
        new = apply_drive_calibration({"vinegar": 12.5})
        assert EXPERIMENTS["vinegar"].drive_amp == 12.5 == new["vinegar"].drive_amp
        assert EXPERIMENTS["vinegar"].readout_pattern == original.readout_pattern
        with pytest.raises(ValueError):
            apply_drive_calibration({"vinegar": -1.0})
        with pytest.raises(ValueError):
            apply_drive_calibration({"nope": 1.0})
    finally:
        register_experiment(original)


def test_run_experiment_records_input_rate() -> None:
    conn = make_synthetic_connectome(150, seed=0)
    res = run_experiment(conn, "looming_threat", seed=0)
    mask = select_population(conn, EXPERIMENTS["looming_threat"].input_pattern)
    assert res.stimulus.meta["n_input"] == int(mask.sum())
    assert res.stimulus.meta["input_rate_hz"] == pytest.approx(float(res.stimulus.rates_hz[mask].mean()))
