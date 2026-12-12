"""Unit tests for src/connectome/runner.py (Layer 3A)."""

from __future__ import annotations

import ast
import json
import logging
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse

from connectome.data import make_synthetic_connectome, select_population
from connectome.experiments import EXPERIMENTS, ExperimentSpec, register_experiment, run_experiment
import connectome.runner as runner_mod
from connectome.runner import SweepConfig, SweepJob, _derive_seed, iter_jobs, run_sweep
from connectome.sim import SimConfig
from connectome.types import Connectome
import connectome.wiring as wiring_mod
from connectome.wiring import apply_lesion, make_exchangeable_draws, rewire, wiring_fingerprint

_FAST_SIM = SimConfig(dt_ms=1.0, bin_ms=50.0, duration_ms=150.0, onset_ms=50.0, bg_rate_hz=25.0, bg_amp=4.5, noise_std=1.0, w_scale=0.15, inh_gain=1.1)


def test_layer3a_boundary_and_no_reference_imports() -> None:
    runner_path = Path(__file__).resolve().parents[1] / "src" / "connectome" / "runner.py"
    tree = ast.parse(runner_path.read_text())
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)

    allowed = {"connectome.types", "connectome.data", "connectome.wiring", "connectome.sim", "connectome.experiments"}
    connectome_imports = {m for m in imported_modules if m.startswith("connectome")}
    assert connectome_imports.issubset(allowed)
    assert "connectome.types" in connectome_imports
    assert not any(m in connectome_imports for m in ("connectome.spectral", "connectome.aggregate", "connectome.results", "connectome.appendix", "connectome.hypothesis", "connectome.rl"))
    assert not any("reference" in m for m in imported_modules)


def test_sweep_config_validation_and_immutability(tmp_path: Path) -> None:
    mask = np.array([True, False, True], dtype=bool)
    cfg = SweepConfig(
        rungs=["standard", "rung1_full_shuffle"],
        experiments=["looming_threat"],
        lesions=["intact", "lplc2_lesion"],
        lesion_masks={"lplc2_lesion": mask},
        rewire_kwargs={"n_swaps": 50},
        out_dir=str(tmp_path / "sweep"),
    )
    assert isinstance(cfg.rungs, tuple) and isinstance(cfg.experiments, tuple) and isinstance(cfg.lesions, tuple)
    assert isinstance(cfg.out_dir, Path)
    with pytest.raises(ValueError):
        cfg.lesion_masks["lplc2_lesion"][0] = False
    with pytest.raises(TypeError):
        cfg.lesion_masks["other"] = mask  # type: ignore[index]
    with pytest.raises(TypeError):
        cfg.rewire_kwargs["n_swaps"] = 10  # type: ignore[index]

    with pytest.raises(ValueError, match="Unknown rungs"):
        SweepConfig(rungs=("bad_rung",))
    with pytest.raises(ValueError, match="Unknown experiments"):
        SweepConfig(experiments=("bad_expt",))
    with pytest.raises(ValueError, match="n_draws"):
        SweepConfig(n_draws=0)
    with pytest.raises(ValueError, match="n_seeds"):
        SweepConfig(n_seeds=0)
    with pytest.raises(ValueError, match="n_jobs"):
        SweepConfig(n_jobs=0)
    with pytest.raises(ValueError, match="n_draws"):
        SweepConfig(n_draws=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Missing lesion_masks"):
        SweepConfig(lesions=("intact", "missing_mask"))
    with pytest.raises(ValueError, match="lesion_mode"):
        SweepConfig(lesion_mode="sideways")
    with pytest.raises(TypeError):
        SweepConfig(rungs="standard")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty and unique"):
        SweepConfig(rungs=("standard", "standard"))


def test_iter_jobs_sharding_coverage_and_cross_process_determinism(tmp_path: Path) -> None:
    cfg = SweepConfig(
        rungs=("standard", "rung1_full_shuffle", "rung3_degree_strength_swap"),
        n_draws=4,
        experiments=("looming_threat", "vinegar"),
        lesions=("intact", "custom"),
        lesion_masks={"custom": np.ones(10, dtype=bool)},
        n_seeds=2,
        base_seed=7,
        out_dir=tmp_path,
    )
    all_jobs = iter_jobs(cfg)
    # standard has 1 draw; 2 shuffled rungs have 4 draws each -> 9 draws * 2 expts * 2 lesions * 2 seeds = 72
    assert len(all_jobs) == (1 + 4 + 4) * 2 * 2 * 2
    std_draws = {j.draw_id for j in all_jobs if j.rung == "standard"}
    r1_draws = {j.draw_id for j in all_jobs if j.rung == "rung1_full_shuffle"}
    assert std_draws == {0}
    assert r1_draws == {0, 1, 2, 3}
    assert len({j.out_path for j in all_jobs}) == len(all_jobs)
    assert all_jobs == iter_jobs(cfg)

    for num_shards in (1, 3, 7):
        sharded = [iter_jobs(cfg, shard_id=s, num_shards=num_shards) for s in range(num_shards)]
        seen_indices = [j.job_index for part in sharded for j in part]
        assert len(seen_indices) == len(all_jobs)
        assert set(seen_indices) == set(range(len(all_jobs)))
        reconstructed = {j.job_index: j for part in sharded for j in part}
        assert [reconstructed[i] for i in range(len(all_jobs))] == all_jobs

    with pytest.raises(ValueError):
        iter_jobs(cfg, shard_id=-1, num_shards=2)
    with pytest.raises(ValueError):
        iter_jobs(cfg, shard_id=2, num_shards=2)

    # Cross-process seed determinism independent of PYTHONHASHSEED
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    script = (
        "import json; from connectome.runner import SweepConfig, iter_jobs; "
        "cfg = SweepConfig(rungs=('standard', 'rung1_full_shuffle'), n_draws=2, experiments=('vinegar',), n_seeds=2, base_seed=19); "
        "print(json.dumps([j.seed for j in iter_jobs(cfg)]))"
    )
    seeds_a = json.loads(subprocess.check_output([sys.executable, "-c", script], env={**os.environ, "PYTHONPATH": src_dir, "PYTHONHASHSEED": "1"}, text=True))
    seeds_b = json.loads(subprocess.check_output([sys.executable, "-c", script], env={**os.environ, "PYTHONPATH": src_dir, "PYTHONHASHSEED": "999"}, text=True))
    assert seeds_a == seeds_b
    assert len(set(seeds_a)) == len(seeds_a)


def test_run_sweep_end_to_end_wiring_lesion_resume_and_parallel(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    conn = make_synthetic_connectome(60, seed=0)
    base_fp = wiring_fingerprint(conn)
    kc_mask = select_population(conn, r"^KCg(?:-|$)")
    assert kc_mask.any()

    cfg1 = SweepConfig(
        rungs=("standard", "rung1_full_shuffle", "rung3_degree_strength_swap"),
        n_draws=2,
        experiments=("vinegar",),
        lesions=("intact", "kc_lesion"),
        lesion_masks={"kc_lesion": kc_mask},
        n_seeds=1,
        base_seed=5,
        out_dir=tmp_path / "seq",
        n_jobs=1,
        sim_cfg=_FAST_SIM,
    )
    with caplog.at_level(logging.DEBUG, logger="connectome.runner"):
        records = run_sweep(conn, cfg1)

    assert len(records) == (1 + 2 + 2) * 1 * 2 * 1
    assert all(not r["skipped"] for r in records)
    assert all(r["rush_hour_evaluated"] is True for r in records)
    assert all(r["base_fingerprint"] == base_fp for r in records)

    # Verify .npz contents and rewire -> apply_lesion -> run_experiment ordering
    r1_lesion_rec = next(r for r in records if r["rung"] == "rung1_full_shuffle" and r["draw_id"] == 1 and r["lesion"] == "kc_lesion")
    assert r1_lesion_rec["wired_fingerprint"] != base_fp
    assert r1_lesion_rec["lesioned_fingerprint"] != r1_lesion_rec["wired_fingerprint"]

    with np.load(r1_lesion_rec["out_path"], allow_pickle=False) as zf:
        expected_keys = {
            "delta_rates_hz", "stim_rates_hz", "blank_rates_hz",
            "base_fingerprint", "wired_fingerprint", "lesioned_fingerprint",
            "job_input_digest", "rush_hour_passed", "rush_hour_evaluated",
            "job_spec", "meta_json",
        }
        assert expected_keys.issubset(zf.files)
        assert zf["delta_rates_hz"].shape == (60,)
        assert bool(zf["rush_hour_evaluated"].item()) is True
        meta = json.loads(str(zf["meta_json"].item()))
        assert meta["lesioned_fingerprint"] == r1_lesion_rec["lesioned_fingerprint"]
        cached_delta = zf["delta_rates_hz"].copy()

    # Independently reproduce draw 1 + lesion + experiment to prove ordering
    std_seed = _derive_seed(cfg1.base_seed, "standard", 0, "vinegar", "intact", 0)
    std_res = run_experiment(conn, "vinegar", seed=std_seed, sim_cfg=_FAST_SIM)
    r_seed = _derive_seed(cfg1.base_seed, "rung1_full_shuffle", 0, "__draws__", "__intact__", 0)
    drawn = make_exchangeable_draws(conn, "rung1_full_shuffle", cfg1.n_draws, seed=r_seed)
    lesioned_manual = apply_lesion(drawn[1], kc_mask, mode=cfg1.lesion_mode)
    assert wiring_fingerprint(lesioned_manual) == r1_lesion_rec["lesioned_fingerprint"]
    manual_res = run_experiment(lesioned_manual, "vinegar", seed=r1_lesion_rec["seed"], sim_cfg=_FAST_SIM, baseline=std_res)
    np.testing.assert_allclose(cached_delta, manual_res.delta_rates_hz)

    # Resume check: re-running with same connectome skips everything without touching files
    mtime_before = Path(r1_lesion_rec["out_path"]).stat().st_mtime_ns
    with caplog.at_level(logging.DEBUG, logger="connectome.runner"):
        resumed = run_sweep(conn, cfg1)
    assert all(r["skipped"] is True for r in resumed)
    assert Path(r1_lesion_rec["out_path"]).stat().st_mtime_ns == mtime_before
    assert any("resume skip" in m for m in caplog.messages)
    assert any("run_sweep done" in m for m in caplog.messages)

    # Parallel ProcessPoolExecutor (n_jobs=2) matches n_jobs=1 identically
    cfg2 = SweepConfig(**{**cfg1.__dict__, "out_dir": tmp_path / "par", "n_jobs": 2})
    par_records = run_sweep(conn, cfg2)
    assert len(par_records) == len(records)
    for seq_r, par_r in zip(records, par_records):
        assert seq_r["wired_fingerprint"] == par_r["wired_fingerprint"]
        assert seq_r["lesioned_fingerprint"] == par_r["lesioned_fingerprint"]
        assert seq_r["rush_hour_passed"] == par_r["rush_hour_passed"]
        with np.load(seq_r["out_path"], allow_pickle=False) as zs, np.load(par_r["out_path"], allow_pickle=False) as zp:
            np.testing.assert_array_equal(zs["delta_rates_hz"], zp["delta_rates_hz"])
            np.testing.assert_array_equal(zs["stim_rates_hz"], zp["stim_rates_hz"])
            np.testing.assert_array_equal(zs["blank_rates_hz"], zp["blank_rates_hz"])

    # Altered connectome without overwrite=True raises ValueError
    W_mod = conn.W.tolil()
    W_mod[0, 1] = 9.0
    conn_altered = Connectome(
        W=W_mod.tocsr(), neuron_ids=conn.neuron_ids, signs=conn.signs, regions=conn.regions,
        cell_types=conn.cell_types, sides=conn.sides, coords=conn.coords, meta=dict(conn.meta),
    )
    with pytest.raises(ValueError, match="Stale cache fingerprint mismatch"):
        run_sweep(conn_altered, cfg1)

    # With overwrite=True it replaces cached outputs with new base_fingerprint
    cfg_overwrite = SweepConfig(**{**cfg1.__dict__, "overwrite": True})
    overwritten = run_sweep(conn_altered, cfg_overwrite)
    alt_fp = wiring_fingerprint(conn_altered)
    assert all(not r["skipped"] and r["base_fingerprint"] == alt_fp for r in overwritten)


def test_run_sweep_rung5_radius_guard_sharding_and_warning_log(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    conn = make_synthetic_connectome(60, seed=0)
    bad_r5 = SweepConfig(rungs=("rung5_spatial_swap",), n_draws=2, experiments=("looming_threat",), out_dir=tmp_path / "bad_r5", sim_cfg=_FAST_SIM)
    with pytest.raises(ValueError, match="radius"):
        run_sweep(conn, bad_r5)

    good_r5 = SweepConfig(
        rungs=("standard", "rung5_spatial_swap"),
        n_draws=2,
        experiments=("looming_threat",),
        rewire_kwargs={"radius": 50.0, "n_swaps": 40},
        out_dir=tmp_path / "shards",
        sim_cfg=_FAST_SIM,
    )
    r_s0 = run_sweep(conn, good_r5, shard_id=0, num_shards=2)
    r_s1 = run_sweep(conn, good_r5, shard_id=1, num_shards=2)
    combined = sorted(r_s0 + r_s1, key=lambda r: r["job_index"])
    assert len(combined) == 3
    assert [r["job_index"] for r in combined] == [0, 1, 2]

    full_cfg = SweepConfig(**{**good_r5.__dict__, "out_dir": tmp_path / "full"})
    r_full = run_sweep(conn, full_cfg)
    for c_rec, f_rec in zip(combined, r_full):
        assert c_rec["wired_fingerprint"] == f_rec["wired_fingerprint"]
        with np.load(c_rec["out_path"], allow_pickle=False) as zc, np.load(f_rec["out_path"], allow_pickle=False) as zf:
            np.testing.assert_array_equal(zc["delta_rates_hz"], zf["delta_rates_hz"])

    # Trigger a rush_hour warning when shuffled/lesioned network collapses relative to intact baseline
    all_lesion = np.ones(60, dtype=bool)
    warn_cfg = SweepConfig(
        rungs=("standard",), experiments=("vinegar",), lesions=("intact", "all_dead"),
        lesion_masks={"all_dead": all_lesion}, lesion_mode="both",
        out_dir=tmp_path / "warn", sim_cfg=_FAST_SIM,
    )
    with caplog.at_level(logging.WARNING, logger="connectome.runner"):
        warn_recs = run_sweep(conn, warn_cfg)
    assert warn_recs[1]["rush_hour_evaluated"] is True and warn_recs[1]["rush_hour_passed"] is False
    assert any("rush_hour_check failures" in m for m in caplog.messages)


def test_sweep_config_rejects_unsafe_path_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    mask = np.array([True, False, True], dtype=bool)
    bad_labels = ["", "   ", "\t\n", ".", "..", "/abs/path", "a/b", "a\\b", "../escape", "bad\x00label"]
    for bad in bad_labels:
        with pytest.raises(ValueError):
            SweepConfig(lesions=(bad,), lesion_masks={bad: mask})
        with pytest.raises(ValueError):
            SweepConfig(rungs=(bad,))
        with pytest.raises(ValueError):
            SweepConfig(experiments=(bad,))

    for bad_exp in (".", "..", "/abs", "dir/exp", "dir\\exp", "bad\x00exp"):
        monkeypatch.setitem(EXPERIMENTS, bad_exp, ExperimentSpec(bad_exp, r"^ORN_", r"^KCg"))
        with pytest.raises(ValueError, match="invalid path-component label"):
            SweepConfig(experiments=(bad_exp,))


def test_resume_invalidates_on_any_result_changing_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    conn = make_synthetic_connectome(60, seed=0)
    kc_mask = select_population(conn, r"^KCg(?:-|$)")
    cfg = SweepConfig(
        rungs=("standard", "rung5_spatial_swap"),
        n_draws=1,
        experiments=("vinegar",),
        lesions=("intact", "kc_lesion"),
        lesion_masks={"kc_lesion": kc_mask},
        rewire_kwargs={"radius": 50.0, "n_swaps": 20},
        out_dir=tmp_path / "digest_cache",
        sim_cfg=_FAST_SIM,
    )
    recs = run_sweep(conn, cfg)
    assert all(r["job_input_digest"] for r in recs)

    # 1) SimConfig change
    sim_changed = SimConfig(**{**_FAST_SIM.__dict__, "bg_rate_hz": 30.0})
    with pytest.raises(ValueError, match="Stale cache job input mismatch"):
        run_sweep(conn, SweepConfig(**{**cfg.__dict__, "sim_cfg": sim_changed}))

    # 2) Lesion mask contents change under same lesion name
    flipped_mask = kc_mask.copy()
    flipped_mask[0] = not flipped_mask[0]
    with pytest.raises(ValueError, match="Stale cache job input mismatch"):
        run_sweep(conn, SweepConfig(**{**cfg.__dict__, "lesion_masks": {"kc_lesion": flipped_mask}}))

    # 3) rewire_kwargs (radius) change
    with pytest.raises(ValueError, match="Stale cache job input mismatch"):
        run_sweep(conn, SweepConfig(**{**cfg.__dict__, "rewire_kwargs": {"radius": 60.0, "n_swaps": 20}}))

    # 4) ExperimentSpec change
    orig_v = EXPERIMENTS["vinegar"]
    mod_v = ExperimentSpec(
        name="vinegar", input_pattern=orig_v.input_pattern, readout_pattern=orig_v.readout_pattern,
        drive_amp=orig_v.drive_amp + 5.0,
    )
    with monkeypatch.context() as mp:
        mp.setitem(EXPERIMENTS, "vinegar", mod_v)
        with pytest.raises(ValueError, match="Stale cache job input mismatch"):
            run_sweep(conn, cfg)

    # 5) conn.coords change (base_fingerprint unchanged)
    new_coords = conn.coords.copy()
    new_coords[0, 0] += 10.0
    conn_coords = Connectome(
        W=conn.W, neuron_ids=conn.neuron_ids, signs=conn.signs, regions=conn.regions,
        cell_types=conn.cell_types, sides=conn.sides, coords=new_coords, meta=dict(conn.meta),
    )
    assert wiring_fingerprint(conn_coords) == wiring_fingerprint(conn)
    with pytest.raises(ValueError, match="Stale cache job input mismatch"):
        run_sweep(conn_coords, cfg)

    # 6) conn.cell_types change (base_fingerprint unchanged)
    new_types = conn.cell_types.copy()
    new_types[0] = "KCg-custom"
    conn_types = Connectome(
        W=conn.W, neuron_ids=conn.neuron_ids, signs=conn.signs, regions=conn.regions,
        cell_types=new_types, sides=conn.sides, coords=conn.coords, meta=dict(conn.meta),
    )
    assert wiring_fingerprint(conn_types) == wiring_fingerprint(conn)
    with pytest.raises(ValueError, match="Stale cache job input mismatch"):
        run_sweep(conn_types, cfg)

    # overwrite=True succeeds and updates job_input_digest
    overwritten = run_sweep(conn_coords, SweepConfig(**{**cfg.__dict__, "overwrite": True}))
    assert all(not r["skipped"] for r in overwritten)
    assert overwritten[0]["job_input_digest"] != recs[0]["job_input_digest"]


def test_lazy_shard_draws_only_materialize_pending_and_match_exchangeable_draws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = make_synthetic_connectome(60, seed=0)
    cfg = SweepConfig(
        rungs=("rung1_full_shuffle", "rung5_spatial_swap"),
        n_draws=10,
        experiments=("vinegar",),
        lesions=("intact",),
        rewire_kwargs={"radius": 50.0, "n_swaps": 20},
        out_dir=tmp_path / "lazy_resume",
        sim_cfg=_FAST_SIM,
    )
    full_recs = run_sweep(conn, cfg)
    target_rec = next(r for r in full_recs if r["rung"] == "rung1_full_shuffle" and r["draw_id"] == 7)
    Path(target_rec["out_path"]).unlink()

    rewire_calls: list[tuple[str, int]] = []

    def _spy_rewire(c: Connectome, mode: str, seed: int = 0, **kw: object) -> Connectome:
        rewire_calls.append((mode, int(seed)))
        return rewire(c, mode, seed=seed, **kw)

    def _forbid_all(*_args: object, **_kwargs: object) -> list[Connectome]:
        raise AssertionError("make_exchangeable_draws must not be called")

    monkeypatch.setattr(runner_mod, "rewire", _spy_rewire)
    monkeypatch.setattr(wiring_mod, "make_exchangeable_draws", _forbid_all)

    resumed = run_sweep(conn, cfg)
    assert sum(1 for r in resumed if not r["skipped"]) == 1
    assert sum(1 for r in resumed if r["skipped"]) == 19
    # Only: 1 standard (baseline), 1 rung1 hub, 1 rung1 draw_id=7 (never rung5 or unused draws)
    assert [m for m, _ in rewire_calls] == ["standard", "rung1_full_shuffle", "rung1_full_shuffle"]

    r1_seed = _derive_seed(cfg.base_seed, "rung1_full_shuffle", 0, "__draws__", "__intact__", 0)
    monkeypatch.undo()
    expected_r1 = make_exchangeable_draws(conn, "rung1_full_shuffle", 10, seed=r1_seed, radius=50.0, n_swaps=20)
    resumed_target = next(r for r in resumed if r["rung"] == "rung1_full_shuffle" and r["draw_id"] == 7)
    assert resumed_target["wired_fingerprint"] == wiring_fingerprint(expected_r1[7])

    # Single-shard execution of rung5_spatial_swap only materializes that shard's draw_id
    rewire_calls.clear()
    monkeypatch.setattr(runner_mod, "rewire", _spy_rewire)
    shard_cfg = SweepConfig(
        rungs=("rung5_spatial_swap",),
        n_draws=10,
        experiments=("vinegar",),
        lesions=("intact",),
        rewire_kwargs={"radius": 50.0, "n_swaps": 20},
        out_dir=tmp_path / "lazy_shard",
        sim_cfg=_FAST_SIM,
    )
    shard_recs = run_sweep(conn, shard_cfg, shard_id=3, num_shards=10)
    assert len(shard_recs) == 1 and shard_recs[0]["draw_id"] == 3
    assert [m for m, _ in rewire_calls] == ["standard", "rung5_spatial_swap", "rung5_spatial_swap"]
    monkeypatch.undo()
    r5_seed = _derive_seed(shard_cfg.base_seed, "rung5_spatial_swap", 0, "__draws__", "__intact__", 0)
    expected_r5 = make_exchangeable_draws(conn, "rung5_spatial_swap", 10, seed=r5_seed, radius=50.0, n_swaps=20)
    assert shard_recs[0]["wired_fingerprint"] == wiring_fingerprint(expected_r5[3])


def test_custom_and_modified_experiment_spec_in_process_pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    conn = make_synthetic_connectome(60, seed=0)
    kc_mask = select_population(conn, r"^KCg(?:-|$)")
    orig_vinegar = EXPERIMENTS["vinegar"]

    # Baseline run with unmodified built-in vinegar
    orig_cfg = SweepConfig(
        rungs=("rung1_full_shuffle",), n_draws=1, experiments=("vinegar",),
        lesions=("intact",), out_dir=tmp_path / "orig_v", n_jobs=1, sim_cfg=_FAST_SIM,
    )
    orig_rec = run_sweep(conn, orig_cfg)[0]
    with np.load(orig_rec["out_path"], allow_pickle=False) as zo:
        orig_delta = zo["delta_rates_hz"].copy()

    custom_spec = ExperimentSpec(
        name="custom_kc_drive", input_pattern=r"^ORN_", readout_pattern=r"^KCg(?:-|$)",
        drive_amp=8.0, ramp=True, ramp_start=0.2,
    )
    mod_vinegar = ExperimentSpec(
        name="vinegar", input_pattern=orig_vinegar.input_pattern, readout_pattern=orig_vinegar.readout_pattern,
        drive_amp=25.0, ramp=True, ramp_start=0.2,
    )
    monkeypatch.setitem(EXPERIMENTS, custom_spec.name, custom_spec)
    monkeypatch.setitem(EXPERIMENTS, mod_vinegar.name, mod_vinegar)

    seq_cfg = SweepConfig(
        rungs=("standard", "rung1_full_shuffle"), n_draws=1,
        experiments=("custom_kc_drive", "vinegar"), lesions=("intact", "kc_lesion"),
        lesion_masks={"kc_lesion": kc_mask}, out_dir=tmp_path / "seq_custom", n_jobs=1, sim_cfg=_FAST_SIM,
    )
    par_cfg = SweepConfig(**{**seq_cfg.__dict__, "out_dir": tmp_path / "par_custom", "n_jobs": 2})

    seq_recs = run_sweep(conn, seq_cfg)
    par_recs = run_sweep(conn, par_cfg)
    assert len(seq_recs) == len(par_recs) == 8
    for sr, pr in zip(seq_recs, par_recs):
        assert sr["wired_fingerprint"] == pr["wired_fingerprint"]
        assert sr["lesioned_fingerprint"] == pr["lesioned_fingerprint"]
        assert sr["job_input_digest"] == pr["job_input_digest"]
        with np.load(sr["out_path"], allow_pickle=False) as zs, np.load(pr["out_path"], allow_pickle=False) as zp:
            np.testing.assert_array_equal(zs["delta_rates_hz"], zp["delta_rates_hz"])
            np.testing.assert_array_equal(zs["stim_rates_hz"], zp["stim_rates_hz"])
            np.testing.assert_array_equal(zs["blank_rates_hz"], zp["blank_rates_hz"])

    par_v = next(r for r in par_recs if r["rung"] == "rung1_full_shuffle" and r["experiment"] == "vinegar" and r["lesion"] == "intact")
    with np.load(par_v["out_path"], allow_pickle=False) as zv:
        assert not np.allclose(zv["delta_rates_hz"], orig_delta)


def test_default_rungs_run_without_radius(tmp_path):
    cfg = SweepConfig(out_dir=tmp_path, sim_cfg=_FAST_SIM, n_draws=1, experiments=("vinegar",))
    assert cfg.rungs == tuple(runner_mod.REWIRING_MODES)[:-1]
    records = run_sweep(make_synthetic_connectome(18), cfg)
    assert len(records) == 5
    with pytest.raises(ValueError, match="sweep provenance"):
        run_sweep(make_synthetic_connectome(18), SweepConfig(**{**vars(cfg), "n_seeds": 2}))


def test_block_sharding_partitions_contiguously_and_keeps_seeds(tmp_path: Path) -> None:
    masks = {"A": np.zeros(150, dtype=bool)}
    masks["A"][:5] = True
    cfg = SweepConfig(rungs=("standard", "rung1_full_shuffle"), n_draws=3, experiments=("vinegar", "looming_threat"),
                      lesions=("intact", "A"), lesion_masks=masks, n_seeds=2, out_dir=tmp_path)
    full = iter_jobs(cfg)
    shards = [iter_jobs(cfg, s, 4, strategy="block") for s in range(4)]
    flat = [j for shard in shards for j in shard]
    assert [j.job_index for j in flat] == [j.job_index for j in full]
    assert [j.seed for j in flat] == [j.seed for j in full]
    for shard in shards:
        idx = [j.job_index for j in shard]
        assert idx == list(range(idx[0], idx[-1] + 1))
    assert len({(j.rung, j.draw_id) for j in shards[0]}) <= 2
    with pytest.raises(ValueError):
        iter_jobs(cfg, 0, 2, strategy="nope")


def test_common_lesion_seeds_pair_lesions_with_intact(tmp_path: Path) -> None:
    masks = {"A": np.zeros(150, dtype=bool), "B": np.ones(150, dtype=bool)}
    base = dict(rungs=("standard",), experiments=("vinegar",), lesions=("intact", "A", "B"),
                lesion_masks=masks, n_seeds=2, out_dir=tmp_path)
    paired = iter_jobs(SweepConfig(**base, common_lesion_seeds=True))
    for seed_idx in range(2):
        assert len({j.seed for j in paired if j.seed_idx == seed_idx}) == 1
    unpaired = iter_jobs(SweepConfig(**base))
    assert len({j.seed for j in unpaired if j.seed_idx == 0}) == 3


def test_rhythm_and_pairing_enter_provenance_only_when_set(tmp_path: Path) -> None:
    from connectome.runner import DEFAULT_EXPERIMENTS, _sweep_provenance
    from connectome.sim import RhythmDrive
    conn = make_synthetic_connectome(150, seed=0)
    specs = {name: EXPERIMENTS[name] for name in DEFAULT_EXPERIMENTS}
    digest = lambda cfg: _sweep_provenance(cfg, "fp", "meta", specs)["sweep_digest"]
    plain = SweepConfig(rungs=("standard",), out_dir=tmp_path)
    assert digest(plain) == digest(SweepConfig(rungs=("standard",), out_dir=tmp_path / "other"))
    assert digest(plain) != digest(SweepConfig(rungs=("standard",), out_dir=tmp_path, rhythm=RhythmDrive()))
    assert digest(plain) != digest(SweepConfig(rungs=("standard",), out_dir=tmp_path, common_lesion_seeds=True))
    with pytest.raises(TypeError):
        SweepConfig(rungs=("standard",), out_dir=tmp_path, rhythm=lambda t, c: 0.0)
    cfg = SweepConfig(rungs=("standard",), experiments=("vinegar",), out_dir=tmp_path / "r",
                      rhythm=RhythmDrive(8.0, 3.0), sim_cfg=_FAST_SIM)
    records = run_sweep(conn, cfg)
    assert len(records) == 1 and records[0]["rush_hour_evaluated"]
    again = run_sweep(conn, cfg)
    assert again[0]["skipped"]


def test_pipelined_rewires_match_serial_and_version_swap_sampler(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Draws rewired on workers ahead of their simulations give the serial results exactly."""
    conn = make_synthetic_connectome(60, seed=0)
    common = dict(rungs=("standard", "rung1_full_shuffle", "rung3_degree_strength_swap"), n_draws=4,
                  experiments=("vinegar",), lesions=("intact",), n_seeds=1, base_seed=2,
                  rewire_kwargs={"n_swaps": 30}, sim_cfg=_FAST_SIM)
    serial = run_sweep(conn, SweepConfig(**common, out_dir=tmp_path / "serial", n_jobs=1))
    pooled = run_sweep(conn, SweepConfig(**common, out_dir=tmp_path / "pooled", n_jobs=3))
    assert [r["wired_fingerprint"] for r in serial] == [r["wired_fingerprint"] for r in pooled]
    assert len({r["wired_fingerprint"] for r in pooled}) == 1 + 4 + 4
    for a, b in zip(serial, pooled):
        with np.load(a["out_path"]) as za, np.load(b["out_path"]) as zb:
            np.testing.assert_array_equal(za["delta_rates_hz"], zb["delta_rates_hz"])
            assert za["sweep_digest"].item() == zb["sweep_digest"].item()
    specs = {"vinegar": runner_mod.EXPERIMENTS["vinegar"]}
    fp, md = wiring_fingerprint(conn), runner_mod.connectome_meta_digest(conn)
    # Caches from the earlier per-swap sampler must not resume into a swap-rung sweep.
    versioned = runner_mod._sweep_provenance(SweepConfig(**common), fp, md, specs)
    monkeypatch.setattr(runner_mod, "_SWAP_RUNGS", ())
    assert versioned["sweep_digest"] != runner_mod._sweep_provenance(SweepConfig(**common), fp, md, specs)["sweep_digest"]
