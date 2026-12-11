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
from connectome.experiments import run_experiment
from connectome.runner import SweepConfig, SweepJob, _derive_seed, iter_jobs, run_sweep
from connectome.sim import SimConfig
from connectome.types import Connectome
from connectome.wiring import apply_lesion, make_exchangeable_draws, wiring_fingerprint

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
            "rush_hour_passed", "rush_hour_evaluated", "job_spec", "meta_json",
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
