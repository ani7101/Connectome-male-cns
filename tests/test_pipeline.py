"""Entry-point checks for sweep-to-test handoff and the bundled recorded units."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from connectome.appendix import kc_response_scores, load_empirical_kc
from connectome.hypothesis import test_sim_vs_real_null
from connectome.runner import DEFAULT_EXPERIMENTS

ROOT = Path(__file__).resolve().parents[1]
CLI = [sys.executable, str(ROOT / "scripts/run_pipeline.py")]


def test_bundled_population_units():
    frame = load_empirical_kc(ROOT / "data/aragon_gamma_2p.csv")
    assert frame.shape == (13, 3) and frame.attrs["signal"] == "dff"
    assert frame.columns.tolist() == ["fly1", "fly2", "fly3"]
    model, flies = kc_response_scores(np.ones((40, 12)), frame)
    np.testing.assert_allclose(flies, [.44662051, -.80095662, .82419937], atol=1e-7)
    assert test_sim_vs_real_null(model, flies)["partitions_tested"] == 455


def test_cli_native_only(tmp_path):
    subprocess.run([*CLI, "--synthetic", "--native-only", "--n-seeds", "1",
                    "--out-dir", str(tmp_path)], check=True, cwd=tmp_path)
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["graph"] == "synthetic" and report["n_neurons"] == 150
    assert set(report["native_readouts_hz"]) == set(DEFAULT_EXPERIMENTS)
    assert report["integration"]["ci95_hz"] is None
    assert report["integration"]["mean_hz"] == pytest.approx(np.mean(list(report["native_readouts_hz"].values())))
    assert "wiring" not in report and "appendix" not in report
    assert pd.read_csv(tmp_path / "trials.csv").valid.all()


@pytest.mark.parametrize("args", [["--synthetic", "--n-draws", "50"], ["--data-dir", "binary"]])
def test_invalid_inference_fails_before_sweep(args):
    result = subprocess.run([*CLI, *args], capture_output=True, text=True)
    assert result.returncode == 2 and "error:" in result.stderr


def test_dissociation_cli_native_2x2(tmp_path):
    cli = [sys.executable, str(ROOT / "scripts/run_dissociation.py")]
    subprocess.run([*cli, "--synthetic", "--rungs", "--n-seeds", "2", "--nmf-components", "2",
                    "--out-dir", str(tmp_path)], check=True, cwd=tmp_path)
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["rungs"] == ["standard"] and set(report["lesions"]) == {"A", "A_ctrl", "B", "B_ctrl"}
    native = report["readout"]["native"]
    assert native["valid"] and native["n_seeds"] == 2 and np.isfinite(native["ddi"])
    assert report["readout"]["wiring_test"] is None
    assert report["control_matching"]["A"]["degree_bin_mismatches"] > 0
    assert report["readout"]["native_seed_test"]["p"] is None
    assert report["nmf"]["latent"]["native_seed_test"]["p"] is None
    assert len(report["readout"]["factorial"]) == 8  # original x 4 lesions x 2 tasks
    assert report["nmf"]["k"] == 2 and report["nmf"]["excluded_driven_cells"] > 0
    assert report["readout_cells"]["vinegar"] > 0 and report["readout_cells"]["looming_threat"] > 0
    assert (tmp_path / "deficits.csv").exists() and (tmp_path / "latent.csv").exists()


def test_dissociation_full_design_carries_wiring_report(tmp_path):
    cli = [sys.executable, str(ROOT / "scripts/run_dissociation.py")]
    subprocess.run([*cli, "--synthetic", "--n-draws", "4", "--n-seeds", "1", "--n-jobs", "4",
                    "--extra-tasks", "female_fly", "--nmf-components", "2", "--out-dir", str(tmp_path),
                    "--appendix-out", str(tmp_path / "appendix.json")],
                   check=True, cwd=tmp_path, capture_output=True)
    report = json.loads((tmp_path / "report.json").read_text())
    wiring = report["wiring_report"]
    assert json.loads((tmp_path / "appendix.json").read_text()) == wiring["appendix"]
    assert set(wiring["native_readouts_hz"]) == {"vinegar", "looming_threat", "female_fly"}
    assert wiring["response_gate"] and set(wiring["wiring"]) == set(report["intact_wiring"]["tests"])
    assert {"appendix", "spectra", "variance", "integration"} <= set(wiring)
    assert (tmp_path / "wiring/trials.csv").exists() and (tmp_path / "trials.csv").exists()
    trials = pd.read_csv(tmp_path / "wiring/trials.csv")
    assert set(trials.lesion) == {"intact"}


def test_intact_wiring_scores_registered_readouts(tmp_path, monkeypatch):
    """The intact wiring test re-reads archives on registered readouts, not lesion-free ones."""
    import importlib.util
    from types import SimpleNamespace

    from connectome.data import make_synthetic_connectome
    from connectome.experiments import EXPERIMENTS
    from connectome.hypothesis import RUNGS

    spec = importlib.util.spec_from_file_location("run_dissociation", ROOT / "scripts/run_dissociation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    seen = {}

    def fake_summarize(run_dir, conn, roi_map):
        seen["roi_map"] = dict(roi_map)
        return {"trials": pd.DataFrame()}

    def fake_scores(trials, cfg):
        raise ValueError("stop after selectors")

    monkeypatch.setattr(module, "summarize_results", fake_summarize)
    monkeypatch.setattr(module, "wiring_scores", fake_scores)
    cfg = SimpleNamespace(rungs=("standard", *RUNGS), experiments=("vinegar", "looming_threat"), out_dir=tmp_path)
    result = module.intact_wiring_test(make_synthetic_connectome(60, seed=0), cfg, smoke=True)
    assert result == {"withheld": "stop after selectors"}
    assert seen["roi_map"] == {t: EXPERIMENTS[t].readout_pattern for t in cfg.experiments}
    partial = SimpleNamespace(rungs=("standard", RUNGS[0]), experiments=("vinegar",), out_dir=tmp_path)
    assert module.intact_wiring_test(None, partial, smoke=True) is None


def test_failed_seed_withholds_native_sign_flip(tmp_path):
    import importlib.util
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location("run_dissociation", ROOT / "scripts/run_dissociation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = pd.DataFrame([
        dict(rung="standard", draw_id=0, experiment=t, lesion=l, seed_idx=s, deficit=float(l == "A"),
             valid=(s == 0 or l != "B_ctrl"))
        for s in range(2) for t in ("x", "y") for l in ("A", "B", "A_ctrl", "B_ctrl")
    ])
    args = SimpleNamespace(task_x="x", task_y="y", n_draws=4, n_seeds=2, seed=0, out_dir=tmp_path)
    result = module.dissociate(data, args, "test")
    assert result["native_seed_test"]["p"] is None and not result["native"]["valid"]


def test_guard_reevaluation_and_h1_tasks(tmp_path):
    """Re-evaluating with no region floor reproduces the archived flags; --h1-tasks narrows H1."""
    from connectome.data import make_synthetic_connectome
    from connectome.results import iter_archives

    cli = [sys.executable, str(ROOT / "scripts/run_dissociation.py"), "--synthetic", "--n-draws", "4",
           "--n-seeds", "1", "--n-jobs", "4", "--extra-tasks", "female_fly", "--nmf-components", "2",
           "--out-dir", str(tmp_path)]
    subprocess.run(cli, check=True, cwd=tmp_path, capture_output=True)
    base = json.loads((tmp_path / "report.json").read_text())
    conn = make_synthetic_connectome(150, seed=0)
    archived = [v for _, _, v, _ in iter_archives(tmp_path, conn)]
    assert [v for _, _, v, _ in iter_archives(tmp_path, conn, 0)] == archived
    loose = [v for _, _, v, _ in iter_archives(tmp_path, conn, 10**6)]
    assert all(b for a, b in zip(archived, loose) if a) and sum(loose) >= sum(archived)

    subprocess.run([*cli, "--guard-min-region-cells", "0", "--h1-tasks", "looming_threat", "vinegar",
                    "--calibration-seed", "5"], check=True, cwd=tmp_path, capture_output=True)
    report = json.loads((tmp_path / "report.json").read_text())
    assert base["calibration_seed"] == 0 and report["calibration_seed"] == 5
    counts = lambda r: {m: c["rank_counts"] for m, c in r["intact_wiring"]["calibration"].items()}
    assert counts(report) != counts(base)
    assert report["guard_failures"] == base["guard_failures"]
    assert report["guard_policy"] == {"min_region_cells": 0, "source": "re-evaluated from archived rates"}
    assert base["guard_policy"]["min_region_cells"] is None and base["h1_tasks"] == base["tasks"]
    assert report["h1_tasks"] == ["looming_threat", "vinegar"]
    assert set(report["wiring_report"]["native_readouts_hz"]) == {"looming_threat", "vinegar"}
    assert "female_fly" in report["tasks"] and report["nmf"]["k"] == 2
    bad = subprocess.run([*cli, "--h1-tasks", "co2_avoidance"], cwd=tmp_path, capture_output=True, text=True)
    assert bad.returncode == 2 and "subset" in bad.stderr


def test_pipeline_h1_tasks_and_calibration_seed(tmp_path):
    """run_pipeline.py: --h1-tasks narrows H1 and its gate, NMF keeps every task, calibration seed is fixed."""
    from connectome.hypothesis import known_null_calibration

    cli = [sys.executable, str(ROOT / "scripts/run_pipeline.py"), "--synthetic", "--n-draws", "4", "--n-seeds", "1",
           "--n-jobs", "4", "--nmf", "--nmf-components", "2", "--seed", "3", "--calibration-seed", "0",
           "--experiments", "looming_threat", "vinegar", "female_fly", "--out-dir", str(tmp_path)]
    subprocess.run([*cli, "--h1-tasks", "looming_threat", "vinegar"], check=True, cwd=tmp_path, capture_output=True)
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["h1_tasks"] == ["looming_threat", "vinegar"] and report["calibration_seed"] == 0
    assert set(report["native_readouts_hz"]) == {"looming_threat", "vinegar"}
    assert set(report["descriptive_readouts_hz"]) == {"female_fly"}
    scores = pd.read_csv(tmp_path / "scores.csv")
    assert len(scores) == 1 + 5 * 4  # one score per graph, from the two H1 tasks
    expected = known_null_calibration(seed=0)
    assert {r: c["rank_counts"] for r, c in report["calibration"].items()} == {
        r: c["rank_counts"] for r, c in expected.items()}
    assert report["latent"]["k"] == 2  # NMF separability still uses all three tasks
    assert len(pd.read_csv(tmp_path / "latent_separability.csv")) == 1 + 5 * 4
    bad = subprocess.run([*cli, "--h1-tasks", "co2_avoidance"], cwd=tmp_path, capture_output=True, text=True)
    assert bad.returncode == 2 and "subset" in bad.stderr
