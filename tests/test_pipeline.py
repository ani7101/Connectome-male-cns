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
    assert len(report["readout"]["factorial"]) == 8  # original x 4 lesions x 2 tasks
    assert report["nmf"]["k"] == 2 and report["nmf"]["excluded_driven_cells"] > 0
    assert report["readout_cells"]["vinegar"] > 0 and report["readout_cells"]["looming_threat"] > 0
    assert (tmp_path / "deficits.csv").exists() and (tmp_path / "latent.csv").exists()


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
