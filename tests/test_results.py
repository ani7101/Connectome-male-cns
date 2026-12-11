"""Layer 4B reductions over actual runner archives and controlled responses."""

from dataclasses import replace

import numpy as np
import pytest

from connectome.data import make_synthetic_connectome
from connectome.results import summarize_results
from connectome.runner import SweepConfig, run_sweep
from connectome.sim import SimConfig


@pytest.fixture
def sweep(tmp_path):
    conn = make_synthetic_connectome(18)
    a, b = np.arange(18) == 0, np.arange(18) == 1
    cfg = SweepConfig(out_dir=tmp_path, experiments=("vinegar",), n_seeds=2, n_draws=2,
                      rungs=("standard", "rung1_full_shuffle"), lesions=("intact", "A", "B", "AB"),
                      lesion_masks={"A": a, "B": b, "AB": a | b},
                      sim_cfg=SimConfig(duration_ms=10, onset_ms=5))
    jobs = run_sweep(conn, cfg)
    return conn, jobs


def _update(path, **fields):
    with np.load(path, allow_pickle=False) as z:
        contents = dict(z)
    np.savez(path, **{**contents, **fields})


def test_reduction(sweep, tmp_path):
    conn, jobs = sweep
    for job in jobs:
        value = {"intact": 10, "A": 8, "B": 7, "AB": 2}[job["lesion"]]
        delta = np.zeros(18)
        delta[5] = value + 4 * job["draw_id"] + job["seed_idx"]
        _update(job["out_path"], delta_rates_hz=delta, rush_hour_evaluated=True,
                rush_hour_passed=not (job["draw_id"] and job["seed_idx"] and job["lesion"] == "intact"))
    result = summarize_results(tmp_path, conn, {"single": np.arange(18) == 5, "olfactory": "^ORN"})
    assert len(result["trials"]) == 4 * len(jobs)
    table = result["activations"].query("lesion == 'intact' and rung == 'standard'").set_index("roi")
    assert table.loc["gamma_kc", "mean"] == pytest.approx(10.5 / 3)
    assert table.loc["whole_brain", "mean"] == pytest.approx(10.5 / 18)
    assert table.loc["olfactory", "mean"] == 0
    shuffled = result["activations"].query("rung != 'standard' and roi == 'single' and lesion == 'intact'").iloc[0]
    assert (shuffled.n_trials, shuffled.n, shuffled["mean"]) == (3, 2, 12.25)
    assert set(result["deficits"].query("roi == 'single'")["mean"]) == {2, 3, 8}
    interaction = result["interactions"].query("roi == 'single'").set_index("rung")
    assert interaction.loc["standard", "mean"] == 3
    assert interaction.loc["rung1_full_shuffle", "n_trials"] == 3


def test_failed_guards_and_missing_pairs(sweep, tmp_path):
    conn, jobs = sweep
    for job in jobs:
        _update(job["out_path"], rush_hour_passed=True, rush_hour_evaluated=job["lesion"] == "A")
    result = summarize_results(tmp_path, conn)
    assert set(result["activations"].lesion) == {"A"}
    assert result["deficits"].empty and result["interactions"].empty
    assert not result["trials"].valid.all()


def test_archive_validation(sweep, tmp_path):
    conn, jobs = sweep
    with pytest.raises(ValueError, match="fingerprint"):
        summarize_results(tmp_path, replace(conn, neuron_ids=conn.neuron_ids[::-1]))
    with pytest.raises(ValueError, match="boolean"):
        summarize_results(tmp_path, conn, {"bad": np.ones(18)})
    with pytest.raises(FileNotFoundError):
        summarize_results(tmp_path / "absent", conn)
    _update(jobs[0]["out_path"], wired_fingerprint="other")
    with pytest.raises(ValueError, match="Inconsistent wiring"):
        summarize_results(tmp_path, conn)
