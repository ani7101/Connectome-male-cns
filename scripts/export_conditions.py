"""Regenerate the FlyScope paired condition traces on the fixed synthetic graph."""

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from connectome.data import make_synthetic_connectome, select_population
from connectome.experiments import DEFAULT_SIM_CFG, EXPERIMENTS, run_experiment
from connectome.runner import SweepConfig, iter_jobs


def collect(n=100):
    conn = make_synthetic_connectome(150, seed=0)
    cfg = SweepConfig(rungs=("standard",), n_draws=1, n_seeds=n, base_seed=0)
    masks = {task: select_population(conn, EXPERIMENTS[task].readout_pattern) for task in cfg.experiments}
    curves = {task: {"blank": [], "stimulus": []} for task in cfg.experiments}
    curves["female_fly"].update(visual=[], arousal=[])
    for job in iter_jobs(cfg):
        task = job.experiment
        roi = masks[task]
        options = {"stimulus": {}}
        if task == "female_fly":
            options.update(visual={"mod_amp": 0.}, arousal={"drive_amp": 0.})
        for name, overrides in options.items():
            pair = run_experiment(conn, task, seed=job.seed, require_inputs=True,
                                  enforce_rush_hour=True, **overrides)
            for key, result in ((name, pair.stimulus), ("blank", pair.blank)):
                rate = result.counts[:, roi].toarray().mean(axis=1) * (1000 / result.bin_ms)
                if key == "blank" and name != "stimulus":
                    np.testing.assert_array_equal(rate, curves[task][key][-1])
                else:
                    curves[task][key].append(rate)
    means = {task: {key: np.mean(rows, axis=0).round(7).tolist() for key, rows in arms.items()}
             for task, arms in curves.items()}
    return dict(n=n, bin_ms=DEFAULT_SIM_CFG.bin_ms, onset_ms=DEFAULT_SIM_CFG.onset_ms, tasks=means)


if __name__ == "__main__":
    data = collect()
    (ROOT / "presentation/conditions.js").write_text(
        "const conditions = " + json.dumps(data, indent=2, allow_nan=False) + ";\n")
