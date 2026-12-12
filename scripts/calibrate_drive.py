"""Calibrate per-task stimulus intensity on the intact graph, one task per CPU.

The rule targets the stimulated sensory population's firing rate, never the readout,
so the chosen intensity cannot favour intact wiring over its rewired surrogates.
Pass the output JSON to run_pipeline.py or run_dissociation.py via --drive-calibration.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from connectome.data import load_binary_connectome, make_synthetic_connectome  # noqa: E402
from connectome.experiments import EXTENDED_EXPERIMENTS, calibrate_drive  # noqa: E402


def _load(data_dir, seed):
    return make_synthetic_connectome(150, seed=seed) if data_dir is None else load_binary_connectome(data_dir)


def _one(job):
    data_dir, seed, task, gains, seeds, target = job
    return calibrate_drive(_load(data_dir, seed), task, gains=gains, seeds=seeds, target_input_hz=target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--data-dir", type=Path)
    parser.add_argument("--experiments", nargs="+", default=list(EXTENDED_EXPERIMENTS))
    parser.add_argument("--gains", nargs="+", type=float, default=[1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--target-input-hz", type=float, default=40.0)
    parser.add_argument("--seed", type=int, default=0, help="Synthetic graph seed")
    parser.add_argument("--n-jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    parser.add_argument("--out", type=Path, default=Path("outputs/drive_calibration.json"))
    args = parser.parse_args()
    jobs = [(args.data_dir, args.seed, t, args.gains, args.seeds, args.target_input_hz) for t in args.experiments]
    if args.n_jobs > 1:
        with ProcessPoolExecutor(max_workers=min(args.n_jobs, len(jobs))) as pool:
            results = list(pool.map(_one, jobs))
    else:
        results = [_one(j) for j in jobs]
    payload = {"graph": "synthetic" if args.synthetic else str(args.data_dir),
               "target_input_hz": args.target_input_hz,
               "drive_amps": {r["experiment"]: r["drive_amp"] for r in results},
               "tasks": {r["experiment"]: r for r in results}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    for r in results:
        best = next(g for g in r["grid"] if g["gain"] == r["gain"])
        print(f"{r['experiment']:16s} gain={r['gain']:<4} input={best['input_rate_hz']:6.1f} Hz "
              f"readout={best['readout_delta_hz']:7.3f} Hz reached={r['reached']}")
    print(args.out)


if __name__ == "__main__":
    main()
