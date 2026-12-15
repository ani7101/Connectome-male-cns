"""Run intact CPU sweeps and the two Layer 5 comparisons. See docs/hypotheses.md."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from connectome.aggregate import integrate_readouts, variation_across_experiments
from connectome.appendix import compare_sim_vs_real, kc_response_scores, load_empirical_kc
from connectome.data import load_binary_connectome, make_synthetic_connectome, select_population
from connectome.experiments import (CORE_EXPERIMENTS, DEFAULT_SIM_CFG, EXPERIMENTS, apply_drive_calibration,
                                    register_experiment, run_experiment)
from connectome.hypothesis import RUNGS, holm_adjust, known_null_calibration, test_sim_vs_real_null, test_wiring_null
from connectome.results import summarize_results, wiring_scores
from connectome.runner import SweepConfig, run_sweep
from connectome.sim import RhythmDrive
from connectome.spectral import activation_spectrum, spectral_radii


_TRIAL = {}


def _init_trials(conn, kc, cfg, spec):
    _TRIAL.update(conn=conn, kc=kc, cfg=cfg)
    if EXPERIMENTS.get(spec.name) != spec:  # Spawned workers need the calibrated spec too.
        register_experiment(spec)


def _kc_trace(trial_seed):
    conn, kc, cfg = _TRIAL["conn"], _TRIAL["kc"], _TRIAL["cfg"]
    pair = run_experiment(conn, "vinegar", seed=int(trial_seed), sim_cfg=cfg,
                          require_inputs=True, enforce_rush_hour=True)
    return (pair.stimulus.counts[:, kc].toarray() * (1000 / cfg.bin_ms)).mean(axis=1)


def appendix(conn, path, seed, n_jobs=1):
    """Generate independent five-trial averages with a full second of baseline."""
    kc = select_population(conn, r"^KCg(?:-|$)")
    if not kc.any():
        raise ValueError("Missing gamma KC population")
    recorded = load_empirical_kc(path)
    cfg = replace(DEFAULT_SIM_CFG, onset_ms=1000., duration_ms=2000.)
    rng = np.random.default_rng([seed, 510])
    trial_seeds = rng.choice(2**31, size=60, replace=False).tolist()
    init = (conn, kc, cfg, EXPERIMENTS["vinegar"])
    if n_jobs > 1:  # The 60 trials are independent; order of results is preserved by map.
        with ProcessPoolExecutor(min(n_jobs, 60), initializer=_init_trials, initargs=init) as pool:
            traces = list(pool.map(_kc_trace, trial_seeds))
    else:
        _init_trials(*init)
        traces = [_kc_trace(s) for s in trial_seeds]
    batches = np.asarray(traces).reshape(12, 5, -1).mean(axis=1).T
    sim, flies = kc_response_scores(batches, recorded, bin_ms=cfg.bin_ms, onset_ms=cfg.onset_ms)
    alignment = compare_sim_vs_real(batches.mean(axis=1), recorded, bin_ms=cfg.bin_ms, onset_ms=cfg.onset_ms)
    sensitivity = {}
    if len(flies) == 3:
        for i, name in enumerate(recorded.columns):
            reduced = test_sim_vs_real_null(sim, np.delete(flies, i), seed=seed)
            sensitivity[str(name)] = reduced["permutation_p"]
    return {**test_sim_vs_real_null(sim, flies, seed=seed), "source": path.name,
            "fly_ids": recorded.columns.tolist(), "omit_fly_p": sensitivity,
            "model_scores": sim.tolist(), "fly_scores": flies.tolist(),
            "shape_r": alignment["shape_r"], "time_s": alignment["time_s"].tolist(),
            "model_trace": alignment["sim_trace"].tolist(), "fly_trace": alignment["real_trace"].tolist(),
            "model_unit": alignment["sim_signal"], "fly_unit": alignment["real_signal"]}


def latent_test(conn, cfg, args, smoke):
    """NMF-reduce whole-network responses, then rank task separability of the intact graph."""
    from connectome.latent import component_profiles, fit_nmf, load_response_matrix, task_separability
    driven = np.zeros(len(conn.neuron_ids), dtype=bool)
    for name in cfg.experiments:
        for pattern in filter(None, (EXPERIMENTS[name].input_pattern, EXPERIMENTS[name].mod_pattern)):
            driven |= select_population(conn, pattern)
    data = load_response_matrix(cfg.out_dir, conn, args.group_by, exclude=driven,
                                min_region_cells=getattr(args, "guard_min_region_cells", None))
    meta, X = data["meta"], data["X"]
    nmf = fit_nmf(X[meta.valid.to_numpy()], n_components=args.nmf_components, seed=cfg.base_seed)
    Z = nmf["model"].transform(X)
    component_profiles(nmf["H"], data["features"]).to_csv(cfg.out_dir / "nmf_components.csv", index=False)
    sep = task_separability(Z, meta)
    sep.to_csv(cfg.out_dir / "latent_separability.csv")
    out = {"k": nmf["k"], "explained": nmf["explained"], "excluded_driven_cells": int(driven.sum()),
           "native": sep.loc[("standard", 0)].to_dict()}
    if not out["native"]["valid"]:
        out["wiring"] = {"withheld": "Native separability invalid"}
    elif set(RUNGS) <= set(sep.index.get_level_values("rung")):
        out["wiring"] = test_wiring_null(sep.loc[("standard", 0)].score, {r: sep.loc[r].score for r in RUNGS},
                                         {r: sep.loc[r].valid.to_numpy() for r in RUNGS}, smoke=smoke)
    return out


def analyze(conn, cfg, args, tables=None, appendix_result=None, calibration=None):
    """Intact wiring report. `tables` lets run_dissociation.py reuse its intact jobs."""
    if tables is None:
        selectors = {name: EXPERIMENTS[name].readout_pattern for name in cfg.experiments}
        tables = summarize_results(cfg.out_dir, conn, selectors,
                                   min_region_cells=getattr(args, "guard_min_region_cells", None))
    for name in ("trials", "activations"):
        tables[name].to_csv(cfg.out_dir / f"{name}.csv", index=False)
    trials = tables["trials"]
    # H1 (response gate, integration, wiring test) uses --h1-tasks; the other tasks stay descriptive.
    h1_tasks = tuple(getattr(args, "h1_tasks", None) or cfg.experiments)
    h1_cfg = replace(cfg, experiments=h1_tasks)
    native = trials[(trials.experiment == trials.roi) & (trials.rung == "standard")]
    integrated = integrate_readouts(native.loc[native.experiment.isin(h1_tasks)], h1_tasks, cfg.n_seeds,
                                    cfg.base_seed)
    means = {task: stats["mean_hz"] for task, stats in integrated["tasks"].items()}
    passed = all(value is not None and value >= 1. for value in means.values())
    descriptive = {task: float(rows.delta_rates_hz.mean())
                   for task, rows in native.loc[~native.experiment.isin(h1_tasks)].groupby("experiment")}
    calibration_seed = getattr(args, "calibration_seed", None)
    calibration_seed = cfg.base_seed if calibration_seed is None else calibration_seed
    report = {"graph": conn.meta["source"], "n_neurons": len(conn.neuron_ids), "seed": cfg.base_seed,
              "n_seeds": cfg.n_seeds, "h1_tasks": list(h1_tasks), "native_readouts_hz": means,
              "descriptive_readouts_hz": descriptive, "integration": integrated, "response_gate": passed,
              "native_guards": bool(native.valid.all()), "failed_jobs": int((~trials.valid).sum() // trials.roi.nunique()),
              "calibration_seed": calibration_seed}
    if args.native_only or not passed:
        return report
    scores = wiring_scores(trials.loc[trials.experiment.isin(h1_tasks)], h1_cfg)
    scores.to_csv(cfg.out_dir / "scores.csv")
    if calibration is None:
        calibration = known_null_calibration(seed=calibration_seed)
    smoke = cfg.n_draws < 99
    tests = test_wiring_null(scores.loc[("standard", 0), "score"], {r: scores.loc[r].score for r in RUNGS},
                             {r: scores.loc[r].valid for r in RUNGS}, smoke=smoke)
    for mode, row in tests.items():
        row["unique_wirings"] = int(scores.loc[mode].wiring.nunique())
        if not calibration[mode]["passed"] or row["unique_wirings"] < 2:
            row["reject"] = None
    report.update(wiring=tests, calibration=calibration, radius=args.radius, wiring_smoke=smoke)
    report["variance"] = {r: variation_across_experiments(df, "delta_rates_hz")
                          for r, df in trials[trials.roi == "whole_brain"].groupby("rung") if df.valid.any()}
    report["appendix"] = appendix_result or appendix(conn, args.recordings, cfg.base_seed, cfg.n_jobs)
    if not smoke and all(row["reject"] is not None for row in tests.values()):
        family = {mode: row["p"] for mode, row in tests.items()}
        report["joint_holm"] = holm_adjust({**family, "appendix": report["appendix"]["permutation_p"]})
    if args.nmf and len(cfg.experiments) > 1:
        report["latent"] = latent_test(conn, cfg, args, smoke)
    graph = spectral_radii(conn, seed=cfg.base_seed)
    activity = activation_spectrum(run_experiment(conn, "vinegar", seed=cfg.base_seed))
    report["spectra"] = {key: graph[key] for key in ("spectral_radius", "er_spectral_radius", "converged")}
    report["spectra"].update({key: activity[key] for key in ("participation_ratio", "n_above_mp")})
    if args.optimize:
        from connectome.rl import WiringOptEnv, train_efficient_wiring
        env = WiringOptEnv(conn, radius=args.radius, seed=cfg.base_seed)
        out = train_efficient_wiring(env, steps=2, pop_size=3, seed=cfg.base_seed)
        report["optimization"] = {k: v for k, v in out.items() if k not in ("connectome", "action")}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--data-dir", type=Path, help="MaleCNS binary directory")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--recordings", type=Path, default=ROOT / "data/aragon_gamma_2p.csv")
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--appendix-only", action="store_true",
                        help="Only the simulated vs recorded gamma KC comparison (60 trials over --n-jobs)")
    parser.add_argument("--optimize", action="store_true", help="Include a small exploratory ES run")
    parser.add_argument("--guard-min-region-cells", type=int,
                        help="Re-evaluate the activity guard from archived rates, skipping regions with fewer cells")
    parser.add_argument("--radius", type=float)
    parser.add_argument("--n-draws", type=int, default=4)
    parser.add_argument("--n-seeds", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-strategy", default="stride", choices=["stride", "block"],
                        help="block keeps each shard on few wiring draws (recommended on Torch)")
    parser.add_argument("--experiments", nargs="+", default=list(CORE_EXPERIMENTS))
    parser.add_argument("--drive-calibration", type=Path, help="JSON from scripts/calibrate_drive.py")
    parser.add_argument("--h1-tasks", nargs="+",
                        help="Tasks for the intact wiring test and its response gate (default: --experiments); "
                             "NMF separability keeps every experiment")
    parser.add_argument("--calibration-seed", type=int, help="Seed of the known-null calibration (default: --seed)")
    parser.add_argument("--nmf", action="store_true", help="Add the NMF latent task-separability test")
    parser.add_argument("--nmf-components", type=int)
    parser.add_argument("--group-by", default="cell_types", choices=["cell_types", "regions", "neurons"])
    parser.add_argument("--rhythm-hz", type=float, help="Add a global sinusoidal field at this frequency")
    parser.add_argument("--rhythm-amp", type=float, default=1.0)
    args = parser.parse_args()
    if args.drive_calibration:
        apply_drive_calibration(json.loads(args.drive_calibration.read_text())["drive_amps"])
    if args.synthetic and args.radius is None:
        args.radius = 80.
    if not (args.native_only or args.appendix_only) and (args.radius is None or not np.isfinite(args.radius) or args.radius < 0):
        parser.error("Specify a finite nonnegative --radius for spatial draws")
    if not (args.native_only or args.appendix_only) and not (4 <= args.n_draws <= 20 or args.n_draws >= 99):
        parser.error("Use 4–20 draws for smoke or >=99 draws for inference")
    if args.h1_tasks and not set(args.h1_tasks) <= set(args.experiments):
        parser.error(f"--h1-tasks must be a subset of --experiments {args.experiments}")
    if args.h1_tasks:
        args.h1_tasks = list(dict.fromkeys(args.h1_tasks))
    conn = make_synthetic_connectome(150, seed=args.seed) if args.synthetic else load_binary_connectome(args.data_dir)
    if args.appendix_only:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        result = appendix(conn, args.recordings, args.seed, args.n_jobs)
        path = args.out_dir / "appendix.json"
        path.write_text(json.dumps(json.loads(pd.Series(result).to_json(double_precision=15)), indent=2) + "\n")
        print("KC permutation p", result["permutation_p"], "shape r", result["shape_r"])
        print(path)
        return
    cfg = SweepConfig(rungs=("standard",) if args.native_only else ("standard", *RUNGS),
                      n_draws=1 if args.native_only else args.n_draws, n_seeds=args.n_seeds,
                      rewire_kwargs=None if args.native_only else {"radius": args.radius},
                      out_dir=args.out_dir, n_jobs=args.n_jobs, base_seed=args.seed,
                      experiments=tuple(args.experiments),
                      rhythm=RhythmDrive(args.rhythm_hz, args.rhythm_amp) if args.rhythm_hz else None)
    jobs = run_sweep(conn, cfg, args.shard_id, args.num_shards, shard_strategy=args.shard_strategy)
    print(f"Verified {len(jobs)} jobs in {args.out_dir}")
    if args.num_shards > 1:
        return
    report = analyze(conn, cfg, args)
    # Serialize undefined descriptive statistics as JSON null.
    payload = json.loads(pd.Series(report).to_json(double_precision=15))
    path = args.out_dir / "report.json"
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print("Native readouts (Hz)", report["native_readouts_hz"], "gate", report["response_gate"])
    if "wiring" in report:
        comparison = pd.DataFrame.from_dict(report["wiring"], orient="index")
        print(comparison[["native", "null_mean", "p_holm", "reject"]].fillna({"reject": "withheld"}))
        print("KC permutation p", report["appendix"]["permutation_p"])
        if "joint_holm" in report:
            print("Holm across both questions", report["joint_holm"])
    print(path)


if __name__ == "__main__":
    main()
