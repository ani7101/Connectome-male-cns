"""Lesion double dissociation, 2x2 (lesion x task) and 2x2x2 (+ original vs shuffled wiring).

Pipeline: build lesion A/B masks and matched controls on the original graph, then for every
wiring (standard plus constrained rewires) run rewire -> lesion -> paired experiment with a
common seed per (wiring, task, replicate). Deficits and the double dissociation index (DDI)
are computed on task readouts and, after NMF reduction, on whole-network latent responses.
See docs/dissociation.md.
"""

import argparse
import json
from dataclasses import replace
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from connectome.data import load_binary_connectome, make_synthetic_connectome, select_population  # noqa: E402
from connectome.dissociation import (DEFAULT_LESIONS, build_lesion_masks, dissociation_index,  # noqa: E402
                                     factorial_table, lesion_deficits, lesion_free_readouts, sign_flip_test)
from connectome.experiments import EXPERIMENTS, apply_drive_calibration  # noqa: E402
from connectome.hypothesis import RUNGS, known_null_calibration, test_wiring_null  # noqa: E402
from connectome.latent import (component_profiles, fit_nmf, latent_deficits, load_response_matrix,  # noqa: E402
                               task_separability)
from connectome.results import summarize_results, wiring_scores  # noqa: E402
from connectome.runner import SweepConfig, run_sweep  # noqa: E402
from connectome.sim import RhythmDrive  # noqa: E402


def graph_test(per_graph, column="ddi", smoke=True):
    """Rank the original graph's statistic among shuffled draws with the five-rung Holm test."""
    if not set(RUNGS) <= set(per_graph.index.get_level_values("rung")):
        return None
    native = per_graph.loc[("standard", 0)]
    if not native.valid or not np.isfinite(native[column]):
        return {"withheld": "native statistic invalid"}
    scores = {r: per_graph.loc[r][column].fillna(-np.inf).to_numpy() for r in RUNGS}
    flags = {r: (per_graph.loc[r].valid & np.isfinite(per_graph.loc[r][column])).to_numpy() for r in RUNGS}
    scores = {r: np.where(flags[r], v, 0.0) for r, v in scores.items()}
    return test_wiring_null(float(native[column]), scores, flags, smoke=smoke)


def intact_wiring_test(conn, cfg, smoke, tables=None, calibration_seed=None):
    """Original vs shuffled wiring on the registered readouts, reusing the sweep's intact jobs.

    The lesion tables score lesion-free readouts (for vinegar, MBONs without the gamma KCs).
    This test re-reads the intact archives on each task's registered readout, so readout,
    statistic and calibration guard match scripts/run_pipeline.py.
    """
    if not set(RUNGS) <= set(cfg.rungs):
        return None
    selectors = {t: EXPERIMENTS[t].readout_pattern for t in cfg.experiments}
    if tables is None:
        tables = summarize_results(cfg.out_dir, conn, selectors)
    trials = tables["trials"]
    try:
        scores = wiring_scores(trials, cfg)
    except ValueError as exc:
        return {"withheld": str(exc)}
    scores.to_csv(cfg.out_dir / "scores.csv")
    tests = test_wiring_null(scores.loc[("standard", 0), "score"], {r: scores.loc[r].score for r in RUNGS},
                             {r: scores.loc[r].valid for r in RUNGS}, smoke=smoke)
    calibration = known_null_calibration(seed=cfg.base_seed if calibration_seed is None else calibration_seed)
    for mode, row in tests.items():
        row["unique_wirings"] = int(scores.loc[mode].wiring.nunique())
        if not calibration[mode]["passed"] or row["unique_wirings"] < 2:
            row["reject"] = None
    cells = {t: int(select_population(conn, p).sum()) for t, p in selectors.items()}
    return {"tests": tests, "calibration": calibration, "smoke": smoke, "readout_cells": cells}


def wiring_report(conn, cfg, args, registered, calibration):
    """Full run_pipeline.py report (gate, integration, variance, wiring test, appendix, joint Holm,
    spectra, optional efficiency search) from this sweep's intact jobs, so no wiring sweep reruns them."""
    if not set(RUNGS) <= set(cfg.rungs):
        return None
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_pipeline import analyze, appendix
    tables = registered
    out_dir = cfg.out_dir / "wiring"
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = SimpleNamespace(native_only=False, radius=args.radius, recordings=ROOT / "data/aragon_gamma_2p.csv",
                           nmf=False, optimize=args.optimize)
    try:  # A failure here must not cost the lesion report, which is written either way.
        result = None
        if args.appendix_out:
            # The full design needs this independent comparison even when the response gate fails.
            result = appendix(conn, opts.recordings, cfg.base_seed, cfg.n_jobs)
            args.appendix_out.parent.mkdir(parents=True, exist_ok=True)
            args.appendix_out.write_text(pd.Series(result).to_json(double_precision=15, indent=2) + "\n")
        report = analyze(conn, replace(cfg, out_dir=out_dir), opts, tables=tables,
                         appendix_result=result, calibration=calibration)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}
    report["note"] = "Intact jobs of the lesion sweep; NMF separability is under nmf.separability_test."
    return report


def dissociate(deficits, args, label):
    tasks, lesions = (args.task_x, args.task_y), ("A", "B")
    ddi = dissociation_index(deficits, *tasks, *lesions)
    per_graph = ddi["per_graph"]
    native_seeds = ddi["per_seed"].query("rung == 'standard'")
    seed_test = sign_flip_test(native_seeds.ddi, seed=args.seed)
    if seed_test["n"] != args.n_seeds:
        seed_test.update(p=None, withheld="Incomplete or invalid native pairs")
    out = {
        "native": per_graph.loc[("standard", 0)].to_dict() if ("standard", 0) in per_graph.index else None,
        "native_seed_test": seed_test,
        "factorial": factorial_table(deficits, tasks, lesions + ("A_ctrl", "B_ctrl")).to_dict("records"),
        "wiring_test": graph_test(per_graph, smoke=args.n_draws < 99),
    }
    per_graph.to_csv(args.out_dir / f"ddi_{label}.csv")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--data-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/dissociation"))
    parser.add_argument("--task-x", default="vinegar", help="Reward task (lesion A target)")
    parser.add_argument("--task-y", default="looming_threat", help="Threat task (lesion B target)")
    parser.add_argument("--extra-tasks", nargs="*", default=[], help="Additional tasks for NMF separability")
    parser.add_argument("--lesion-a", default=DEFAULT_LESIONS["A"])
    parser.add_argument("--lesion-b", default=DEFAULT_LESIONS["B"])
    parser.add_argument("--lesion-mode", default="outgoing", choices=["outgoing", "incoming", "both"])
    parser.add_argument("--rungs", nargs="*", default=None, help="Default: all five rungs (needs --radius)")
    parser.add_argument("--radius", type=float)
    parser.add_argument("--n-draws", type=int, default=4)
    parser.add_argument("--n-seeds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-strategy", default="block", choices=["block", "stride"])
    parser.add_argument("--drive-calibration", type=Path, help="JSON from scripts/calibrate_drive.py")
    parser.add_argument("--nmf-components", type=int, help="Fix k; default picks k by --nmf-explained")
    parser.add_argument("--nmf-max", type=int, default=12)
    parser.add_argument("--nmf-explained", type=float, default=0.9)
    parser.add_argument("--group-by", default="cell_types", choices=["cell_types", "regions", "neurons"])
    parser.add_argument("--rhythm-hz", type=float)
    parser.add_argument("--rhythm-amp", type=float, default=1.0)
    parser.add_argument("--guard-min-region-cells", type=int,
                        help="Re-evaluate the activity guard from archived rates, skipping regions with fewer cells")
    parser.add_argument("--h1-tasks", nargs="+",
                        help="Tasks for the intact wiring test and its response gate (default: all tasks)")
    parser.add_argument("--calibration-seed", type=int,
                        help="Seed of the known-null calibration (default: --seed)")
    parser.add_argument("--appendix-out", type=Path, help="Run the recording comparison once even if the intact gate fails")
    parser.add_argument("--optimize", action="store_true",
                        help="Add run_pipeline.py's exploratory efficient-wiring search to the wiring report")
    args = parser.parse_args()

    if args.synthetic and args.radius is None:
        args.radius = 80.
    rungs = tuple(args.rungs) if args.rungs is not None else RUNGS
    if args.task_x == args.task_y:
        parser.error("DDI requires two distinct tasks")
    if args.nmf_max < 1 or (args.nmf_components is not None and args.nmf_components < 1) or not 0 < args.nmf_explained <= 1:
        parser.error("Require positive NMF ranks and 0 < --nmf-explained <= 1")
    if args.radius is not None and (not np.isfinite(args.radius) or args.radius < 0):
        parser.error("Require a finite nonnegative radius")
    if "rung5_spatial_swap" in rungs and args.radius is None:
        parser.error("rung5_spatial_swap needs --radius (or pass --rungs without it)")
    if rungs and not (4 <= args.n_draws <= 20 or args.n_draws >= 99):
        parser.error("Use 4-20 draws for smoke or >=99 draws for inference")
    if args.drive_calibration:
        apply_drive_calibration(json.loads(args.drive_calibration.read_text())["drive_amps"])
    conn = make_synthetic_connectome(150, seed=args.seed) if args.synthetic else load_binary_connectome(args.data_dir)
    tasks = tuple(dict.fromkeys((args.task_x, args.task_y, *args.extra_tasks)))
    h1_tasks = tuple(dict.fromkeys(args.h1_tasks)) if args.h1_tasks else tasks
    if not set(h1_tasks) <= set(tasks):
        parser.error(f"--h1-tasks must be a subset of the sweep tasks {list(tasks)}")
    if args.guard_min_region_cells is not None and args.guard_min_region_cells < 0:
        parser.error("--guard-min-region-cells must be nonnegative")
    min_cells = args.guard_min_region_cells
    readout_cells = np.logical_or.reduce([select_population(conn, EXPERIMENTS[t].readout_pattern) for t in tasks])
    masks, matching = build_lesion_masks(conn, {"A": args.lesion_a, "B": args.lesion_b},
                                         seed=args.seed, protect=readout_cells, return_info=True)
    # Score every condition on the same lesion-free readout, so no lesion silences its own readout.
    readouts = lesion_free_readouts(conn, {t: EXPERIMENTS[t].readout_pattern for t in tasks}, masks)
    cfg = SweepConfig(rungs=("standard", *rungs), n_draws=args.n_draws if rungs else 1, experiments=tasks,
                      lesions=("intact", *masks), lesion_masks=masks, lesion_mode=args.lesion_mode,
                      n_seeds=args.n_seeds, base_seed=args.seed, out_dir=args.out_dir, n_jobs=args.n_jobs,
                      rewire_kwargs={"radius": args.radius} if args.radius is not None else None,
                      common_lesion_seeds=True,
                      rhythm=RhythmDrive(args.rhythm_hz, args.rhythm_amp) if args.rhythm_hz else None)
    jobs = run_sweep(conn, cfg, args.shard_id, args.num_shards, shard_strategy=args.shard_strategy)
    print(f"Verified {len(jobs)} jobs in {args.out_dir}")
    if args.num_shards > 1:
        return

    # Read the population summaries once. Keep both definitions of a readout when
    # the lesion-free mask differs from the original registered population.
    aliases = {f"registered_{t}": t for t in h1_tasks} if set(RUNGS) <= set(cfg.rungs) else {}
    selectors = {alias: EXPERIMENTS[t].readout_pattern for alias, t in aliases.items()}
    tables = summarize_results(cfg.out_dir, conn, {**readouts, **selectors}, min_region_cells=min_cells)
    trials = tables["trials"]
    trials = trials.loc[~trials.roi.isin(aliases)]
    trials.to_csv(cfg.out_dir / "trials.csv", index=False)
    deficits = lesion_deficits(trials)
    deficits.to_csv(cfg.out_dir / "deficits.csv", index=False)
    registered = None
    if aliases:
        registered = {}
        for key in ("trials", "activations"):
            # Registered readouts plus whole-brain and gamma KC rows, for the H1 tasks only.
            part = tables[key].loc[~tables[key].roi.isin(tasks) & tables[key].experiment.isin(h1_tasks)
                                   & (tables[key].lesion == "intact")].copy()
            part["roi"] = part.roi.replace(aliases)
            registered[key] = part
    del tables
    h1_cfg = replace(cfg, experiments=h1_tasks)  # Analysis view only; the sweep digest is unchanged.
    intact = intact_wiring_test(conn, h1_cfg, smoke=args.n_draws < 99, tables=registered,
                                calibration_seed=args.calibration_seed)
    report = {"graph": conn.meta["source"], "n_neurons": len(conn.neuron_ids), "tasks": list(tasks),
              "control_matching": matching,
              "lesions": {k: int(v.sum()) for k, v in masks.items()}, "lesion_mode": args.lesion_mode,
              "readout_cells": {t: int(m.sum()) for t, m in readouts.items()},
              "rungs": list(cfg.rungs), "n_draws": cfg.n_draws, "n_seeds": cfg.n_seeds,
              "rhythm": None if cfg.rhythm is None else {"hz": cfg.rhythm.freq_hz, "amp": cfg.rhythm.amp},
              "drive_amps": {t: EXPERIMENTS[t].drive_amp for t in tasks},
              "readout": dissociate(deficits, args, "readout"),
              "guard_policy": {"min_region_cells": min_cells,
                               "source": "archived flags" if min_cells is None else "re-evaluated from archived rates"},
              "h1_tasks": list(h1_tasks),
              "calibration_seed": args.seed if args.calibration_seed is None else args.calibration_seed,
              "intact_wiring": intact,
              "wiring_report": wiring_report(conn, h1_cfg, args, registered, (intact or {}).get("calibration"))}
    if registered is not None and not report["wiring_report"].get("response_gate", False):
        intact = report["intact_wiring"]
        intact["withheld"] = "Intact response gate failed or unavailable; ranks are descriptive"
        for row in intact.get("tests", {}).values():
            row["reject"] = None
    report["guard_failures"] = {
        rung: {"failed": int((~g.valid).sum()), "jobs": len(g)}
        for rung, g in trials.loc[trials.roi == "whole_brain"].groupby("rung")
    }
    del registered

    driven = np.zeros(len(conn.neuron_ids), dtype=bool)
    for t in tasks:  # Driven inputs respond to the stimulus by construction; keep the latent space downstream.
        spec = EXPERIMENTS[t]
        for pattern in filter(None, (spec.input_pattern, spec.mod_pattern)):
            driven |= select_population(conn, pattern)
    data = load_response_matrix(cfg.out_dir, conn, args.group_by, exclude=driven, min_region_cells=min_cells)
    meta, X = data["meta"], data["X"]
    # Process pools have exited. Only this reducer uses the additional BLAS threads.
    with threadpool_limits(limits=min(cfg.n_jobs, 8), user_api="blas"):
        nmf = fit_nmf(X[meta.valid.to_numpy()], n_components=args.nmf_components, max_components=args.nmf_max,
                      target_explained=args.nmf_explained, seed=args.seed)
        Z = nmf["model"].transform(X)
    pd.DataFrame(Z, columns=[f"nmf{i}" for i in range(nmf["k"])]).join(meta).to_csv(cfg.out_dir / "latent.csv", index=False)
    component_profiles(nmf["H"], data["features"]).to_csv(cfg.out_dir / "nmf_components.csv", index=False)
    separability = task_separability(Z, meta) if len(tasks) > 1 else None
    report["nmf"] = {"k": nmf["k"], "excluded_driven_cells": int(driven.sum()), "explained": nmf["explained"], "curve": nmf["curve"], "group_by": args.group_by,
                     "latent": dissociate(latent_deficits(Z, meta), args, "latent"),
                     "separability_native": None if separability is None else separability.loc[("standard", 0)].to_dict(),
                     "separability_test": None if separability is None else graph_test(separability, "score",
                                                                                       smoke=args.n_draws < 99)}
    for statistic in (report["readout"]["wiring_test"], report["nmf"]["latent"]["wiring_test"],
                      report["nmf"]["separability_test"]):
        if statistic and "withheld" not in statistic:
            for mode, row in statistic.items():
                if not intact.get("calibration", {}).get(mode, {}).get("passed") or (
                        intact.get("tests", {}).get(mode, {}).get("unique_wirings", 0) < 2):
                    row["reject"] = None
    if any(info["degree_bin_mismatches"] or info["region_mismatches"] for info in matching.values()):
        for section in (report["readout"], report["nmf"]["latent"]):
            section["withheld"] = "Control strata mismatched; deficits are descriptive"
            section["native_seed_test"]["p"] = None
            for mode in RUNGS:
                if mode in (section["wiring_test"] or {}):
                    section["wiring_test"][mode]["reject"] = None
    path = cfg.out_dir / "report.json"
    path.write_text(json.dumps(json.loads(pd.Series(report).to_json(double_precision=15)), indent=2) + "\n")
    native = report["readout"]["native"] or {}
    print("Native DDI (Hz)", native.get("ddi"), "crossover", native.get("crossover"),
          "seed sign-flip p", report["readout"]["native_seed_test"]["p"])
    print("NMF k", nmf["k"], "explained", round(nmf["explained"], 3),
          "latent DDI", (report["nmf"]["latent"]["native"] or {}).get("ddi"))
    print(path)
    if (report["wiring_report"] or {}).get("error"):
        raise RuntimeError(report["wiring_report"]["error"])


if __name__ == "__main__":
    main()
