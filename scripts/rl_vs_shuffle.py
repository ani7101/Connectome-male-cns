"""Random < native < RL: the RL-tuned brain scored against a main-experiment wiring run's shuffled graphs.

Three conditions, one measurement: the same simulator, calibrated drive, readouts and stimulus-minus-blank
readout rate (Delta-rate) as the main experiment.

  random   the shuffled wirings of a main-experiment wiring run (`scripts/run_pipeline.py`; Besag-Clifford
           hub draws per rung). Their looming / vinegar / female responses are read from that run's
           trials.csv and never re-simulated.
  native   the untuned MaleCNS graph
  RL       the native graph with the gains of a saved RL model (`scripts/rl_base_weights.py`)

RL is never trained on a shuffled graph.

Subcommands:
  evaluate  native + RL models on the runner's native seeds (`_derive_seed(run seed, "standard", 0, task,
            "intact", i)`, i = 0..n-1; indices 0-1 are the main run's own native seeds), on every trained and
            untrained task. The activity check compares each run with native at the same task and seed.
  shuffles  rebuild draws of one rung exactly as `run_sweep` does (fingerprints checked against the main
            run's scores.csv) and simulate the untrained tasks with the main run's seed rule
  reweight  the null for RL vs native: random weight changes of the RL model's size on the native wiring
            (the analogue of random wirings for native), trained tasks, the main run's seed rule
  compare   random vs native: `connectome.hypothesis.test_wiring_null` (Holm over 5 rungs, invalid draws
            count as exceedances) with pi and Clopper-Pearson CIs and Glass's Delta; native vs RL: paired
            sign-flip tests on the shared seeds (Holm over the three tasks and E); RL's rank among the shuffles
            and among the random weight changes; the ordering verdict; the efficiency scale

Metrics per graph: the trained-task responses (Hz); H1 = mean of looming and vinegar (the main experiment's
score); task performance P = mean over the three trained tasks of the RL reward's band credit, with bands
anchored on native (looming and vinegar 1-1.5x native, female 3-10 Hz). P is what RL optimizes. Efficiency
E = mean over the three tasks of the share of the target reached, 2**(credit - 1): 100% inside the band,
(x + 0.5 Hz) / (low edge + 0.5 Hz) below it, (high edge + 0.5 Hz) / (x + 0.5 Hz) above it, floor 6.25%.
"""

import argparse
import json
import logging
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rl_base_weights as rb  # noqa: E402  (also puts src/ on the path)
from connectome.hypothesis import RUNGS, holm_adjust, test_wiring_null  # noqa: E402
from connectome.runner import _derive_seed  # noqa: E402
from connectome.wiring import rewire, wiring_fingerprint  # noqa: E402

logger = logging.getLogger("rl_vs_shuffle")
SWAP_RUNGS = tuple(r for r in RUNGS if r not in ("rung1_full_shuffle", "rung2_sign_shuffle"))
TRAINED = ("looming_threat", "vinegar", "female_fly")
H1_TASKS = ("looming_threat", "vinegar")
UNTRAINED = ("lc4_escape", "backward_walk", "co2_avoidance", "courtship_song")
METRICS = ("H1", "P", "E", *TRAINED)
FAMILY = ("looming_threat", "vinegar", "female_fly", "E")  # Holm family of the RL tests: the three tasks + overall
RL_FIXED_SEEDS = {*rb.VAL_SEEDS, *rb.REF_SEEDS, *rb.TEST_SEEDS, *rb.READY_SEEDS}


# ---------------------------------------------------------------- seeds and draws (the runner's rules)
def trial_seed(run_seed: int, rung: str, draw_id: int, task: str, idx: int) -> int:
    """Seed of one intact trial in a main-experiment sweep (`connectome.runner.iter_jobs`)."""
    return _derive_seed(run_seed, rung, draw_id, task, "intact", idx)


def native_seeds(run_seed: int, task: str, n: int) -> list[int]:
    seeds = [trial_seed(run_seed, "standard", 0, task, i) for i in range(n)]
    if clash := RL_FIXED_SEEDS.intersection(seeds):
        raise ValueError(f"native seeds overlap the RL validation/test seeds: {sorted(clash)}")
    return seeds


def draw_plan(run_seed: int, rung: str, n_draws: int) -> tuple[int, list[int]]:
    """Hub seed and draw seeds of one rung, as `run_sweep` derives them for a run of n_draws per rung."""
    rng = np.random.default_rng(_derive_seed(run_seed, rung, 0, "__draws__", "__intact__", 0))
    hub_seed = int(rng.integers(0, 2**31 - 1))
    return hub_seed, [int(s) for s in rng.integers(0, 2**31 - 1, size=n_draws)]


# ---------------------------------------------------------------- the main run's tables (read-only)
def read_main_run(run_dir: Path) -> dict:
    """Seed, radius, per-draw validity and fingerprints, and per-draw trained-task responses."""
    report = json.loads((run_dir / "report.json").read_text())
    scores = pd.read_csv(run_dir / "scores.csv")
    trials = pd.read_csv(run_dir / "trials.csv", usecols=["draw_id", "experiment", "lesion", "rung", "seed",
                                                         "seed_idx", "roi", "delta_rates_hz"])
    own = trials[(trials.lesion == "intact") & (trials.experiment == trials.roi) & trials.experiment.isin(TRAINED)]
    tasks = own.groupby(["rung", "draw_id", "experiment"]).delta_rates_hz.mean().unstack("experiment")
    seeds = own[["rung", "draw_id", "experiment", "seed_idx", "seed"]].drop_duplicates()
    return {"seed": int(report["seed"]), "radius": report.get("radius"), "n_seeds": int(report.get("n_seeds", 2)),
            "h1_tasks": tuple(report.get("h1_tasks", H1_TASKS)), "scores": scores, "tasks": tasks, "seeds": seeds,
            "report": report}


# ---------------------------------------------------------------- simulation workers
_HUB: dict = {}


def _rates(job):
    """One stimulus/blank pair on the graph named by key (built by `rl_base_weights._job`)."""
    key, spec, task, seed = job
    out = rb._job((key, spec, task, seed, 1.0))
    return key, task, seed, out[4], out[6], out[8], out[9]


def _shuffle_draw(job):
    """Rebuild one draw from the rung's hub, check its fingerprint, and run its trials."""
    rung, draw_id, draw_seed, radius, expected, trials = job
    draw = rewire(_HUB[rung], rung, seed=draw_seed, radius=radius)
    fp = wiring_fingerprint(draw)
    if expected and fp != expected:
        return rung, draw_id, fp, None
    key = f"{rung}/{draw_id}"
    rb._W.update(key=key, graph=draw, blanks={})
    return rung, draw_id, fp, [(task, idx, *_rates((key, None, task, seed))[3:]) for task, idx, seed in trials]


def _pool(args, n_tasks: int):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    if args.n_jobs <= 1 or n_tasks <= 1:
        return None
    ctx = mp.get_context("fork")  # workers inherit the hub built in the parent
    return ProcessPoolExecutor(min(args.n_jobs, n_tasks), mp_context=ctx, initializer=rb._init,
                               initargs=(args.src, args.min_block_edges, rb.LIM))


def _map(pool, fn, jobs, chunk=1):
    return pool.map(fn, jobs, chunksize=chunk) if pool else map(fn, jobs)


def evaluate(args, main: dict) -> dict:
    """Native and every model on the native seeds, all trained and untrained tasks."""
    rb._init(args.src, args.min_block_edges, rb.LIM)
    regions = np.asarray(rb._W["conn"].regions)
    tasks = [*TRAINED, *UNTRAINED]
    seeds = {t: native_seeds(main["seed"], t, args.n_seeds) for t in tasks}
    models = [("native", None)] + [(rb.read_model(p)[0]["name"], str(p)) for p in args.models]
    if len({name for name, _ in models}) != len(models):
        raise ValueError("model names must be unique")
    pool = _pool(args, len(models) * args.n_seeds * len(tasks))
    rows, native_rates = [], {}
    try:
        for name, spec in models:  # native first: every other run is checked against it
            jobs = [(name, spec, t, seeds[t][i]) for i in range(args.n_seeds) for t in tasks]
            for key, task, seed, own, n_out, stim, blank in _map(pool, _rates, jobs, chunk=len(tasks)):
                if key == "native":
                    native_rates[(task, seed)] = (stim, blank)
                ok, why = rb.activity_check(stim, blank, *native_rates[(task, seed)], regions)
                rows.append(dict(model=key, task=task, seed_idx=seeds[task].index(seed), seed=seed, delta_hz=own,
                                 n_readout=n_out, passed=ok, reason=why))
            logger.info("evaluate %s: %d runs", name, len(jobs))
    finally:
        if pool:
            pool.shutdown()
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out_dir / "graphs.csv", index=False)
    info = [{"name": name, "path": spec, "sha256": rb._sha256(spec) if spec else None,
             **({k: rb.read_model(spec)[0].get(k) for k in ("deviation", "selection", "format_version")} if spec else {})}
            for name, spec in models]
    (args.out_dir / "models.json").write_text(json.dumps(info, indent=2, default=float) + "\n")
    return {"models": [m["name"] for m in info], "n_seeds": args.n_seeds,
            "passed": int(frame.passed.sum()), "runs": len(frame)}


def shuffles(args, main: dict) -> dict:
    """Rebuild draws [lo, hi) of one rung and run the untrained tasks on the main run's seed rule."""
    rung, (lo, hi) = args.rung, args.draws
    if rung not in SWAP_RUNGS:
        raise ValueError(f"{rung} is not a swap rung; rungs 1-2 have no valid draws in the main run")
    scores = main["scores"][main["scores"].rung == rung].set_index("draw_id")
    radius = float(args.radius if args.radius is not None else main["radius"])
    hub_seed, draw_seeds = draw_plan(main["seed"], rung, len(scores))
    rb._init(args.src, args.min_block_edges, rb.LIM)
    regions = np.asarray(rb._W["conn"].regions)
    n_seeds = args.n_seeds or main["n_seeds"]
    nseeds = {t: native_seeds(main["seed"], t, n_seeds) for t in UNTRAINED}
    t0 = time.time()
    _HUB[rung] = rewire(rb._W["conn"], rung, seed=hub_seed, radius=radius)
    logger.info("hub %s rebuilt in %.0f s (fp %s)", rung, time.time() - t0, wiring_fingerprint(_HUB[rung])[:12])
    jobs = [(rung, d, draw_seeds[d], radius, str(scores.loc[d, "wiring"]),
             [(t, i, trial_seed(main["seed"], rung, d, t, i)) for t in UNTRAINED for i in range(n_seeds)])
            for d in range(lo, min(hi, len(scores)))]
    pool = _pool(args, len(jobs))  # forked after the hub exists, so workers inherit it
    rows, native = [], {}
    try:
        for _, task, seed, _, _, stim, blank in _map(pool, _rates, [("native", None, t, s) for t in UNTRAINED
                                                                     for s in nseeds[t]]):
            native[(task, nseeds[task].index(seed))] = (stim, blank)
        for done, (rung_, d, fp, runs) in enumerate(_map(pool, _shuffle_draw, jobs), 1):
            if runs is None:
                raise RuntimeError(f"{rung_} draw {d}: fingerprint {fp[:12]} differs from the main run's")
            for task, idx, own, n_out, stim, blank in runs:
                ok, why = rb.activity_check(stim, blank, *native[(task, idx)], regions)
                rows.append(dict(rung=rung_, draw_id=d, task=task, seed_idx=idx,
                                 seed=trial_seed(main["seed"], rung_, d, task, idx), delta_hz=own, n_readout=n_out,
                                 passed=ok, reason=why, wiring=fp, run_valid=bool(scores.loc[d, "valid"])))
            logger.info("%s draw %d done (%d/%d)", rung_, d, done, len(jobs))
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    pd.DataFrame(rows).to_csv(args.out_dir / f"shuffles_{rung}.csv", index=False)
    return {"rung": rung, "draws": [lo, min(hi, len(scores))], "hub_seed": hub_seed, "radius": radius,
            "runs": len(rows), "fingerprints_checked": len(jobs)}


def reweight(args, main: dict) -> dict:
    """Null for RL vs native: random weight changes of the RL model's size, on the trained tasks.

    The main experiment ranks native among random *wirings*; this ranks the RL model among random *weightings*
    of the native wiring, each a random direction with the same synapse-weighted mean |log2 gain|
    (`rl_base_weights.random_control`). Each draw runs the main run's seed rule ("random_weights" as its rung).
    """
    rb._init(args.src, args.min_block_edges, rb.LIM)
    blocks, regions = rb._W["blocks"], np.asarray(rb._W["conn"].regions)
    name = rb.read_model(args.models[0])[0]["name"]
    dev = rb.deviation(blocks, rb.model_theta(args.models[0], blocks))
    rng = np.random.default_rng(_derive_seed(main["seed"], "random_weights", 0, name, "__theta__", 0))
    thetas = [rb.random_control(blocks, dev, rng) for _ in range(args.n_draws)]
    n_seeds = args.n_seeds or main["n_seeds"]
    nseeds = {t: native_seeds(main["seed"], t, n_seeds) for t in TRAINED}
    pool = _pool(args, args.n_draws)
    rows, native = [], {}
    try:
        for _, task, seed, _, _, stim, blank in _map(pool, _rates, [("native", None, t, s) for t in TRAINED
                                                                     for s in nseeds[t]]):
            native[(task, nseeds[task].index(seed))] = (stim, blank)
        jobs = [(f"random_weights/{d}", thetas[d], t, trial_seed(main["seed"], "random_weights", d, t, i))
                for d in range(args.n_draws) for t in TRAINED for i in range(n_seeds)]
        for key, task, seed, own, n_out, stim, blank in _map(pool, _rates, jobs, chunk=len(TRAINED) * n_seeds):
            d = int(key.split("/")[1])
            idx = next(i for i in range(n_seeds) if trial_seed(main["seed"], "random_weights", d, task, i) == seed)
            ok, why = rb.activity_check(stim, blank, *native[(task, idx)], regions)
            rows.append(dict(draw_id=d, task=task, seed_idx=idx, seed=seed, delta_hz=own, n_readout=n_out, passed=ok,
                             reason=why, deviation=rb.deviation(blocks, thetas[d])))
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    pd.DataFrame(rows).to_csv(args.out_dir / f"reweight_{name}.csv", index=False)
    return {"model": name, "deviation": dev, "draws": args.n_draws, "runs": len(rows),
            "passed": int(sum(r["passed"] for r in rows))}


# ---------------------------------------------------------------- statistics
def clopper_pearson(k: int, n: int, level: float = .95) -> tuple[float, float]:
    a = (1 - level) / 2
    lo = stats.beta.ppf(a, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def anchors_from(native: pd.DataFrame) -> dict:
    """Band anchors: native's mean response per trained task over all its seeds."""
    return {t: float(native[native.task == t].delta_hz.mean()) for t in TRAINED}


def add_metrics(hz: pd.DataFrame, anchors: dict, rw: rb.Reward) -> pd.DataFrame:
    """H1 and task performance P from per-task responses (one row per graph or per seed)."""
    out = hz.copy()
    out["H1"] = hz[list(H1_TASKS)].mean(axis=1)
    cred = {t: hz[t].map(lambda x, t=t: rb.credit(x, *rb.band_for(t, anchors[t], rw), rw)) for t in TRAINED}
    for t in TRAINED:
        out[f"credit_{t}"] = cred[t]
        # efficiency: share of the target reached, 2**(credit - 1) = (x + eps) / (lo + eps) below the band and
        # (hi + eps) / (x + eps) above it (overshoot counts as a miss); 100% in band, floor 2**-max_miss
        out[f"eff_{t}"] = 2.0 ** (cred[t] - 1.0)
    out["P"] = pd.concat(cred, axis=1).mean(axis=1)
    out["E"] = out[[f"eff_{t}" for t in TRAINED]].mean(axis=1)
    return out


def sign_flip(d, two_sided: bool = False, flips: int = 10_000, seed: int = 0) -> float:
    """Paired sign-flip p for mean(d) > 0 (or != 0): exact up to 16 pairs, else random flips."""
    d = np.asarray(d, dtype=np.float64)
    n, obs = len(d), float(d.mean())
    if n <= 16:
        signs = 1 - 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
        null = signs @ d / n
        hit = np.abs(null) >= abs(obs) - 1e-12 if two_sided else null >= obs - 1e-12
        return float(hit.mean())
    null = np.random.default_rng(seed).choice([-1.0, 1.0], size=(flips, n)) @ d / n
    hit = np.abs(null) >= abs(obs) - 1e-12 if two_sided else null >= obs - 1e-12
    return float((1 + hit.sum()) / (flips + 1))


def boot_ci(x, fn=np.mean, reps: int = 4000, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    idx = np.random.default_rng(seed).integers(0, len(x), size=(reps, len(x)))
    vals = np.array([fn(x[i]) for i in idx])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def glass(native: float, null) -> tuple[float, float, float]:
    null = np.asarray(null, dtype=np.float64)
    if len(null) < 3 or null.std(ddof=1) == 0:
        return np.nan, np.nan, np.nan
    est = (native - null.mean()) / null.std(ddof=1)
    lo, hi = boot_ci(null, fn=lambda v: (native - v.mean()) / max(v.std(ddof=1), 1e-12), reps=2000)
    return float(est), float(min(lo, hi)), float(max(lo, hi))


def rank_rows(label: str, value: float, shuffled: pd.DataFrame, metric: str, smoke: bool) -> list[dict]:
    """Main-experiment rank test of one value against every rung (Holm over the five rungs)."""
    scores = {r: shuffled.loc[shuffled.rung == r, metric].to_numpy(np.float64) for r in RUNGS}
    flags = {r: shuffled.loc[shuffled.rung == r, "valid"].to_numpy(bool) for r in RUNGS}
    res = test_wiring_null(float(value), scores, flags, smoke=smoke)
    rows = []
    for r in RUNGS:
        k, n = res[r]["exceedances"] + res[r]["failed"], res[r]["n"]
        lo, hi = clopper_pearson(k, n)
        g = glass(value, scores[r][flags[r]])
        rows.append(dict(graph=label, metric=metric, rung=r, value=float(value), n=n, failed=res[r]["failed"],
                         exceedances=res[r]["exceedances"], pi=k / n, pi_lo=lo, pi_hi=hi, p=res[r]["p"],
                         p_holm=res[r]["p_holm"], reject=res[r]["reject"], null_mean=res[r]["null_mean"],
                         glass=g[0], glass_lo=g[1], glass_hi=g[2]))
    return rows


def compare(args, main: dict) -> dict:
    graphs = pd.read_csv(args.out_dir / "graphs.csv")
    rw = rb.Reward()
    native = graphs[graphs.model == "native"]
    anchors = anchors_from(native)
    if not graphs.passed.all():
        logger.warning("%d native/RL runs fail the activity check", int((~graphs.passed).sum()))

    # per-seed and two-seed (main-run style) metrics for native and every model
    per_seed = graphs[graphs.task.isin(TRAINED)].pivot_table(index=["model", "seed_idx"], columns="task",
                                                             values="delta_hz").reset_index()
    per_seed = add_metrics(per_seed, anchors, rw)
    two = add_metrics(per_seed[per_seed.seed_idx < main["n_seeds"]].groupby("model")[list(TRAINED)].mean(), anchors, rw)
    full = add_metrics(per_seed.groupby("model")[list(TRAINED)].mean(), anchors, rw)

    # reproduction checks: the seed rule gives every recorded trial seed, and native on the main run's own
    # seeds gives the main run's native responses
    s = main["seeds"]
    derived = [trial_seed(main["seed"], r, d, t, i) for r, d, t, i in zip(s.rung, s.draw_id, s.experiment, s.seed_idx)]
    if (np.asarray(derived) != s.seed.to_numpy()).any():
        raise RuntimeError("the runner's seed rule does not give the main run's recorded seeds")
    run_native = main["tasks"].loc[("standard", 0)]
    repro = {t: float(two.loc["native", t] - run_native[t]) for t in TRAINED}
    if max(abs(v) for v in repro.values()) > 1e-3:
        raise RuntimeError(f"native does not reproduce the main run on its seeds: {repro}")

    # random: every draw of the main run, trained tasks from trials.csv, validity from scores.csv
    sc = main["scores"].set_index(["rung", "draw_id"])
    shuffled = main["tasks"].drop(index="standard", level="rung")
    shuffled = add_metrics(shuffled, anchors, rw).join(sc["valid"]).reset_index()
    h1_run = sc.loc[shuffled.set_index(["rung", "draw_id"]).index, "score"].to_numpy()
    if main["h1_tasks"] == H1_TASKS and not np.allclose(shuffled.H1.to_numpy(), h1_run, atol=1e-9):
        raise RuntimeError("per-draw H1 does not equal the main run's scores.csv")
    smoke = bool((shuffled.groupby("rung").size() < 99).any())

    models = [m for m in full.index if m != "native"]
    primary = args.primary or (models[0] if models else None)
    rows_rn, rows_rl, rows_nr = [], [], []
    for m in METRICS:
        rows_rn += rank_rows("native", two.loc["native", m], shuffled, m, smoke)
        for name in models:
            rows_rl += rank_rows(name, two.loc[name, m], shuffled, m, smoke)
            nat = per_seed[per_seed.model == "native"].set_index("seed_idx")[m]
            mod = per_seed[per_seed.model == name].set_index("seed_idx")[m].reindex(nat.index)
            d = (mod - nat).to_numpy()
            lo, hi = boot_ci(d)
            sd = float(nat.std(ddof=1))
            rows_nr.append(dict(model=name, metric=m, native=float(nat.mean()), rl=float(mod.mean()), diff=float(d.mean()),
                                diff_lo=lo, diff_hi=hi, p=sign_flip(d), n_seeds=len(d), sided="greater",
                                seeds_rl_above=float((d > 0).mean()),
                                glass=float(d.mean() / sd) if sd > 0 else np.nan,
                                dz=float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else np.nan))
    rn, rl, nr = pd.DataFrame(rows_rn), pd.DataFrame(rows_rl), pd.DataFrame(rows_nr)
    nr["p_holm"] = np.nan
    for name in models:  # Holm over the three tasks and overall efficiency, per model
        sel = (nr.model == name) & nr.metric.isin(FAMILY)
        nr.loc[sel, "p_holm"] = nr.loc[sel, "metric"].map(holm_adjust(dict(zip(nr.loc[sel, "metric"], nr.loc[sel, "p"]))))

    # RL among random weight changes of its own size (the analogue of native among random wirings)
    weights, rw_rows = None, []
    path = args.out_dir / f"reweight_{primary}.csv"
    if primary and path.exists():
        w = pd.read_csv(path)
        hz = w.pivot_table(index="draw_id", columns="task", values="delta_hz")[list(TRAINED)]
        weights = add_metrics(hz, anchors, rw).join(w.groupby("draw_id").passed.all().rename("valid"))
        valid = weights.valid.to_numpy(bool)
        for m in METRICS:
            x, value = weights[m].to_numpy(np.float64), float(two.loc[primary, m])
            above = int((x[valid] >= value).sum())
            k, n = above + int((~valid).sum()), len(x)
            lo, hi = clopper_pearson(k, n)
            g = glass(value, x[valid])
            rw_rows.append(dict(model=primary, metric=m, value=value, n=n, failed=int((~valid).sum()), exceedances=above,
                                pi=k / n, pi_lo=lo, pi_hi=hi, p=(1 + k) / (n + 1), null_mean=float(x[valid].mean()),
                                null_median=float(np.median(x[valid])), glass=g[0], glass_lo=g[1], glass_hi=g[2]))
    rwt = pd.DataFrame(rw_rows)
    if len(rwt):
        sel = rwt.metric.isin(FAMILY)
        rwt["p_holm"] = rwt.metric.map(holm_adjust(dict(zip(rwt.loc[sel, "metric"], rwt.loc[sel, "p"]))))
        rwt["reject"] = np.where(sel, rwt.p_holm <= .05, None)
    scale = efficiency_scale(shuffled, per_seed, ["native", *models], weights, anchors, rw)

    # untrained tasks: departures from native in either direction (a shuffle can respond far more than native)
    keep_lo, keep_hi = rw.keep_band
    un_rows = []

    def away(ratio):  # |log2 response ratio|, with ratios at or below 1/64 counted as 1/64
        return np.abs(np.log2(np.maximum(np.asarray(ratio, dtype=np.float64), 1 / 64)))

    nat_un = graphs[(graphs.model == "native") & graphs.task.isin(UNTRAINED)]
    for task in UNTRAINED:
        nat = nat_un[nat_un.task == task].set_index("seed_idx").delta_hz
        base = float(nat.mean())
        for name in models:
            mod = graphs[(graphs.model == name) & (graphs.task == task)].set_index("seed_idx").delta_hz.reindex(nat.index)
            ratio_lo, ratio_hi = boot_ci(np.c_[mod.to_numpy(), nat.to_numpy()],
                                         fn=lambda v: v[:, 0].mean() / v[:, 1].mean() if v[:, 1].mean() else np.nan)
            ratio = float(mod.mean() / base) if base else np.nan
            un_rows.append(dict(condition="RL", graph=name, rung="", task=task, n=len(mod), mean_hz=float(mod.mean()),
                                native_hz=base, retention=ratio, lo=ratio_lo, hi=ratio_hi,
                                interval="bootstrap 95% CI over seeds", in_keep_band=bool(keep_lo <= ratio <= keep_hi),
                                share_in_keep_band=np.nan, log2_away=float(away(ratio)),
                                p=sign_flip((mod - nat).to_numpy(), two_sided=True),
                                invalid=int((~graphs[(graphs.model == name) & (graphs.task == task)].passed).sum())))
    for path in sorted(args.out_dir.glob("shuffles_*.csv")):
        sh = pd.read_csv(path)
        for (rung, task), g in sh.groupby(["rung", "task"]):
            per_draw = g.groupby("draw_id").agg(hz=("delta_hz", "mean"), ok=("passed", "all"))
            base = float(nat_un[nat_un.task == task].delta_hz.mean())
            ret = per_draw.hz[per_draw.ok] / base if base else per_draw.hz[per_draw.ok] * np.nan
            lo, hi = (np.percentile(ret, [2.5, 97.5]) if len(ret) else (np.nan, np.nan))
            un_rows.append(dict(condition="random", graph="shuffles", rung=rung, task=task, n=len(per_draw),
                                mean_hz=float(per_draw.hz[per_draw.ok].mean()), native_hz=base,
                                retention=float(ret.median()), lo=float(lo), hi=float(hi),
                                interval="median, 2.5-97.5% of draws", in_keep_band=np.nan,
                                share_in_keep_band=float(((ret >= keep_lo) & (ret <= keep_hi)).mean()),
                                log2_away=float(np.median(away(ret))), p=np.nan, invalid=int((~per_draw.ok).sum())))
    un = pd.DataFrame(un_rows)

    # ordering verdict per metric and swap rung, for the primary model
    orders = []
    for m in METRICS:
        for r in SWAP_RUNGS:
            a = rn[(rn.metric == m) & (rn.rung == r)].iloc[0]
            b = nr[(nr.model == primary) & (nr.metric == m)].iloc[0] if primary else None
            c = rl[(rl.graph == primary) & (rl.metric == m) & (rl.rung == r)].iloc[0] if primary else None
            lt1 = bool(a.reject) if a.reject is not None else bool(a.p_holm <= .05)
            lt2 = bool(b is not None and b.p <= .05 and b.diff_lo > 0)
            verdict = ("random < native < RL" if lt1 and lt2 else
                       "random < native, RL not above native" if lt1 else
                       "native < RL, native not above random" if lt2 else "neither step holds")
            orders.append(dict(metric=m, rung=r, native=a.value, random_mean=a.null_mean, pi_native=a.pi,
                               p_holm_native=a.p_holm, rl=c.value if c is not None else np.nan,
                               pi_rl=c.pi if c is not None else np.nan, rl_minus_native=b["diff"] if b is not None else np.nan,
                               p_rl=b.p if b is not None else np.nan, random_lt_native=lt1, native_lt_rl=lt2,
                               verdict=verdict))
    order = pd.DataFrame(orders)

    keep = ["rung", "draw_id", "valid", *METRICS]
    shuffled[keep].to_csv(args.out_dir / "shuffle_values.csv.gz", index=False)
    per_seed.to_csv(args.out_dir / "per_seed.csv", index=False)
    for frame, name in ((rn, "random_vs_native"), (rl, "rl_among_random"), (nr, "native_vs_rl"),
                        (un, "untrained"), (order, "ordering"), (rwt, "rl_vs_random_weights"),
                        (scale, "efficiency_scale")):
        frame.to_csv(args.out_dir / f"{name}.csv", index=False)
    if weights is not None:
        weights.reset_index().to_csv(args.out_dir / "random_weight_values.csv", index=False)
    return {"primary": primary, "anchors_hz": anchors, "native_reproduces_main_run": repro,
            "graph_values_two_seeds": two[list(METRICS)].to_dict("index"),
            "graph_values_all_seeds": full[list(METRICS)].to_dict("index"),
            "draws_per_rung": shuffled.groupby("rung").size().to_dict(), "smoke": smoke,
            "ordering": order.to_dict("records"), "rl_vs_random_weights": rwt.to_dict("records")}


EFF_COLS = (*((f"eff_{t}", t) for t in TRAINED), ("E", "overall"))


def efficiency_scale(shuffled, per_seed, graphs, weights, anchors, rw, reps: int = 2000) -> pd.DataFrame:
    """Share of the target reached per task and overall, for every rung, native, each RL model and random weights.

    Shuffles and random weights: median and 25-75% of draws (each draw = its 2-seed mean, as in the main run);
    rungs with no valid draw score 0 (the activity check fails, as the main experiment counts them).
    Native and RL: efficiency of the all-seed mean response, with a bootstrap 95% CI over seeds.
    """
    rows = []

    def spread(condition, frame, n_all):
        for col, task in EFF_COLS:
            v = frame[col].to_numpy(np.float64)
            if len(v):
                q25, q50, q75 = np.percentile(v, [25, 50, 75])
                rows.append(dict(condition=condition, task=task, center=q50, lo=q25, hi=q75, mean=float(v.mean()),
                                 interval="median, 25-75% of draws", n=n_all, invalid_share=1 - len(v) / n_all))
            else:
                rows.append(dict(condition=condition, task=task, center=0.0, lo=0.0, hi=0.0, mean=0.0,
                                 interval="every draw fails the activity check", n=n_all, invalid_share=1.0))

    for r in RUNGS:
        g = shuffled[shuffled.rung == r]
        spread(r, g[g.valid], len(g))
    rng = np.random.default_rng(0)
    for name in graphs:
        s = per_seed[per_seed.model == name].set_index("seed_idx")[list(TRAINED)].to_numpy(np.float64)
        est = add_metrics(pd.DataFrame([s.mean(axis=0)], columns=list(TRAINED)), anchors, rw).iloc[0]
        boot = add_metrics(pd.DataFrame(s[rng.integers(0, len(s), (reps, len(s)))].mean(axis=1), columns=list(TRAINED)),
                           anchors, rw)
        for col, task in EFF_COLS:
            lo, hi = np.percentile(boot[col], [2.5, 97.5])
            rows.append(dict(condition=name, task=task, center=float(est[col]), lo=float(lo), hi=float(hi),
                             mean=float(est[col]), interval="all-seed mean, bootstrap 95% CI", n=len(s), invalid_share=0.0))
    if weights is not None:
        spread("random_weights", weights[weights.valid], len(weights))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["evaluate", "shuffles", "reweight", "compare"])
    p.add_argument("--main-run", type=Path, required=True, help="a main-experiment wiring output folder")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--drive-calibration", type=Path)
    p.add_argument("--duration-ms", type=float, help="shorter trials for smoke runs")
    p.add_argument("--min-block-edges", type=int)
    p.add_argument("--models", nargs="+", type=Path, default=[], help="evaluate: RL model files; reweight: the RL model")
    p.add_argument("--n-draws", type=int, default=199, help="reweight: random weight changes")
    p.add_argument("--n-seeds", type=int, help="evaluate: native seeds (default 32); shuffles: per draw (default: main run)")
    p.add_argument("--rung", choices=SWAP_RUNGS)
    p.add_argument("--draws", type=int, nargs=2, default=[0, 100], metavar=("LO", "HI"))
    p.add_argument("--radius", type=float, help="rung 5 radius (default: the main run's)")
    p.add_argument("--primary", help="compare: the model the ordering verdict uses (default: the first)")
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/rl_vs_shuffle"))
    args = p.parse_args()
    if args.command != "compare" and not (args.synthetic or args.data_dir):
        p.error(f"{args.command} needs --synthetic or --data-dir")
    if args.command == "shuffles" and not args.rung:
        p.error("shuffles needs --rung")
    if args.command == "reweight" and len(args.models) != 1:
        p.error("reweight needs one --models file")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    rb._quiet()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.min_block_edges = args.min_block_edges or (5 if args.synthetic else 20)
    args.src = {"synthetic": args.synthetic, "data_dir": str(args.data_dir) if args.data_dir else None,
                "calibration": str(args.drive_calibration) if args.drive_calibration else None,
                "duration_ms": args.duration_ms}
    if args.command == "evaluate" and args.n_seeds is None:
        args.n_seeds = 32
    t0 = time.time()
    main_run = read_main_run(args.main_run)
    result = {"evaluate": evaluate, "shuffles": shuffles, "reweight": reweight, "compare": compare}[args.command](args, main_run)
    name = f"{args.command}_{args.rung}" if args.command == "shuffles" else args.command
    report = {"command": args.command, "main_run": {"seed": main_run["seed"], "radius": main_run["radius"],
                                                    "n_seeds": main_run["n_seeds"], "h1_tasks": main_run["h1_tasks"]},
              "source": args.src, "elapsed_min": (time.time() - t0) / 60, **result}
    (args.out_dir / f"{name}_report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    logger.info("%s done in %.1f min -> %s", args.command, report["elapsed_min"], args.out_dir)


if __name__ == "__main__":
    main()
