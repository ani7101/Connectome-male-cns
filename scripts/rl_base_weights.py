"""RL weight tuning on the base connectome: every synapse and sign kept, one gain per labelled block.

One generalist model (a single gain vector) is trained jointly on looming, female courtship and
vinegar, then checked on settings it never trained on:

  train       calibrated drive x U(0.8, 1.2) per iteration, fresh noise seeds       -> gradients
  validation  the same tasks at drive x0.7 and x1.3, fixed seeds                     -> picks checkpoints
  test        6 unseen registered tasks + the 3 training tasks, 8 fixed seeds         -> comparisons, once

Subcommands:
  readiness   base readout response for every task (which unseen tasks respond at all)
  train       NES on block gains; writes the top-k validation checkpoints as reusable model files
  test        compares base, saved models and a random control of matched size on the test split

Reuse a saved model in another experiment:
    sys.path.insert(0, "scripts"); from rl_base_weights import load_model
    tuned = load_model("models/rl_base/generalist_top1.json", conn)   # a Connectome, all synapses kept
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy.sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from connectome.data import load_binary_connectome, make_synthetic_connectome  # noqa: E402
from connectome.experiments import DEFAULT_SIM_CFG, EXPERIMENTS, apply_drive_calibration, run_experiment  # noqa: E402
from connectome.sim import rush_hour_check  # noqa: E402
from connectome.types import Connectome  # noqa: E402
from connectome.wiring import wiring_fingerprint  # noqa: E402

logger = logging.getLogger("rl_base")
TRAIN_TASKS = ("looming_threat", "female_fly", "vinegar")
UNSEEN_TASKS = ("lc4_escape", "co2_avoidance", "reward_dan", "punishment_dan", "courtship_song", "backward_walk")
TRAIN_SCALE, VAL_SCALES = (0.8, 1.2), (0.7, 1.3)
# Fixed split seeds sit above every training seed, so the splits never share a noise stream.
TRAIN_SEED_MAX = 2_000_000_000
VAL_SEEDS = (2_000_000_001, 2_000_000_002)
REF_SEEDS = (2_050_000_001, 2_050_000_002)
TEST_SEEDS = tuple(2_100_000_001 + i for i in range(8))
READY_SEEDS = tuple(2_120_000_001 + i for i in range(4))  # every seed stays below 2**31
MIN_TARGET_HZ, COST, LIM, MIN_REGION_CELLS = 1.0, 0.25, 1.0, 200
CAP = 1.0  # credit per task stops at CAP x target (1 = reaching the target is enough); --cap overrides
FLOOR = -2.0 - COST * LIM  # below every passing reward
# Label-only neuron groups resolving the task pathways; every other neuron keeps its region (superclass).
GROUPS = (
    ("LPLC2", r"^LPLC2$"), ("LC4", r"^LC4$"), ("LC10a", r"^LC10a$"), ("ORN_vinegar", r"^ORN_(?:DM1|VA2|vinegar)$"),
    ("ORN", r"^ORN_"), ("uPN", r"^[A-Z][A-Za-z0-9+]*_[a-z][a-z0-9]*PN$"), ("KCg", r"^KCg(?:-|$)"), ("KC", r"^KC"),
    ("MBON", r"^MBON"), ("DAN", r"^(?:PAM|PPL)\d"), ("pC1", r"^pC1"),
    ("DN_readout", r"^(?:DNp01|DNa02|pIP10|DN_escape|DN_approach)$"),
)


# ---------------------------------------------------------------- model: blocks and gains
@dataclass(frozen=True)
class Blocks:
    labels: tuple[tuple[str, str], ...]  # (pre group, post group) per trainable block
    edge_block: np.ndarray               # trainable block of each stored edge in W.data order, -1 = fixed at x1
    synapses: np.ndarray
    edges: np.ndarray
    total_synapses: float

    @property
    def n(self) -> int:
        return len(self.labels)


def neuron_groups(conn: Connectome, groups=GROUPS) -> np.ndarray:
    types, out = [str(t) for t in conn.cell_types], np.array([str(r) for r in conn.regions], dtype=object)
    done = np.zeros(len(types), dtype=bool)
    for name, pattern in groups:
        rx = re.compile(pattern)
        hit = ~done & np.fromiter((rx.search(t) is not None for t in types), bool, len(types))
        out[hit], done = name, done | hit
    return out.astype(str)


def build_blocks(conn: Connectome, min_edges: int = 20, groups=GROUPS) -> Blocks:
    W = conn.W
    names, gid = np.unique(neuron_groups(conn, groups), return_inverse=True)
    post = np.repeat(np.arange(W.shape[0]), np.diff(W.indptr))
    codes, inv, counts = np.unique(gid[W.indices].astype(np.int64) * len(names) + gid[post],
                                   return_inverse=True, return_counts=True)
    mass = np.bincount(inv, weights=np.abs(W.data).astype(np.float64), minlength=len(codes))
    keep = counts >= min_edges
    index = np.full(len(codes), -1)
    index[keep] = np.arange(keep.sum())
    labels = tuple((str(names[c // len(names)]), str(names[c % len(names)])) for c in codes[keep])
    logger.info("blocks: groups=%d blocks=%d trainable=%d covering %.1f%% of synapses", len(names), len(codes),
                keep.sum(), 100 * mass[keep].sum() / max(mass.sum(), 1e-12))
    return Blocks(labels, index[inv], mass[keep], counts[keep], float(mass.sum()))


def apply_gains(conn: Connectome, blocks: Blocks, log2_gains) -> Connectome:
    """Scale each trainable block by 2**gain (x0.5-x2). Edges, signs and labels are unchanged."""
    theta = np.clip(np.asarray(log2_gains, dtype=np.float64), -LIM, LIM)
    if theta.shape != (blocks.n,) or len(blocks.edge_block) != conn.W.nnz:
        raise ValueError("Expected one gain per block of blocks built for this graph")
    scale, tuned = np.ones(conn.W.nnz), blocks.edge_block >= 0
    scale[tuned] = np.exp2(theta[blocks.edge_block[tuned]])
    W = conn.W
    matrix = scipy.sparse.csr_matrix(((W.data * scale).astype(W.dtype), W.indices.copy(), W.indptr.copy()), shape=W.shape)
    return replace(conn, W=matrix, meta={**conn.meta, "mode": "rl_weight_tuned"})


def deviation(blocks: Blocks, log2_gains) -> float:
    """Synapse-weighted mean |log2 gain| over the whole graph: 0 = untouched, 1 = all halved or doubled."""
    return float(np.abs(np.asarray(log2_gains, dtype=np.float64)) @ blocks.synapses / blocks.total_synapses)


# ---------------------------------------------------------------- activity check (c) and reward
def activity_check(stim, blank, base_stim, base_blank, regions, min_cells: int = MIN_REGION_CELLS):
    """Whole-brain guard plus per-region guard for regions of >= min_cells, against the base at the same seed."""
    failures = []
    big = [(str(r), regions == r) for r in np.unique(regions) if (regions == r).sum() >= min_cells]
    for label, cur, ref in (("stimulus", stim, base_stim), ("blank", blank, base_blank)):
        whole = rush_hour_check(SimpleNamespace(rates_hz=cur), SimpleNamespace(rates_hz=ref))
        if not whole["passed"]:
            failures.append(f"{label}: {whole['reason']}")
        for name, mask in big:
            m, b = float(cur[mask].mean()), float(ref[mask].mean())
            ratio = m / b if b > 0 else (0.0 if m == 0 else np.inf)
            if m > 200.0 or (b > 0 and ratio > 2.5):
                failures.append(f"{label}: region_blowup:{name}({ratio:.2f})")
            elif b > 0 and ratio < 0.25:
                failures.append(f"{label}: region_collapse:{name}({ratio:.2f})")
    return not failures, "; ".join(failures) or "ok"


def score(frame: pd.DataFrame, targets: dict, dev: float) -> float:
    """Mean over (task, scale) of clip(dHz / target, -1, CAP) minus the weight-change cost; FLOOR if any check fails."""
    if not frame.passed.all():
        return FLOOR
    delta = frame.groupby(["task", "scale"]).delta_hz.mean()
    terms = [np.clip(d / targets[task if task in targets else (task, scale)], -1.0, CAP)
             for (task, scale), d in delta.items()]
    return float(np.mean(terms) - COST * dev)


# ---------------------------------------------------------------- parallel evaluation
_W: dict = {}


def load_graph(src: dict):
    conn = make_synthetic_connectome(150, seed=0) if src["synthetic"] else load_binary_connectome(src["data_dir"])
    if src.get("calibration"):
        apply_drive_calibration(json.loads(Path(src["calibration"]).read_text())["drive_amps"])
    sim_cfg = DEFAULT_SIM_CFG
    if src.get("duration_ms"):
        sim_cfg = replace(sim_cfg, duration_ms=src["duration_ms"], onset_ms=src["duration_ms"] / 4)
    return conn, sim_cfg


def _quiet():
    logging.getLogger("connectome").setLevel(logging.WARNING)
    logging.getLogger("connectome.experiments").setLevel(logging.ERROR)  # tuned graphs are checked here instead


def _init(src: dict, min_block_edges: int):
    _quiet()
    conn, sim_cfg = load_graph(src)
    _W.clear()
    _W.update(conn=conn, sim_cfg=sim_cfg, blocks=build_blocks(conn, min_block_edges), key=None, graph=None)


def _job(job):
    key, theta, task, seed, scale = job
    if _W["key"] != key:  # one graph per model, reused across its tasks, seeds and scales
        _W["graph"] = _W["conn"] if theta is None else apply_gains(_W["conn"], _W["blocks"], theta)
        _W["key"] = key
    res = run_experiment(_W["graph"], task, seed=int(seed), sim_cfg=_W["sim_cfg"],
                         drive_amp=EXPERIMENTS[task].drive_amp * scale)
    meta = res.stimulus.meta
    return (key, task, int(seed), float(scale), float(meta["readout_delta_hz"]), int(meta["n_input"]),
            int(meta["n_readout"]), np.asarray(res.stimulus.rates_hz, np.float32), np.asarray(res.blank.rates_hz, np.float32))


class Evaluator:
    """Runs model x (task, scale) x seed jobs; the graph is loaded once per worker and base runs are cached."""

    def __init__(self, src: dict, min_block_edges: int, n_jobs: int = 1):
        _init(src, min_block_edges)
        self.conn, self.blocks, self.regions = _W["conn"], _W["blocks"], np.asarray(_W["conn"].regions)
        self.pool = ProcessPoolExecutor(n_jobs, initializer=_init, initargs=(src, min_block_edges)) if n_jobs > 1 else None
        self.base, self.n_jobs = {}, n_jobs

    def _run(self, jobs, chunk):
        return list(self.pool.map(_job, jobs, chunksize=chunk)) if self.pool else [_job(j) for j in jobs]

    def evaluate(self, models, task_scales, seeds) -> pd.DataFrame:
        """Rows for the base graph and every (name, log2 gains) model; tuned rows carry the activity check."""
        seeds = [int(s) for s in seeds]
        missing = [(t, s, sc) for t, sc in task_scales for s in seeds if (t, s, sc) not in self.base]
        jobs = [("base", None, t, s, sc) for t, s, sc in missing]
        jobs += [(name, theta, t, s, sc) for name, theta in models for t, sc in task_scales for s in seeds]
        # Jobs of one model share a chunk (one graph build) unless that would leave workers idle.
        per_model = max(1, len(task_scales) * len(seeds))
        out = self._run(jobs, max(1, min(per_model, -(-len(jobs) // (2 * self.n_jobs)))))
        for key, t, s, sc, d, n_in, n_out, stim, blank in out:
            if key == "base":
                self.base[(t, s, sc)] = (d, n_in, n_out, stim, blank)
        rows = []
        for t, sc in task_scales:
            for s in seeds:
                d, n_in, n_out, stim, blank = self.base[(t, s, sc)]
                ok, why = activity_check(stim, blank, stim, blank, self.regions)
                rows.append(dict(model="base", task=t, seed=s, scale=sc, delta_hz=d, n_input=n_in, n_readout=n_out,
                                 passed=ok, reason=why))
        for key, t, s, sc, d, n_in, n_out, stim, blank in out:
            if key != "base":
                ok, why = activity_check(stim, blank, *self.base[(t, s, sc)][3:], self.regions)
                rows.append(dict(model=key, task=t, seed=s, scale=sc, delta_hz=d, n_input=n_in, n_readout=n_out,
                                 passed=ok, reason=why))
        return pd.DataFrame(rows)

    def forget(self, seeds):
        for k in [k for k in self.base if k[1] in set(int(s) for s in seeds)]:
            del self.base[k]

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()


# ---------------------------------------------------------------- saved models
def _sha256(path) -> str | None:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None


def save_model(path: Path, name: str, theta, ev: Evaluator, src: dict, min_block_edges: int, tasks, selection: dict):
    blocks = ev.blocks
    payload = {
        "format": "rl_base_weight_gains", "format_version": 1, "name": name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_sha256": _sha256(__file__),
        "graph": {"source": ev.conn.meta.get("source"), "n_neurons": int(len(ev.conn.neuron_ids)),
                  "nnz": int(ev.conn.W.nnz), "wiring_fingerprint": wiring_fingerprint(ev.conn)},
        "drive_calibration": {"path": src.get("calibration"), "sha256": _sha256(src.get("calibration"))},
        "trained_tasks": list(tasks), "groups": [list(g) for g in GROUPS], "min_block_edges": min_block_edges,
        "max_log2_gain": LIM, "deviation": deviation(blocks, theta), "selection": selection,
        "blocks": [{"pre": a, "post": b, "edges": int(e), "synapses": float(s), "log2_gain": float(g), "gain": float(2 ** g)}
                   for (a, b), e, s, g in zip(blocks.labels, blocks.edges, blocks.synapses, np.asarray(theta))],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n")
    return path


def read_model(path) -> tuple[dict, dict]:
    payload = json.loads(Path(path).read_text())
    if payload.get("format") != "rl_base_weight_gains":
        raise ValueError(f"{path} is not an rl_base model file")
    return payload, {(b["pre"], b["post"]): b["log2_gain"] for b in payload["blocks"]}


def model_theta(path, blocks: Blocks) -> np.ndarray:
    _, gains = read_model(path)
    if set(gains) != set(blocks.labels):
        raise ValueError(f"{path}: block labels differ from this graph's blocks")
    return np.array([gains[label] for label in blocks.labels])


def load_model(path, conn: Connectome) -> Connectome:
    """Rebuild the tuned connectome from a saved model file (checks it was trained on this graph)."""
    payload, _ = read_model(path)
    if payload["graph"]["wiring_fingerprint"] != wiring_fingerprint(conn):
        raise ValueError(f"{path} was trained on a different graph (wiring fingerprint mismatch)")
    blocks = build_blocks(conn, payload["min_block_edges"], tuple(tuple(g) for g in payload["groups"]))
    return apply_gains(conn, blocks, model_theta(path, blocks))


def block_effects(history: pd.DataFrame, thetas: np.ndarray, blocks: Blocks, tasks, alpha: float = 1.0):
    """'Predict' model: ridge fit of each task's dHz on sampled log2 gains, within-iteration centred (Hz per doubling)."""
    rows = history[(history.model == "sample") & history.passed]
    groups = rows.iteration.to_numpy()
    X = thetas[rows.theta_row.to_numpy()]
    X = X - pd.DataFrame(X).groupby(groups).transform("mean").to_numpy()
    out = {}
    for t in tasks:
        y = rows[f"delta_{t}"].to_numpy()
        y = y - pd.Series(y).groupby(groups).transform("mean").to_numpy()
        out[t] = np.linalg.solve(X.T @ X + alpha * np.eye(blocks.n), X.T @ y)
    return pd.DataFrame(out, index=[f"{a} -> {b}" for a, b in blocks.labels])


# ---------------------------------------------------------------- subcommands
def readiness(ev: Evaluator, args) -> dict:
    tasks = args.tasks or list(TRAIN_TASKS + UNSEEN_TASKS)
    frame = ev.evaluate([], [(t, 1.0) for t in tasks], READY_SEEDS[:args.seeds])
    table = frame.groupby("task", sort=False).agg(delta_hz=("delta_hz", "mean"), sd_hz=("delta_hz", "std"),
                                                  n_input=("n_input", "first"), n_readout=("n_readout", "first"),
                                                  passed=("passed", "all"))
    table["responds_1hz"] = table.delta_hz >= MIN_TARGET_HZ
    table.to_csv(args.out_dir / "readiness.csv")
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))
    return {"readiness": table.reset_index().to_dict(orient="records")}


def train(ev: Evaluator, args, src) -> dict:
    tasks, blocks, rng = tuple(args.tasks or TRAIN_TASKS), ev.blocks, np.random.default_rng(args.seed)
    if blocks.n == 0:
        raise ValueError("No trainable block")
    ref = ev.evaluate([], [(t, 1.0) for t in tasks], REF_SEEDS)
    targets = {t: max(float(ref[ref.task == t].delta_hz.mean()), MIN_TARGET_HZ) for t in tasks}
    val_ts = [(t, sc) for t in tasks for sc in VAL_SCALES]
    val_base = ev.evaluate([], val_ts, VAL_SEEDS)
    val_targets = {k: max(float(g.delta_hz.mean()), MIN_TARGET_HZ) for k, g in val_base.groupby(["task", "scale"])}
    validation = [{"iteration": 0, "model": "base", "reward": score(val_base, val_targets, 0.0)}]
    mu, m1, m2 = np.zeros(blocks.n), np.zeros(blocks.n), np.zeros(blocks.n)
    rows, thetas, checkpoints, half = [], [], [], args.pop_size // 2
    for it in range(args.iterations):
        t0 = time.time()
        seeds = rng.integers(0, TRAIN_SEED_MAX, size=args.seeds_per_iter)
        scales = {t: float(rng.uniform(*TRAIN_SCALE)) for t in tasks}
        eps = rng.standard_normal((half, blocks.n))
        samples = np.clip(np.concatenate([mu + args.sigma * eps, mu - args.sigma * eps]), -LIM, LIM)
        models = [(f"mean{it}", mu.copy())] + [(f"s{it}_{i}", th) for i, th in enumerate(samples)]
        frame = ev.evaluate(models, [(t, scales[t]) for t in tasks], seeds)
        ev.forget(seeds)
        for name, theta in [("base", None)] + models:
            g = frame[frame.model == name]
            dev = 0.0 if theta is None else deviation(blocks, theta)
            kind = "base" if theta is None else ("mean" if name.startswith("mean") else "sample")
            rows.append({"iteration": it + 1, "model": kind, "theta_row": -1 if theta is None else len(thetas),
                         "deviation": dev, "passed": bool(g.passed.all()), "reward": score(g, targets, dev),
                         **{f"delta_{t}": float(g[g.task == t].delta_hz.mean()) for t in tasks},
                         **{f"scale_{t}": scales[t] for t in tasks}})
            if theta is not None:
                thetas.append(theta)
        r = np.array([row["reward"] for row in rows[-args.pop_size:]])
        util = r.argsort().argsort() / (len(r) - 1) - 0.5  # centred ranks
        grad = (util[:half] - util[half:]) @ eps / (args.pop_size * args.sigma)
        m1, m2 = 0.9 * m1 + 0.1 * grad, 0.999 * m2 + 0.001 * grad ** 2
        step = args.lr * (m1 / (1 - 0.9 ** (it + 1))) / (np.sqrt(m2 / (1 - 0.999 ** (it + 1))) + 1e-8)
        mu = np.clip(mu + step, -LIM, LIM)
        line = f"iter {it + 1}/{args.iterations}: base={rows[-args.pop_size - 2]['reward']:.3f} " \
               f"mean={rows[-args.pop_size - 1]['reward']:.3f} best_sample={r.max():.3f} " \
               f"deviation={deviation(blocks, mu):.3f} ({time.time() - t0:.0f}s)"
        if (it + 1) % args.val_every == 0 or it + 1 == args.iterations:
            key = f"val{it + 1}"  # unique: workers cache one graph per model name
            vf = ev.evaluate([(key, mu.copy())], val_ts, VAL_SEEDS)
            vf = vf[vf.model == key]
            v = score(vf, val_targets, deviation(blocks, mu))
            validation.append({"iteration": it + 1, "model": "checkpoint", "reward": v, "passed": bool(vf.passed.all()),
                               **{f"delta_{t}_x{sc}": float(g.delta_hz.mean()) for (t, sc), g in vf.groupby(["task", "scale"])}})
            checkpoints.append({"iteration": it + 1, "val_reward": v, "train_reward": rows[-args.pop_size - 1]["reward"],
                                "theta": mu.copy()})
            line += f" | validation={v:.3f}"
        logger.info(line)
    history, thetas = pd.DataFrame(rows), np.asarray(thetas).reshape(-1, blocks.n)
    history.to_csv(args.out_dir / "history.csv", index=False)
    pd.DataFrame(validation).to_csv(args.out_dir / "validation.csv", index=False)
    np.save(args.out_dir / "thetas.npy", thetas)
    ranked = sorted(checkpoints, key=lambda c: (-c["val_reward"], c["iteration"]))
    saved = []
    for rank, c in enumerate(ranked[:args.top_k], start=1):
        sel = {"rank": rank, "cap": CAP, "iteration": c["iteration"], "val_reward": c["val_reward"], "val_base_reward": validation[0]["reward"],
               "train_reward": c["train_reward"], "train_targets_hz": targets,
               "val_targets_hz": {f"{t}_x{sc}": v for (t, sc), v in val_targets.items()}}
        saved.append(str(save_model(args.out_dir / "models" / f"{args.name}_top{rank}.json", f"{args.name}_top{rank}",
                                    c["theta"], ev, src, args.min_block_edges, tasks, sel)))
    table = pd.DataFrame(blocks.labels, columns=["pre", "post"]).assign(
        edges=blocks.edges, synapses=blocks.synapses, synapse_share=blocks.synapses / blocks.total_synapses,
        log2_gain_final=mu, log2_gain_top1=ranked[0]["theta"])
    table.to_csv(args.out_dir / "blocks.csv", index=False)
    report = {"tasks": list(tasks), "targets_hz": targets, "val_targets_hz": {f"{t}_x{sc}": v for (t, sc), v in val_targets.items()},
              "blocks": blocks.n, "models": saved,
              "checkpoints": [{k: v for k, v in c.items() if k != "theta"} for c in ranked],
              "train_gain_last5": float((history[history.model == "mean"].reward.to_numpy()[-5:]
                                         - history[history.model == "base"].reward.to_numpy()[-5:]).mean()),
              "val_gain_top1": float(ranked[0]["val_reward"] - validation[0]["reward"])}
    if (history.model == "sample").sum() > blocks.n // 4:
        effects = block_effects(history, thetas, blocks, tasks)
        effects.to_csv(args.out_dir / "effects.csv", index_label="block")
    return report


def _bootstrap_ratio(tuned, base, rng, n=2000):
    idx = rng.integers(0, len(base), size=(n, len(base)))
    ratios = tuned[idx].mean(axis=1) / np.where(base[idx].mean(axis=1) == 0, np.nan, base[idx].mean(axis=1))
    return [float(np.nanpercentile(ratios, 2.5)), float(np.nanpercentile(ratios, 97.5))]


def random_control(blocks: Blocks, target_dev: float, rng) -> np.ndarray:
    """A random direction scaled (with clipping) to the same synapse-weighted size as the learned model."""
    z, lo, hi = rng.standard_normal(blocks.n), 0.0, 100.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if deviation(blocks, np.clip(mid * z, -LIM, LIM)) < target_dev else (lo, mid)
    return np.clip(hi * z, -LIM, LIM)


def test(ev: Evaluator, args) -> dict:
    blocks, rng = ev.blocks, np.random.default_rng(args.seed)
    models = [(Path(p).stem, model_theta(p, blocks)) for p in args.models]
    control_of = models[0]
    models.append((f"random_like_{control_of[0]}", random_control(blocks, deviation(blocks, control_of[1]), rng)))
    tasks = list(TRAIN_TASKS) + list(args.unseen)
    frame = ev.evaluate(models, [(t, 1.0) for t in tasks], TEST_SEEDS[:args.test_seeds])
    frame.to_csv(args.out_dir / "test.csv", index=False)
    base = frame[frame.model == "base"].set_index(["task", "seed"]).delta_hz
    rows = []
    for name, theta in [("base", np.zeros(blocks.n))] + models:
        g = frame[frame.model == name]
        for t in tasks:
            tuned = g[g.task == t].set_index("seed").delta_hz.reindex(base.loc[t].index).to_numpy()
            b = base.loc[t].to_numpy()
            informative = abs(b.mean()) >= MIN_TARGET_HZ
            rows.append({"model": name, "task": t, "split": "train_task" if t in TRAIN_TASKS else "unseen_task",
                         "delta_hz": float(tuned.mean()), "base_hz": float(b.mean()),
                         "retention": float(tuned.mean() / b.mean()) if b.mean() != 0 else np.nan,
                         "retention_ci95": _bootstrap_ratio(tuned, b, rng) if informative else None,
                         "informative": bool(informative), "passed": bool(g[g.task == t].passed.all()),
                         "deviation": deviation(blocks, theta)})
    table = pd.DataFrame(rows)
    table.to_csv(args.out_dir / "test_summary.csv", index=False)
    verdict = {}
    for name, _ in models:
        u = table[(table.model == name) & (table.split == "unseen_task") & table.informative]
        ctrl = table[(table.model == models[-1][0]) & (table.split == "unseen_task") & table.informative]
        verdict[name] = {
            "unseen_mean_retention": float(u.retention.mean()) if len(u) else None,
            "unseen_tasks_informative": u.task.tolist(),
            "every_unseen_ci_reaches_0.8": bool(all(ci[1] >= 0.8 for ci in u.retention_ci95)) if len(u) else None,
            "all_checks_pass": bool(table[table.model == name].passed.all()),
            "beats_random_control_on_unseen": bool(u.retention.mean() > ctrl.retention.mean()) if len(u) and len(ctrl) else None,
        }
    print(table.pivot(index="task", columns="model", values="retention").to_string(float_format=lambda v: f"{v:.2f}"))
    return {"test_seeds": list(TEST_SEEDS[:args.test_seeds]), "summary": table.to_dict(orient="records"), "verdict": verdict}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["readiness", "train", "test"])
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--data-dir", type=Path, help="MaleCNS binary directory")
    p.add_argument("--drive-calibration", type=Path)
    p.add_argument("--duration-ms", type=float, help="shorter trials for smoke runs")
    p.add_argument("--min-block-edges", type=int)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/rl_base"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--name", default="generalist")
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--pop-size", type=int, default=16)
    p.add_argument("--seeds-per-iter", type=int, default=2)
    p.add_argument("--val-every", type=int, default=3)
    p.add_argument("--sigma", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--cap", type=float, default=1.0, help="credit per task stops at cap x target")
    p.add_argument("--models", nargs="+", type=Path, help="test: model files; the first one gets the random control")
    p.add_argument("--unseen", nargs="*", default=list(UNSEEN_TASKS))
    p.add_argument("--test-seeds", type=int, default=8)
    p.add_argument("--seeds", type=int, default=4, help="readiness seeds")
    args = p.parse_args()
    if args.pop_size < 2 or args.pop_size % 2:
        p.error("--pop-size must be even")
    if args.command == "test" and not args.models:
        p.error("test needs --models")
    if not 1.0 <= args.cap <= 4.0:
        p.error("--cap must be in [1, 4]")
    global CAP
    CAP = args.cap
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    _quiet()
    args.min_block_edges = args.min_block_edges or (5 if args.synthetic else 20)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    src = {"synthetic": args.synthetic, "data_dir": str(args.data_dir) if args.data_dir else None,
           "calibration": str(args.drive_calibration) if args.drive_calibration else None, "duration_ms": args.duration_ms}
    t0 = time.time()
    ev = Evaluator(src, args.min_block_edges, args.n_jobs)
    try:
        result = {"readiness": readiness, "train": lambda e, a: train(e, a, src), "test": test}[args.command](ev, args)
    finally:
        ev.close()
    report = {"command": args.command, "args": {k: str(v) for k, v in vars(args).items()}, "source": src,
              "graph": {"n_neurons": int(len(ev.conn.neuron_ids)), "nnz": int(ev.conn.W.nnz),
                        "wiring_fingerprint": wiring_fingerprint(ev.conn)},
              "elapsed_min": (time.time() - t0) / 60, **result}
    (args.out_dir / f"{args.command}_report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    logger.info("%s done in %.1f min -> %s", args.command, report["elapsed_min"], args.out_dir)


if __name__ == "__main__":
    main()
