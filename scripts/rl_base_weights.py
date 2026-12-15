"""RL weight tuning on the base connectome: every synapse and sign kept, one gain per labelled block.

One generalist model (a single gain vector) is trained jointly on looming, female courtship and
vinegar, then checked on settings it never trained on:

  train       calibrated drive x 2 stratified scales in [0.8, 1.2] per task, fresh seeds  -> gradients
  validation  the trained tasks at drive x0.7 and x1.3 + held-out tasks (VAL_TASKS)        -> picks checkpoints
  test        every task at calibrated drive on 8 fixed seeds; TEST_TASKS are seen here only -> comparisons, once

Reward (design v2; every candidate is compared with the base graph on the same drive and seeds):
  task credit   1 inside a target band, falling with the log2 distance outside it (floor 1 - max_miss);
                band = [1.0, 1.5] x base for trained tasks that respond, an absolute Hz band for tasks
                whose base is ~0 (female), [0.8, 1.25] x base for held-out validation tasks
  combine       soft minimum across tasks, so the worst task drives learning
  selectivity   minus the rise of each trained readout under the other tasks' stimuli (summed over pairs)
  do no harm    minus the mean |log2| change in blank-trial firing of every group outside the task cells
  cost          minus the synapse-weighted mean |log2 gain|; a failed activity check scores FLOOR

Subcommands:
  readiness   base readout response for every task (which unseen tasks respond at all)
  train       NES on block gains; writes the top-k validation checkpoints as reusable model files
  test        compares base, saved models (any version) and a random control of matched size

Reuse a saved model in another experiment:
    sys.path.insert(0, "scripts"); from rl_base_weights import load_graph, load_model
    conn, sim_cfg = load_graph({"synthetic": False, "data_dir": ..., "calibration": "config/malecns_drive_calibration.json"})
    tuned = load_model("models/rl_base/generalist_top1.json", conn)   # a Connectome, all synapses kept
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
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

from connectome.data import load_binary_connectome, make_synthetic_connectome, select_population  # noqa: E402
from connectome.experiments import (  # noqa: E402
    DEFAULT_SIM_CFG, EXPERIMENTS, _build_drive_fn, apply_drive_calibration)
from connectome.sim import rush_hour_check, simulate  # noqa: E402
from connectome.types import Connectome  # noqa: E402
from connectome.wiring import wiring_fingerprint  # noqa: E402

logger = logging.getLogger("rl_base")
TRAIN_TASKS = ("looming_threat", "female_fly", "vinegar")
VAL_TASKS = ("lc4_escape", "backward_walk")  # held out from gradients; help pick checkpoints
TEST_TASKS = ("co2_avoidance", "courtship_song", "reward_dan", "punishment_dan")  # seen only by `test`
UNSEEN_TASKS = VAL_TASKS + TEST_TASKS
TRAIN_SCALE, VAL_SCALES = (0.8, 1.2), (0.7, 1.3)
# Fixed split seeds sit above every training seed, so the splits never share a noise stream.
TRAIN_SEED_MAX = 2_000_000_000
VAL_SEEDS = (2_000_000_001, 2_000_000_002)
REF_SEEDS = (2_050_000_001, 2_050_000_002)
TEST_SEEDS = tuple(2_100_000_001 + i for i in range(8))
READY_SEEDS = tuple(2_120_000_001 + i for i in range(4))  # every seed stays below 2**31
MIN_TARGET_HZ, MIN_REGION_CELLS, MIN_UNIT_CELLS = 1.0, 200, 20
LIM = 1.0  # max |log2 gain| (x0.5-x2); --max-log2-gain overrides
FLOOR = -20.0  # below every passing reward (>= -3 - 0.5 * 12 - 2 * 2 - cost at the defaults)
# Label-only neuron groups resolving the task pathways (first match wins); every other neuron keeps its
# region (superclass). Middle stages follow MaleCNS partners: LC10a -> AOTU/TuTuA, LPLC2 -> PVLP,
# LAL/PS -> DNa02, ORN_DM1/VA2 -> DM1/VA2 PNs and AL local neurons, PNs -> lateral horn.
GROUPS = (
    ("LPLC2", r"^LPLC2$"), ("LC4", r"^LC4$"), ("LC10a", r"^LC10a$"),
    ("ORN_vinegar", r"^ORN_(?:DM1|VA2|vinegar)$"), ("ORN", r"^ORN_"),
    ("uPN_vinegar", r"^(?:DM1|VA2)_[a-z][a-z0-9]*PN$"), ("uPN", r"^[A-Z][A-Za-z0-9+]*_[a-z][a-z0-9]*PN$"),
    ("AL_LN", r"^[a-z0-9]*LN\d"), ("KCg", r"^KCg(?:-|$)"), ("KC", r"^KC"), ("MBON", r"^MBON"),
    ("DAN", r"^(?:PAM|PPL)\d"), ("LH", r"^LH"), ("AOTU", r"^(?:AOTU\d|TuTuA)"), ("PVLP", r"^PVLP\d"),
    ("steering", r"^(?:LAL|PS)\d"), ("pC1", r"^pC1"),
    ("DN_escape", r"^(?:DNp01|DN_escape)$"), ("DN_approach", r"^(?:DNa02|pIP10|DN_approach)$"),
)


@dataclass(frozen=True)
class Reward:
    """Reward settings, fixed before a run and saved with every model."""

    band: tuple = (1.0, 1.5)        # trained task with a working base: x base at the same drive and seeds
    keep_band: tuple = (0.8, 1.25)  # held-out validation task: stay near the base
    abs_bands: tuple = (("female_fly", 3.0, 10.0),)  # Hz, for tasks whose base response is ~0
    slack_hz: float = 1.0           # the upper edge is at least base + slack (room for weak, noisy responses)
    eps_hz: float = 0.5             # smoothing inside the log ratios
    max_miss: float = 4.0           # credit floor = 1 - max_miss (log2 units)
    tau: float = 0.5                # soft-min temperature across tasks (smaller = worst task dominates)
    sel: float = 0.5                # weight of off-target readout increases
    harm: float = 2.0               # weight of blank-trial firing changes outside the task cells
    cost: float = 0.25              # weight of the synapse-weighted mean |log2 gain|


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


def apply_gains(conn: Connectome, blocks: Blocks, log2_gains, lim: float | None = None) -> Connectome:
    """Scale each trainable block by 2**gain. Edges, signs and labels are unchanged."""
    lim = LIM if lim is None else lim
    theta = np.clip(np.asarray(log2_gains, dtype=np.float64), -lim, lim)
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


# ---------------------------------------------------------------- activity check (c), harm and reward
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


def harm_units(conn: Connectome, min_cells: int = MIN_UNIT_CELLS, tasks=TRAIN_TASKS) -> tuple[np.ndarray, list]:
    """Unit id per neuron (-1 = excluded): neuron groups minus every trained task's input, modulator and readout cells."""
    task_cells = np.zeros(len(conn.cell_types), dtype=bool)
    for t in tasks:
        spec = EXPERIMENTS[t]
        for pattern in (spec.input_pattern, spec.mod_pattern, spec.readout_pattern):
            if pattern:
                task_cells |= select_population(conn, pattern)
    groups = np.where(task_cells, "", neuron_groups(conn))
    names = [g for g in np.unique(groups) if g and (groups == g).sum() >= min_cells]
    ids = np.full(len(groups), -1)
    for i, g in enumerate(names):
        ids[groups == g] = i
    return ids, names


def harm_value(blank, base_blank, unit_ids, n_units: int) -> float:
    """Mean over units of |log2((rate + 1) / (base rate + 1))| on the blank trial of the same seed."""
    if n_units == 0:
        return 0.0
    keep = unit_ids >= 0
    size = np.bincount(unit_ids[keep], minlength=n_units)
    cur = np.bincount(unit_ids[keep], weights=np.asarray(blank, np.float64)[keep], minlength=n_units) / size
    ref = np.bincount(unit_ids[keep], weights=np.asarray(base_blank, np.float64)[keep], minlength=n_units) / size
    return float(np.mean(np.abs(np.log2((cur + 1.0) / (ref + 1.0)))))


def band_for(task: str, base_hz: float, rw: Reward, keep: bool = False) -> tuple[float, float]:
    for name, lo, hi in rw.abs_bands:
        if name == task:
            return float(lo), float(hi)
    lo_f, hi_f = rw.keep_band if keep else rw.band
    b = max(float(base_hz), 0.0)
    return lo_f * b, max(hi_f * b, b + rw.slack_hz)


def credit(x: float, lo: float, hi: float, rw: Reward) -> float:
    """1 inside [lo, hi]; outside, 1 minus the log2 distance to the nearest edge (floored at 1 - max_miss)."""
    x = max(float(x), 0.0)
    if x < lo:
        miss = math.log2((lo + rw.eps_hz) / (x + rw.eps_hz))
    elif x > hi:
        miss = math.log2((x + rw.eps_hz) / (hi + rw.eps_hz))
    else:
        miss = 0.0
    return 1.0 - min(miss, rw.max_miss)


def soft_min(values, tau: float) -> float:
    v = np.asarray(list(values), dtype=np.float64)
    return float(v.min() - tau * np.log(np.mean(np.exp(-(v - v.min()) / tau))))


def score(frame: pd.DataFrame, base: pd.DataFrame, rw: Reward, dev: float, norms: dict, keep_tasks=()) -> dict:
    """Reward of one model from its rows and the base rows on the same (task, scale, seed) trials."""
    out = {"reward": FLOOR, "soft_min": np.nan, "sel": np.nan, "harm": np.nan}
    if not frame.passed.all():
        return out
    cols = ["delta_hz", "harm", *[f"cross_{r}" for r in TRAIN_TASKS]]
    x, b = frame.groupby(["task", "scale"])[cols].mean(), base.groupby(["task", "scale"])[cols].mean()
    per_task, leaks = defaultdict(list), defaultdict(list)
    for (t, sc), row in x.iterrows():
        per_task[t].append(credit(row.delta_hz, *band_for(t, b.loc[(t, sc), "delta_hz"], rw, keep=t in keep_tasks), rw))
        if t in TRAIN_TASKS:  # rise of every other trained readout under this stimulus, in units of that readout's response
            leaks[t].append(sum(float(np.clip((row[f"cross_{r}"] - b.loc[(t, sc), f"cross_{r}"]) / norms[r], 0.0, 2.0))
                                for r in TRAIN_TASKS if r != t))
    credits = {t: float(np.mean(v)) for t, v in per_task.items()}
    out.update(soft_min=soft_min(credits.values(), rw.tau), sel=float(sum(np.mean(v) for v in leaks.values())),
               harm=float(min(x.harm.mean(), 2.0)), **{f"credit_{t}": c for t, c in credits.items()})
    out["reward"] = out["soft_min"] - rw.sel * out["sel"] - rw.harm * out["harm"] - rw.cost * dev
    return out


def readout_norms(ref: pd.DataFrame, rw: Reward) -> dict:
    """Scale of each trained readout's own response (base at calibrated drive, or its absolute band floor)."""
    norms = {}
    for r in TRAIN_TASKS:
        own = float(ref[ref.task == r].delta_hz.mean()) if (ref.task == r).any() else MIN_TARGET_HZ
        floor = max([lo for name, lo, _ in rw.abs_bands if name == r], default=MIN_TARGET_HZ)
        norms[r] = max(own, floor, MIN_TARGET_HZ)
    return norms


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


def _init(src: dict, min_block_edges: int, lim: float = 1.0):
    global LIM
    LIM = lim
    _quiet()
    conn, sim_cfg = load_graph(src)
    _W.clear()
    _W.update(conn=conn, sim_cfg=sim_cfg, blocks=build_blocks(conn, min_block_edges), key=None, graph=None, blanks={},
              masks={}, readouts=[select_population(conn, EXPERIMENTS[r].readout_pattern) for r in TRAIN_TASKS])


def _task_masks(task: str):
    if task not in _W["masks"]:
        spec, conn = EXPERIMENTS[task], _W["conn"]
        mod = select_population(conn, spec.mod_pattern) if spec.mod_pattern else np.zeros(len(conn.neuron_ids), bool)
        _W["masks"][task] = (select_population(conn, spec.input_pattern), mod, select_population(conn, spec.readout_pattern))
    return _W["masks"][task]


def _job(job):
    """One stimulus run (the blank run is shared by every task and scale of the same graph and seed)."""
    key, spec, task, seed, scale = job
    if _W["key"] != key:  # one graph per model, reused across its tasks, seeds and scales
        if spec is None:
            graph = _W["conn"]
        elif isinstance(spec, str):
            graph = load_model(spec, _W["conn"])
        else:
            graph = apply_gains(_W["conn"], _W["blocks"], spec)
        _W.update(key=key, graph=graph, blanks={})
    graph, cfg, exp = _W["graph"], _W["sim_cfg"], EXPERIMENTS[task]
    inp, mod, readout = _task_masks(task)
    drive = _build_drive_fn(exp, inp, mod, cfg, exp.drive_amp * scale, exp.mod_amp)
    stim = np.asarray(simulate(graph, drive_fn=drive, cfg=cfg, seed=int(seed)).rates_hz, np.float32)
    if int(seed) not in _W["blanks"]:
        _W["blanks"][int(seed)] = np.asarray(simulate(graph, drive_fn=None, cfg=cfg, seed=int(seed)).rates_hz, np.float32)
    blank = _W["blanks"][int(seed)]
    delta = stim.astype(np.float64) - blank
    own = float(delta[readout].mean()) if readout.any() else 0.0
    cross = [float(delta[m].mean()) if m.any() else 0.0 for m in _W["readouts"]]
    return key, task, int(seed), float(scale), own, int(inp.sum()), int(readout.sum()), cross, stim, blank


class Evaluator:
    """Runs model x (task, scale) x seed jobs; the graph is loaded once per worker and base runs are cached."""

    def __init__(self, src: dict, min_block_edges: int, n_jobs: int = 1, lim: float = 1.0,
                 min_unit_cells: int = MIN_UNIT_CELLS):
        _init(src, min_block_edges, lim)
        self.conn, self.blocks, self.regions = _W["conn"], _W["blocks"], np.asarray(_W["conn"].regions)
        self.unit_ids, self.unit_names = harm_units(self.conn, min_unit_cells)
        logger.info("do-no-harm units: %d groups of >= %d cells outside the task cells", len(self.unit_names), min_unit_cells)
        self.pool = (ProcessPoolExecutor(n_jobs, initializer=_init, initargs=(src, min_block_edges, lim))
                     if n_jobs > 1 else None)
        self.base, self.n_jobs = {}, n_jobs

    def _run(self, jobs, chunk):
        return list(self.pool.map(_job, jobs, chunksize=chunk)) if self.pool else [_job(j) for j in jobs]

    def _row(self, model, t, s, sc, d, n_in, n_out, cross, stim, blank):
        base = self.base[(t, s, sc)]
        ok, why = activity_check(stim, blank, base[4], base[5], self.regions)
        return dict(model=model, task=t, seed=s, scale=sc, delta_hz=d, n_input=n_in, n_readout=n_out, passed=ok,
                    reason=why, harm=harm_value(blank, base[5], self.unit_ids, len(self.unit_names)),
                    **{f"cross_{r}": c for r, c in zip(TRAIN_TASKS, cross)})

    def evaluate(self, models, task_scales, seeds) -> pd.DataFrame:
        """Rows for the base graph and every (name, spec) model; spec = log2 gains or a saved model path."""
        seeds = [int(s) for s in seeds]
        missing = [(t, s, sc) for s in seeds for t, sc in task_scales if (t, s, sc) not in self.base]
        jobs = [("base", None, t, s, sc) for t, s, sc in missing]
        jobs += [(name, spec, t, s, sc) for name, spec in models for s in seeds for t, sc in task_scales]
        # A chunk is one (model, seed): one graph build and one blank run. Smaller chunks only when that
        # would leave workers idle.
        per_seed = max(1, len(task_scales))
        chunk = per_seed if len(jobs) // per_seed >= self.n_jobs else max(1, -(-len(jobs) // self.n_jobs))
        out = self._run(jobs, chunk)
        for key, t, s, sc, d, n_in, n_out, cross, stim, blank in out:
            if key == "base":
                self.base[(t, s, sc)] = (d, n_in, n_out, cross, stim, blank)
        rows = [self._row("base", t, s, sc, *self.base[(t, s, sc)]) for t, sc in task_scales for s in seeds]
        rows += [self._row(key, t, s, sc, d, n_in, n_out, cross, stim, blank)
                 for key, t, s, sc, d, n_in, n_out, cross, stim, blank in out if key != "base"]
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


def save_model(path: Path, name: str, theta, ev: Evaluator, src: dict, min_block_edges: int, tasks, selection: dict,
               rw: Reward | None = None, val_tasks=()):
    blocks = ev.blocks
    payload = {
        "format": "rl_base_weight_gains", "format_version": 2, "name": name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_sha256": _sha256(__file__),
        "graph": {"source": ev.conn.meta.get("source"), "n_neurons": int(len(ev.conn.neuron_ids)),
                  "nnz": int(ev.conn.W.nnz), "wiring_fingerprint": wiring_fingerprint(ev.conn)},
        "drive_calibration": {"path": src.get("calibration"), "sha256": _sha256(src.get("calibration"))},
        "trained_tasks": list(tasks), "validation_tasks": list(val_tasks), "groups": [list(g) for g in GROUPS],
        "min_block_edges": min_block_edges, "max_log2_gain": LIM, "reward": asdict(rw) if rw else None,
        "deviation": deviation(blocks, theta), "selection": selection,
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
    return apply_gains(conn, blocks, model_theta(path, blocks), lim=payload.get("max_log2_gain", 1.0))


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


def schedule(start: float, end: float, it: int, n: int) -> float:
    """Cosine decay from start (first iteration) to end (last iteration)."""
    frac = it / max(n - 1, 1)
    return end + (start - end) * 0.5 * (1 + math.cos(math.pi * frac))


def train_scales(rng, k: int) -> list[float]:
    """k drive scales per task, one drawn from each of k equal strata of TRAIN_SCALE (both sides of the cliff)."""
    edges = np.linspace(*TRAIN_SCALE, k + 1)
    return [float(rng.uniform(edges[i], edges[i + 1])) for i in range(k)]


def train(ev: Evaluator, args, src) -> dict:
    tasks, blocks, rng, rw = tuple(args.tasks or TRAIN_TASKS), ev.blocks, np.random.default_rng(args.seed), args.reward
    val_tasks = tuple(t for t in args.val_tasks if t not in tasks)
    if blocks.n == 0:
        raise ValueError("No trainable block")
    ref = ev.evaluate([], [(t, 1.0) for t in TRAIN_TASKS], REF_SEEDS)
    norms = readout_norms(ref[ref.model == "base"], rw)
    val_ts = [(t, sc) for t in tasks for sc in VAL_SCALES] + [(t, 1.0) for t in val_tasks]
    val_base = ev.evaluate([], val_ts, VAL_SEEDS)
    v0 = score(val_base, val_base, rw, 0.0, norms, keep_tasks=val_tasks)
    validation = [{"iteration": 0, "model": "base", **v0, "passed": True,
                   **{f"delta_{t}_x{sc}": float(g.delta_hz.mean()) for (t, sc), g in val_base.groupby(["task", "scale"])}}]
    logger.info("readout norms (Hz): %s | validation base: %s", {k: round(v, 2) for k, v in norms.items()},
                {k: round(v, 3) for k, v in v0.items()})
    mu, m1, m2 = np.zeros(blocks.n), np.zeros(blocks.n), np.zeros(blocks.n)
    rows, thetas, checkpoints, half = [], [], [], args.pop_size // 2
    for it in range(args.iterations):
        t0 = time.time()
        sigma, lr = schedule(args.sigma, args.sigma_end, it, args.iterations), schedule(args.lr, args.lr_end, it, args.iterations)
        seeds = rng.integers(0, TRAIN_SEED_MAX, size=args.seeds_per_iter)
        scales = {t: train_scales(rng, args.scales_per_task) for t in tasks}
        task_scales = [(t, sc) for t in tasks for sc in scales[t]]
        eps = rng.standard_normal((half, blocks.n))
        samples = np.clip(np.concatenate([mu + sigma * eps, mu - sigma * eps]), -LIM, LIM)
        models = [(f"mean{it}", mu.copy())] + [(f"s{it}_{i}", th) for i, th in enumerate(samples)]
        frame = ev.evaluate(models, task_scales, seeds)
        ev.forget(seeds)
        base = frame[frame.model == "base"]
        for name, theta in [("base", None)] + models:
            g = frame[frame.model == name]
            dev = 0.0 if theta is None else deviation(blocks, theta)
            kind = "base" if theta is None else ("mean" if name.startswith("mean") else "sample")
            row = {"iteration": it + 1, "model": kind, "theta_row": -1 if theta is None else len(thetas),
                   "sigma": sigma, "lr": lr, "deviation": dev, "passed": bool(g.passed.all()),
                   **score(g, base, rw, dev, norms)}
            for t in tasks:
                row[f"delta_{t}"] = float(g[g.task == t].delta_hz.mean())
                for k, sc in enumerate(scales[t]):
                    row[f"delta_{t}_s{k}"] = float(g[(g.task == t) & (g.scale == sc)].delta_hz.mean())
                    row[f"scale_{t}_s{k}"] = sc
            rows.append(row)
            if theta is not None:
                thetas.append(theta)
        r = np.array([row["reward"] for row in rows[-args.pop_size:]])
        util = r.argsort().argsort() / (len(r) - 1) - 0.5  # centred ranks
        grad = (util[:half] - util[half:]) @ eps / (args.pop_size * sigma)
        m1, m2 = 0.9 * m1 + 0.1 * grad, 0.999 * m2 + 0.001 * grad ** 2
        step = lr * (m1 / (1 - 0.9 ** (it + 1))) / (np.sqrt(m2 / (1 - 0.999 ** (it + 1))) + 1e-8)
        mu = np.clip(mu + step, -LIM, LIM)
        b_row, m_row = rows[-args.pop_size - 2], rows[-args.pop_size - 1]
        line = (f"iter {it + 1}/{args.iterations}: base={b_row['reward']:.3f} mean={m_row['reward']:.3f} "
                f"best_sample={r.max():.3f} passed={int(sum(x['passed'] for x in rows[-args.pop_size:]))}/{args.pop_size} "
                f"| mean model dHz " + " ".join(f"{t}={m_row[f'delta_{t}']:.2f}(base {b_row[f'delta_{t}']:.2f})" for t in tasks)
                + f" sel={m_row['sel']:.3f} harm={m_row['harm']:.3f} deviation={deviation(blocks, mu):.3f} "
                f"sigma={sigma:.3f} lr={lr:.4f} ({time.time() - t0:.0f}s)")
        if (it + 1) % args.val_every == 0 or it + 1 == args.iterations:
            key = f"val{it + 1}"  # unique: workers cache one graph per model name
            vf = ev.evaluate([(key, mu.copy())], val_ts, VAL_SEEDS)
            vf = vf[vf.model == key]
            v = score(vf, val_base, rw, deviation(blocks, mu), norms, keep_tasks=val_tasks)
            validation.append({"iteration": it + 1, "model": "checkpoint", **v, "passed": bool(vf.passed.all()),
                               **{f"delta_{t}_x{sc}": float(g.delta_hz.mean()) for (t, sc), g in vf.groupby(["task", "scale"])}})
            checkpoints.append({"iteration": it + 1, "val_reward": v["reward"], "train_reward": m_row["reward"],
                                "theta": mu.copy()})
            line += f" | validation={v['reward']:.3f} (" + " ".join(
                f"{k[7:]}={v[k]:.2f}" for k in v if k.startswith("credit_")) + f" sel={v['sel']:.3f} harm={v['harm']:.3f})"
        logger.info(line)
    history, thetas = pd.DataFrame(rows), np.asarray(thetas).reshape(-1, blocks.n)
    history.to_csv(args.out_dir / "history.csv", index=False)
    pd.DataFrame(validation).to_csv(args.out_dir / "validation.csv", index=False)
    np.save(args.out_dir / "thetas.npy", thetas)
    ranked = sorted(checkpoints, key=lambda c: (-c["val_reward"], c["iteration"]))
    saved = []
    for rank, c in enumerate(ranked[:args.top_k], start=1):
        sel = {"rank": rank, "iteration": c["iteration"], "val_reward": c["val_reward"], "val_base_reward": validation[0]["reward"],
               "train_reward": c["train_reward"], "readout_norms_hz": norms}
        saved.append(str(save_model(args.out_dir / "models" / f"{args.name}_top{rank}.json", f"{args.name}_top{rank}",
                                    c["theta"], ev, src, args.min_block_edges, tasks, sel, rw, val_tasks)))
    table = pd.DataFrame(blocks.labels, columns=["pre", "post"]).assign(
        edges=blocks.edges, synapses=blocks.synapses, synapse_share=blocks.synapses / blocks.total_synapses,
        log2_gain_final=mu, log2_gain_top1=ranked[0]["theta"])
    table.to_csv(args.out_dir / "blocks.csv", index=False)
    report = {"tasks": list(tasks), "validation_tasks": list(val_tasks), "reward": asdict(rw), "readout_norms_hz": norms,
              "blocks": blocks.n, "harm_units": ev.unit_names, "models": saved,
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


def split_of(task: str, val_tasks) -> str:
    return "train_task" if task in TRAIN_TASKS else ("val_task" if task in val_tasks else "test_task")


def test(ev: Evaluator, args) -> dict:
    """Every model on the same test seeds at calibrated drive; models may come from any code version."""
    blocks, rng, rw = ev.blocks, np.random.default_rng(args.seed), args.reward
    models = [(Path(p).stem, str(p)) for p in args.models]
    if len({m[0] for m in models}) != len(models):  # workers cache one graph per model name
        raise ValueError("test needs model files with distinct names")
    first, _ = read_model(args.models[0])
    control = f"random_like_{models[0][0]}"
    models.append((control, random_control(blocks, first["deviation"], rng)))
    tasks = list(TRAIN_TASKS) + list(args.unseen)
    frame = ev.evaluate(models, [(t, 1.0) for t in tasks], TEST_SEEDS[:args.test_seeds])
    frame.to_csv(args.out_dir / "test.csv", index=False)
    base_rows = frame[frame.model == "base"]
    base = base_rows.set_index(["task", "seed"])
    rows, cross_rows = [], []
    for name in ["base"] + [m[0] for m in models]:
        g = frame[frame.model == name]
        for t in tasks:
            tuned = g[g.task == t].set_index("seed").reindex(base.loc[t].index)
            b = base.loc[t].delta_hz.to_numpy()
            x = tuned.delta_hz.to_numpy()
            informative = abs(b.mean()) >= MIN_TARGET_HZ
            lo, hi = band_for(t, b.mean(), rw, keep=t not in TRAIN_TASKS)
            rows.append({"model": name, "task": t, "split": split_of(t, args.val_tasks),
                         "delta_hz": float(x.mean()), "base_hz": float(b.mean()),
                         "retention": float(x.mean() / b.mean()) if b.mean() != 0 else np.nan,
                         "retention_ci95": _bootstrap_ratio(x, b, rng) if informative else None,
                         "band_lo_hz": lo, "band_hi_hz": hi, "in_band": bool(lo <= x.mean() <= hi),
                         "informative": bool(informative), "passed": bool(g[g.task == t].passed.all()),
                         "blank_harm": float(g[g.task == t].harm.mean())})
            if t in TRAIN_TASKS:
                for r in TRAIN_TASKS:
                    if r != t:
                        cross_rows.append({"model": name, "stimulus": t, "readout": r,
                                           "delta_hz": float(tuned[f"cross_{r}"].mean()),
                                           "base_hz": float(base.loc[t][f"cross_{r}"].mean())})
    table, cross = pd.DataFrame(rows), pd.DataFrame(cross_rows)
    cross["increase_hz"] = cross.delta_hz - cross.base_hz
    table.to_csv(args.out_dir / "test_summary.csv", index=False)
    cross.to_csv(args.out_dir / "test_cross_talk.csv", index=False)
    verdict = {}
    ctrl = table[(table.model == control) & (table.split == "test_task") & table.informative]
    for name, _ in models:
        m = table[table.model == name]
        tr, va = m[m.split == "train_task"], m[m.split == "val_task"]
        te = m[(m.split == "test_task") & m.informative]
        c = cross[cross.model == name]
        verdict[name] = {
            "train_in_band": dict(zip(tr.task, tr.in_band.astype(bool))),
            "train_hz": dict(zip(tr.task, tr.delta_hz)),
            "val_task_retention": dict(zip(va.task, va.retention)),
            "test_task_mean_retention": float(te.retention.mean()) if len(te) else None,
            "test_tasks_informative": te.task.tolist(),
            "every_test_ci_reaches_0.8": bool(all(ci[1] >= 0.8 for ci in te.retention_ci95)) if len(te) else None,
            "beats_random_control_on_test_tasks": bool(te.retention.mean() > ctrl.retention.mean()) if len(te) and len(ctrl) else None,
            "all_checks_pass": bool(m.passed.all()),
            "max_cross_talk_increase_hz": float(c.increase_hz.max()) if len(c) else None,
            "blank_harm": float(m.blank_harm.mean()),
        }
    print(table.pivot(index="task", columns="model", values="delta_hz").to_string(float_format=lambda v: f"{v:.2f}"))
    return {"test_seeds": list(TEST_SEEDS[:args.test_seeds]), "reward": asdict(rw), "summary": table.to_dict(orient="records"),
            "cross_talk": cross.to_dict(orient="records"), "verdict": verdict}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["readiness", "train", "test"])
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--data-dir", type=Path, help="MaleCNS binary directory")
    p.add_argument("--drive-calibration", type=Path)
    p.add_argument("--duration-ms", type=float, help="shorter trials for smoke runs")
    p.add_argument("--min-block-edges", type=int)
    p.add_argument("--max-log2-gain", type=float, default=1.0, help="gain range x2**-g .. x2**g")
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/rl_base"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--val-tasks", nargs="*", default=list(VAL_TASKS))
    p.add_argument("--name", default="generalist")
    p.add_argument("--iterations", type=int, default=60)
    p.add_argument("--pop-size", type=int, default=62)
    p.add_argument("--seeds-per-iter", type=int, default=2)
    p.add_argument("--scales-per-task", type=int, default=2)
    p.add_argument("--val-every", type=int, default=3)
    p.add_argument("--sigma", type=float, default=0.2)
    p.add_argument("--sigma-end", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--lr-end", type=float, default=0.01)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--band", type=float, nargs=2, default=list(Reward.band), help="trained-task band, x base")
    p.add_argument("--keep-band", type=float, nargs=2, default=list(Reward.keep_band), help="held-out task band, x base")
    p.add_argument("--female-band", type=float, nargs=2, default=list(Reward.abs_bands[0][1:]), help="female band, Hz")
    p.add_argument("--tau", type=float, default=Reward.tau)
    p.add_argument("--sel-weight", type=float, default=Reward.sel)
    p.add_argument("--harm-weight", type=float, default=Reward.harm)
    p.add_argument("--cost", type=float, default=Reward.cost)
    p.add_argument("--models", nargs="+", type=Path, help="test: model files; the first one gets the random control")
    p.add_argument("--unseen", nargs="*", default=list(UNSEEN_TASKS))
    p.add_argument("--test-seeds", type=int, default=8)
    p.add_argument("--seeds", type=int, default=4, help="readiness seeds")
    args = p.parse_args()
    if args.pop_size < 2 or args.pop_size % 2:
        p.error("--pop-size must be even")
    if args.command == "test" and not args.models:
        p.error("test needs --models")
    if not (0 < args.band[0] <= 1.0 <= args.band[1] and 0 < args.keep_band[0] <= 1.0 <= args.keep_band[1]):
        p.error("bands must contain 1.0 (the base)")
    if not 0 <= args.female_band[0] < args.female_band[1]:
        p.error("--female-band needs 0 <= low < high")
    global LIM
    LIM = args.max_log2_gain
    args.reward = Reward(band=tuple(args.band), keep_band=tuple(args.keep_band),
                         abs_bands=(("female_fly", *args.female_band),), tau=args.tau, sel=args.sel_weight,
                         harm=args.harm_weight, cost=args.cost)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    _quiet()
    args.min_block_edges = args.min_block_edges or (5 if args.synthetic else 20)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    src = {"synthetic": args.synthetic, "data_dir": str(args.data_dir) if args.data_dir else None,
           "calibration": str(args.drive_calibration) if args.drive_calibration else None, "duration_ms": args.duration_ms}
    t0 = time.time()
    ev = Evaluator(src, args.min_block_edges, args.n_jobs, LIM, 5 if args.synthetic else MIN_UNIT_CELLS)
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
