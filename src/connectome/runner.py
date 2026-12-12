"""Layer 3A: Deterministic 10^x CPU and Slurm-shardable wiring sweep runner."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
import math
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np

from connectome.experiments import DEFAULT_SIM_CFG, EXPERIMENTS, ExperimentSpec, register_experiment, run_experiment
from connectome.sim import SIM_KERNEL, RhythmDrive, SimConfig
from connectome.types import Connectome, FrozenDict, PairedSimResult
from connectome.wiring import REWIRING_MODES, apply_lesion, rewire, wiring_fingerprint

logger = logging.getLogger(__name__)
DEFAULT_RUNGS: tuple[str, ...] = (
    "standard", "rung1_full_shuffle", "rung2_sign_shuffle",
    "rung3_degree_strength_swap", "rung4_region_swap",  # Spatial draws require a prespecified radius.
)
DEFAULT_EXPERIMENTS: tuple[str, ...] = ("looming_threat", "vinegar", "female_fly")
_LESION_MODES = frozenset({"outgoing", "incoming", "both"})
_SWAP_RUNGS = ("rung3_degree_strength_swap", "rung4_region_swap", "rung5_spatial_swap")
_SHARD_STRATEGIES = frozenset({"stride", "block"})


def _validate_label(value: str, name: str) -> str:
    if (
        not value
        or not value.strip()
        or value in (".", "..")
        or Path(value).is_absolute()
        or any(ch in value for ch in ("/", "\\", "\x00"))
    ):
        raise ValueError(f"SweepConfig.{name} contains invalid path-component label {value!r}")
    return value


def _coerce_tuple(values: Sequence[str], name: str, allowed: Mapping[str, Any] | None = None) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"SweepConfig.{name} must be a sequence of strings, not {type(values).__name__}")
    out = tuple(_validate_label(str(v), name) for v in values)
    if not out or len(set(out)) != len(out):
        raise ValueError(f"SweepConfig.{name} must be non-empty and unique, got {out!r}")
    if allowed is not None and (bad := [v for v in out if v not in allowed]):
        raise ValueError(f"Unknown {name} {bad!r}; expected subset of {sorted(allowed)}")
    return out


def _derive_seed(base_seed: int, rung: str, draw_id: int, experiment: str, lesion: str, seed_idx: int) -> int:
    """Derive a deterministic 31-bit seed via SHA-256 across processes and platforms."""
    token = f"{int(base_seed)}|{rung}|{int(draw_id)}|{experiment}|{lesion}|{int(seed_idx)}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(token).digest()[:4], "little") & 0x7FFF_FFFF


@dataclass(frozen=True)
class SweepConfig:
    """Configuration for deterministic 10^x connectome wiring sweeps."""

    rungs: tuple[str, ...] = DEFAULT_RUNGS
    n_draws: int = 10
    experiments: tuple[str, ...] = DEFAULT_EXPERIMENTS
    lesions: tuple[str, ...] = ("intact",)
    n_seeds: int = 1
    base_seed: int = 0
    out_dir: str | Path = Path("outputs/sweep")
    n_jobs: int = 1
    sim_cfg: SimConfig | None = None
    lesion_masks: Mapping[str, np.ndarray] | None = None
    lesion_mode: str = "outgoing"
    rewire_kwargs: Mapping[str, Any] | None = None
    overwrite: bool = False
    rhythm: RhythmDrive | None = None
    common_lesion_seeds: bool = False

    def __post_init__(self) -> None:
        rungs = _coerce_tuple(self.rungs, "rungs", REWIRING_MODES)
        experiments = _coerce_tuple(self.experiments, "experiments", EXPERIMENTS)
        lesions = _coerce_tuple(self.lesions, "lesions")
        for name in ("n_draws", "n_seeds", "n_jobs"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < 1:
                raise ValueError(f"SweepConfig.{name} must be >= 1, got {val!r}")
            object.__setattr__(self, name, int(val))
        if self.lesion_mode not in _LESION_MODES:
            raise ValueError(f"SweepConfig.lesion_mode must be in {sorted(_LESION_MODES)}, got {self.lesion_mode!r}")
        if self.sim_cfg is not None and not isinstance(self.sim_cfg, SimConfig):
            raise TypeError(f"SweepConfig.sim_cfg must be SimConfig or None, got {type(self.sim_cfg).__name__}")
        if self.rhythm is not None and not isinstance(self.rhythm, RhythmDrive):
            raise TypeError(f"SweepConfig.rhythm must be RhythmDrive or None, got {type(self.rhythm).__name__}")
        object.__setattr__(self, "common_lesion_seeds", bool(self.common_lesion_seeds))

        frozen_masks: FrozenDict | None = None
        if self.lesion_masks is not None:
            if not isinstance(self.lesion_masks, Mapping):
                raise TypeError("SweepConfig.lesion_masks must be a Mapping[str, np.ndarray] or None")
            clean: dict[str, np.ndarray] = {}
            for k, mask in self.lesion_masks.items():
                arr = np.asarray(mask)
                if arr.dtype != np.bool_ or arr.ndim != 1:
                    raise ValueError(f"lesion_masks[{k!r}] must be 1D bool array, got {arr.dtype} {arr.shape}")
                ro = np.array(arr, dtype=np.bool_, copy=True)
                ro.setflags(write=False)
                clean[str(k)] = ro
            frozen_masks = FrozenDict(clean)
        if missing := [l for l in lesions if l != "intact" and (frozen_masks is None or l not in frozen_masks)]:
            raise ValueError(f"Missing lesion_masks entries for lesions: {missing}")

        object.__setattr__(self, "rungs", rungs)
        object.__setattr__(self, "experiments", experiments)
        object.__setattr__(self, "lesions", lesions)
        object.__setattr__(self, "base_seed", int(self.base_seed))
        object.__setattr__(self, "out_dir", Path(self.out_dir))
        object.__setattr__(self, "lesion_masks", frozen_masks)
        object.__setattr__(self, "rewire_kwargs", None if self.rewire_kwargs is None else FrozenDict(dict(self.rewire_kwargs)))
        object.__setattr__(self, "overwrite", bool(self.overwrite))


@dataclass(frozen=True)
class SweepJob:
    """Single deterministic sweep unit in the Cartesian job grid."""

    job_index: int
    rung: str
    draw_id: int
    experiment: str
    lesion: str
    seed_idx: int
    seed: int
    out_path: Path


def _job_count(cfg: SweepConfig) -> int:
    draws = sum(1 if rung == "standard" else cfg.n_draws for rung in cfg.rungs)
    return draws * len(cfg.experiments) * len(cfg.lesions) * cfg.n_seeds


def iter_jobs(cfg: SweepConfig, shard_id: int = 0, num_shards: int = 1, strategy: str = "stride") -> list[SweepJob]:
    """Enumerate the deterministic job grid for a Slurm shard.

    `stride` keeps `job_index % num_shards == shard_id`. `block` assigns contiguous index
    ranges, so each shard touches few wiring draws and rewires far less on large graphs.
    Seeds never depend on sharding. With `cfg.common_lesion_seeds` every lesion of a
    (wiring, task, replicate) reuses the intact seed, giving paired deficits.
    """
    if num_shards < 1 or not (0 <= shard_id < num_shards):
        raise ValueError(f"Require num_shards >= 1 and 0 <= shard_id < num_shards, got {shard_id}/{num_shards}")
    if strategy not in _SHARD_STRATEGIES:
        raise ValueError(f"Unknown shard strategy {strategy!r}; expected one of {sorted(_SHARD_STRATEGIES)}")
    total = _job_count(cfg)
    lo, hi = (shard_id * total) // num_shards, ((shard_id + 1) * total) // num_shards
    mine = (lambda i: i % num_shards == shard_id) if strategy == "stride" else (lambda i: lo <= i < hi)
    jobs, idx = [], 0
    for rung in cfg.rungs:
        for draw_id in (0,) if rung == "standard" else range(cfg.n_draws):
            for experiment in cfg.experiments:
                for lesion in cfg.lesions:
                    for seed_idx in range(cfg.n_seeds):
                        if mine(idx):
                            seed_lesion = "intact" if cfg.common_lesion_seeds else lesion
                            seed = _derive_seed(cfg.base_seed, rung, draw_id, experiment, seed_lesion, seed_idx)
                            out_path = cfg.out_dir / rung / f"draw_{draw_id:04d}" / experiment / lesion / f"seed_{seed_idx:04d}.npz"
                            jobs.append(SweepJob(idx, rung, draw_id, experiment, lesion, seed_idx, seed, out_path))
                        idx += 1
    logger.debug("iter_jobs: shard=%d/%d selected=%d total=%d", shard_id, num_shards, len(jobs), idx)
    return jobs


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=lambda o: o.item() if isinstance(o, np.generic) else repr(o))


def connectome_meta_digest(conn: Connectome) -> str:
    h = hashlib.sha256()
    for name, arr in (("regions", conn.regions), ("cell_types", conn.cell_types), ("sides", conn.sides), ("coords", conn.coords)):
        h.update(name.encode("ascii"))
        if arr is None:
            h.update(b"\x00none\x00")
        else:
            a = np.ascontiguousarray(arr)
            h.update(f"|{a.shape}|{a.dtype}|".encode("ascii"))
            h.update(a.tobytes())
    return h.hexdigest()


def _sweep_provenance(cfg: SweepConfig, base_fp: str, meta_digest: str,
                      specs: Mapping[str, ExperimentSpec]) -> dict[str, str]:
    """Identify the full design across shards, independent of execution settings."""
    design = {
        "base": base_fp, "metadata": meta_digest, "base_seed": cfg.base_seed,
        "rungs": cfg.rungs, "n_draws": cfg.n_draws, "n_seeds": cfg.n_seeds,
        "experiments": [asdict(specs[name]) for name in cfg.experiments],
        "sim": asdict(cfg.sim_cfg or DEFAULT_SIM_CFG),
        "rewire": dict(cfg.rewire_kwargs or {}), "lesion_mode": cfg.lesion_mode,
        "lesions": cfg.lesions,
        "masks": {name: hashlib.sha256(cfg.lesion_masks[name].tobytes()).hexdigest()
                  for name in cfg.lesions if name != "intact"},
    }
    design["sim_kernel"] = SIM_KERNEL  # Event-driven input; older archives are refused, not mixed.
    if cfg.rhythm is not None:  # Optional keys keep digests of earlier designs unchanged.
        design["rhythm"] = asdict(cfg.rhythm)
    if cfg.common_lesion_seeds:
        design["common_lesion_seeds"] = True
    if any(r in _SWAP_RUNGS for r in cfg.rungs):  # Vectorized swap sampler draws a different (equally valid) chain.
        design["swap_sampler"] = 2
    digest = hashlib.sha256(_canonical_json(design).encode()).hexdigest()
    logger.info("Sweep digest=%s neuron metadata=%s", digest[:12], meta_digest[:12])
    return {"sweep_digest": digest, "connectome_meta_digest": meta_digest}


def _job_input_digest(
    base_fp: str,
    meta_digest: str,
    sim_cfg: SimConfig | None,
    spec: ExperimentSpec,
    lesion_mode: str,
    lesion_mask: np.ndarray | None,
    rung: str,
    draw_id: int,
    job_seed: int,
    base_seed: int,
    rewire_kw: Mapping[str, Any],
    rhythm: RhythmDrive | None = None,
) -> str:
    """Compute a deterministic SHA-256 digest over all result-changing inputs for one job."""
    h = hashlib.sha256()
    h.update(f"{base_fp}|{meta_digest}|".encode("ascii"))
    h.update(_canonical_json(asdict(sim_cfg or DEFAULT_SIM_CFG)).encode("utf-8"))
    h.update(b"|")
    h.update(_canonical_json(asdict(spec)).encode("utf-8"))
    h.update(f"|{lesion_mode}|".encode("utf-8"))
    h.update(b"intact" if lesion_mask is None else b"mask:" + np.ascontiguousarray(lesion_mask).tobytes())
    h.update(f"|{rung}|{int(draw_id)}|{int(job_seed)}|{int(base_seed)}|".encode("utf-8"))
    h.update(_canonical_json(sorted(rewire_kw.items())).encode("utf-8"))
    if rhythm is not None:
        h.update(b"|rhythm|" + _canonical_json(asdict(rhythm)).encode("utf-8"))
    return h.hexdigest()


def _build_record(
    job: SweepJob, skipped: bool, base_fp: str, wired_fp: str, lesioned_fp: str,
    rh_passed: bool, rh_evaluated: bool, job_input_digest: str,
) -> dict[str, Any]:
    return {
        "job_index": job.job_index, "rung": job.rung, "draw_id": job.draw_id, "experiment": job.experiment,
        "lesion": job.lesion, "seed_idx": job.seed_idx, "seed": job.seed, "out_path": str(job.out_path),
        "skipped": skipped, "base_fingerprint": base_fp, "wired_fingerprint": wired_fp,
        "lesioned_fingerprint": lesioned_fp, "rush_hour_passed": rh_passed, "rush_hour_evaluated": rh_evaluated,
        "job_input_digest": job_input_digest,
    }


def _job_spec_dict(job: SweepJob, lesion_mode: str) -> dict[str, Any]:
    return {"rung": job.rung, "draw_id": job.draw_id, "experiment": job.experiment, "lesion": job.lesion, "seed_idx": job.seed_idx, "seed": job.seed, "lesion_mode": lesion_mode}


def _load_cached_job(job: SweepJob, base_fp: str, lesion_mode: str, job_input_digest: str,
                     provenance: dict[str, str]) -> dict[str, Any] | None:
    if not job.out_path.is_file():
        return None
    with np.load(job.out_path, allow_pickle=False) as data:
        cached_fp = str(data["base_fingerprint"].item())
        if cached_fp != base_fp:
            raise ValueError(f"Stale cache fingerprint mismatch at {job.out_path}: cached={cached_fp[:12]} != current={base_fp[:12]}")
        if "job_spec" in data and json.loads(str(data["job_spec"].item())) != _job_spec_dict(job, lesion_mode):
            raise ValueError(f"Stale cache job input mismatch (job_spec) at {job.out_path}")
        cached_digest = str(data["job_input_digest"].item()) if "job_input_digest" in data else None
        if cached_digest != job_input_digest:
            raise ValueError(
                f"Stale cache job input mismatch at {job.out_path}: "
                f"cached={str(cached_digest)[:12]} != current={job_input_digest[:12]}"
            )
        if any(key not in data.files or data[key].item() != value for key, value in provenance.items()):
            raise ValueError(f"Stale cache job input mismatch (sweep provenance) at {job.out_path}. "
                             "Rerun the full sweep in a fresh directory.")
        logger.debug("resume skip job_index=%d path=%s", job.job_index, job.out_path)
        return _build_record(
            job, True, cached_fp, str(data["wired_fingerprint"].item()), str(data["lesioned_fingerprint"].item()),
            bool(data["rush_hour_passed"].item()), bool(data["rush_hour_evaluated"].item()), cached_digest,
        )


def _write_npz_atomic(out_path: Path, payload: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=out_path.parent, prefix=f".{out_path.stem}.", suffix=".tmp.npz", delete=False) as tmp:
            tmp_path = tmp.name
            np.savez_compressed(tmp, **payload)
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _execute_job(task: tuple) -> dict[str, Any]:
    """Top-level picklable worker executing `rewire -> apply_lesion -> run_experiment` and atomic write."""
    (wired_conn, wired_fp, job, spec, sim_cfg, lesion_mask, lesion_mode, baseline, base_fp, precomputed,
     job_input_digest, provenance, rhythm) = task
    if precomputed is not None:
        res, lesioned_fp = precomputed, wired_fp
    else:
        if EXPERIMENTS.get(spec.name) != spec:
            register_experiment(spec)
        sim_conn = apply_lesion(wired_conn, lesion_mask, mode=lesion_mode) if lesion_mask is not None else wired_conn
        lesioned_fp = wiring_fingerprint(sim_conn) if lesion_mask is not None else wired_fp
        res = run_experiment(sim_conn, job.experiment, seed=job.seed, sim_cfg=sim_cfg, baseline=baseline,
                             rhythm_drive=rhythm)
    rh = res.stimulus.meta.get("rush_hour", {})
    rh_passed, rh_evaluated = bool(rh.get("passed", False)), bool(rh.get("evaluated", False))
    meta = {
        **provenance,
        "job_index": job.job_index, **_job_spec_dict(job, lesion_mode),
        "base_fingerprint": base_fp, "wired_fingerprint": wired_fp, "lesioned_fingerprint": lesioned_fp,
        "job_input_digest": job_input_digest,
        "rush_hour_passed": rh_passed, "rush_hour_evaluated": rh_evaluated,
        "readout_delta_hz": float(res.stimulus.meta.get("readout_delta_hz", 0.0)),
    }
    _write_npz_atomic(job.out_path, {
        **provenance,
        "delta_rates_hz": np.asarray(res.delta_rates_hz, dtype=np.float32),
        "stim_rates_hz": np.asarray(res.stimulus.rates_hz, dtype=np.float32),
        "blank_rates_hz": np.asarray(res.blank.rates_hz, dtype=np.float32),
        "base_fingerprint": np.asarray(base_fp, dtype=np.str_),
        "wired_fingerprint": np.asarray(wired_fp, dtype=np.str_),
        "lesioned_fingerprint": np.asarray(lesioned_fp, dtype=np.str_),
        "job_input_digest": np.asarray(job_input_digest, dtype=np.str_),
        "rush_hour_passed": np.asarray(rh_passed, dtype=np.bool_),
        "rush_hour_evaluated": np.asarray(rh_evaluated, dtype=np.bool_),
        "job_spec": np.asarray(json.dumps(_job_spec_dict(job, lesion_mode), sort_keys=True), dtype=np.str_),
        "meta_json": np.asarray(json.dumps(meta, sort_keys=True), dtype=np.str_),
    })
    return _build_record(job, False, base_fp, wired_fp, lesioned_fp, rh_passed, rh_evaluated, job_input_digest)


def _run_baseline(task: tuple) -> PairedSimResult:
    """Picklable worker for one intact standard baseline pair."""
    std_conn, experiment, seed, sim_cfg, rhythm, spec = task
    if EXPERIMENTS.get(spec.name) != spec:
        register_experiment(spec)
    return run_experiment(std_conn, experiment, seed=seed, sim_cfg=sim_cfg, rhythm_drive=rhythm)


def _rewire_draw(task: tuple) -> tuple[Connectome, str]:
    """Picklable worker: one constrained rewire plus its fingerprint (dominant cost on large graphs)."""
    source, rung, seed, rewire_kw = task
    wired = rewire(source, rung, seed=seed, **rewire_kw)
    return wired, wiring_fingerprint(wired)


class _InlineExecutor:
    """Serial stand-in for ProcessPoolExecutor that returns already-completed futures."""

    def submit(self, fn: Any, *args: Any) -> Future:
        fut: Future = Future()
        try:
            fut.set_result(fn(*args))
        except BaseException as exc:  # Surface the error where the result is read, as a pool would.
            fut.set_exception(exc)
        return fut


def run_sweep(conn: Connectome, cfg: SweepConfig, shard_id: int = 0, num_shards: int = 1,
              shard_strategy: str = "stride") -> list[dict[str, Any]]:
    """Run or resume a sharded 10^x wiring sweep (`rewire -> apply_lesion -> run_experiment`)."""
    t0 = time.perf_counter()
    jobs = iter_jobs(cfg, shard_id=shard_id, num_shards=num_shards, strategy=shard_strategy)
    rewire_kw = dict(cfg.rewire_kwargs) if cfg.rewire_kwargs else {}
    if "rung5_spatial_swap" in cfg.rungs and rewire_kw.get("radius") is None:
        raise ValueError("rung5_spatial_swap requires an explicit 'radius' in SweepConfig.rewire_kwargs")
    n_neurons = len(conn.neuron_ids)
    for lesion in cfg.lesions:
        if lesion != "intact" and len(cfg.lesion_masks[lesion]) != n_neurons:
            raise ValueError(f"lesion_masks[{lesion!r}] length {len(cfg.lesion_masks[lesion])} != N={n_neurons}")

    base_fp = wiring_fingerprint(conn)
    meta_digest = connectome_meta_digest(conn)
    specs = {exp: EXPERIMENTS[exp] for exp in cfg.experiments}
    provenance = _sweep_provenance(cfg, base_fp, meta_digest, specs)
    records: list[dict[str, Any] | None] = [None] * len(jobs)
    pending: list[tuple[int, SweepJob, str]] = []
    for pos, job in enumerate(jobs):
        mask = None if job.lesion == "intact" else cfg.lesion_masks[job.lesion]
        digest = _job_input_digest(
            base_fp, meta_digest, cfg.sim_cfg, specs[job.experiment], cfg.lesion_mode,
            mask, job.rung, job.draw_id, job.seed, cfg.base_seed, rewire_kw, cfg.rhythm,
        )
        if not cfg.overwrite and (cached := _load_cached_job(job, base_fp, cfg.lesion_mode, digest, provenance)) is not None:
            records[pos] = cached
        else:
            pending.append((pos, job, digest))

    logger.info("run_sweep start shard=%d/%d jobs=%d pending=%d cached=%d n_jobs=%d fp=%s", shard_id, num_shards, len(jobs), len(pending), len(jobs) - len(pending), cfg.n_jobs, base_fp[:12])
    if pending:
        std_conn = rewire(conn, "standard", seed=cfg.base_seed)
        std_fp = wiring_fingerprint(std_conn)
        keys = sorted({(job.experiment, job.seed_idx) for _, job, _ in pending})
        by_rung_draw: dict[str, dict[int, list[tuple[int, SweepJob, str]]]] = {}
        for item in pending:
            by_rung_draw.setdefault(item[1].rung, {}).setdefault(item[1].draw_id, []).append(item)

        max_batch = max(len(keys), *(len(items) for draw_map in by_rung_draw.values() for items in draw_map.values()))
        use_pool = cfg.n_jobs > 1 and (len(pending) > 1 or len(keys) > 1)
        with ExitStack() as stack:
            n_workers = min(cfg.n_jobs, max(len(pending), len(keys)))
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=n_workers)) if use_pool else _InlineExecutor()
            # Intact baselines and each rung's Besag-Clifford hub are independent; start them together.
            b_futs = [pool.submit(_run_baseline, (std_conn, exp, _derive_seed(cfg.base_seed, "standard", 0, exp, "intact", s_idx),
                                                  cfg.sim_cfg, cfg.rhythm, specs[exp])) for exp, s_idx in keys]
            draw_seeds: dict[str, list[int]] = {}
            hub_futs: dict[str, Future] = {}
            for rung in sorted(r for r in by_rung_draw if r != "standard"):
                r_rng = np.random.default_rng(_derive_seed(cfg.base_seed, rung, 0, "__draws__", "__intact__", 0))
                hub_seed = int(r_rng.integers(0, 2**31 - 1))
                draw_seeds[rung] = r_rng.integers(0, 2**31 - 1, size=cfg.n_draws).tolist()
                hub_futs[rung] = pool.submit(_rewire_draw, (conn, rung, hub_seed, rewire_kw))
            baselines: dict[tuple[str, int], PairedSimResult] = {k: f.result() for k, f in zip(keys, b_futs)}
            hubs = {rung: f.result()[0] for rung, f in hub_futs.items()}
            del b_futs, hub_futs

            inflight: dict[Future, int] = {}

            def _collect(limit: int) -> None:
                # Throttle so at most `limit` simulations are queued; bounds memory held by queued tasks.
                while len(inflight) > limit:
                    done, _ = wait(inflight, return_when=FIRST_COMPLETED)
                    for fut in done:
                        records[inflight.pop(fut)] = fut.result()

            def _submit_batch(wired_conn: Connectome, wired_fp: str, batch: list[tuple[int, SweepJob, str]]) -> None:
                for pos, job, digest in batch:
                    mask = None if job.lesion == "intact" else cfg.lesion_masks[job.lesion]
                    is_std_intact = job.rung == "standard" and job.lesion == "intact"
                    base = None if is_std_intact else baselines[(job.experiment, job.seed_idx)]
                    pre = baselines[(job.experiment, job.seed_idx)] if is_std_intact else None
                    inflight[pool.submit(_execute_job, (wired_conn, wired_fp, job, specs[job.experiment], cfg.sim_cfg,
                                                        mask, cfg.lesion_mode, base, base_fp, pre, digest,
                                                        provenance, cfg.rhythm))] = pos

            for draw_id in sorted(by_rung_draw.get("standard", {})):
                _submit_batch(std_conn, std_fp, by_rung_draw["standard"][draw_id])
            del std_conn

            # Rewire upcoming draws on workers while earlier draws simulate. A MaleCNS rung 3-5 rewire
            # (84-160 s) can be a fifth of a draw's work now that one simulation takes ~15 s, so keep
            # about a quarter of the workers rewiring ahead; the order never changes any result.
            units = deque((rung, draw_id) for rung in sorted(hubs) for draw_id in sorted(by_rung_draw[rung]))
            lookahead = 1 if not use_pool else math.ceil(n_workers / max(1, max_batch)) + 2 + n_workers // 4
            ahead: deque[tuple[str, int, Future]] = deque()
            while units or ahead:
                while units and len(ahead) < lookahead:
                    rung, draw_id = units.popleft()
                    ahead.append((rung, draw_id, pool.submit(
                        _rewire_draw, (hubs[rung], rung, int(draw_seeds[rung][draw_id]), rewire_kw))))
                rung, draw_id, fut = ahead.popleft()
                wired_conn, wired_fp = fut.result()
                _submit_batch(wired_conn, wired_fp, by_rung_draw[rung][draw_id])
                del wired_conn, fut
                _collect(n_workers if use_pool else 0)
            del hubs
            _collect(0)

    final = [r for r in records if r is not None]
    n_skip = sum(1 for r in final if r["skipped"])
    n_rh = sum(1 for r in final if r["rush_hour_passed"])
    if n_rh < len(final):
        logger.warning("run_sweep rush_hour_check failures: %d/%d jobs failed", len(final) - n_rh, len(final))
    logger.info("run_sweep done shard=%d/%d total=%d completed=%d skipped=%d rush_hour_passed=%d/%d elapsed_s=%.2f", shard_id, num_shards, len(final), len(final) - n_skip, n_skip, n_rh, len(final), time.perf_counter() - t0)
    return final
