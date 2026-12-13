"""Layer 4B. Reduce sharded paired sweep archives to population summaries."""

import json
import logging
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from connectome.aggregate import aggregate_trials
from connectome.data import select_population
from connectome.runner import connectome_meta_digest
from connectome.sim import region_index, rush_hour_check_rates
from connectome.types import Connectome
from connectome.wiring import wiring_fingerprint

logger = logging.getLogger(__name__)
_GROUP = ["rung", "experiment", "lesion_mode", "roi"]
_PAIR = _GROUP + ["draw_id", "seed_idx"]
_STATS = ["n", "mean", "sd", "sem", "median", "iqr", "ci_low", "ci_high", "cv"]


def _populations(conn, roi_map):
    n = len(conn.neuron_ids)
    masks = {"whole_brain": np.ones(n, dtype=bool)}
    for name, selector in {"gamma_kc": r"^KCg(?:-|$)", **roi_map}.items():
        if name == "whole_brain":
            raise ValueError("whole_brain is reserved")
        mask = select_population(conn, selector) if isinstance(selector, str) else np.asarray(selector)
        if mask.shape != (n,) or mask.dtype != np.bool_:
            raise ValueError(f"Expected a boolean mask of length {n} for {name}")
        if not mask.any():
            if name in roi_map:
                raise ValueError(f"Empty population {name}")
            logger.warning("No gamma KC cells in this connectome")
            continue
        masks[name] = mask
    if not n:
        raise ValueError("Empty connectome")
    return masks


def _native_rates(root):
    """Stimulus and blank rates of each native intact archive, keyed by (task, replicate)."""
    out = {}
    for path in sorted(Path(root).glob("standard/draw_*/*/intact/seed_*.npz")):
        with np.load(path, allow_pickle=False) as z:
            job = json.loads(z["job_spec"].item())
            out[(job["experiment"], job["seed_idx"])] = (np.asarray(z["stim_rates_hz"]), np.asarray(z["blank_rates_hz"]))
    return out


def _guard(job, z, native, index, min_region_cells):
    """Re-evaluate the activity guard on archived rates, as `experiments._run_rush_hour_guard` does."""
    stim, blank = np.asarray(z["stim_rates_hz"]), np.asarray(z["blank_rates_hz"])
    if job["rung"] == "standard" and job["lesion"] == "intact":  # Native intact runs check stimulus against blank.
        return rush_hour_check_rates(stim, blank, index, min_region_cells=min_region_cells)["passed"]
    if (key := (job["experiment"], job["seed_idx"])) not in native:
        raise ValueError(f"Missing native intact archive for {key}; cannot re-evaluate the guard")
    base_stim, base_blank = native[key]
    return bool(rush_hour_check_rates(stim, base_stim, index, min_region_cells=min_region_cells)["passed"]
                and rush_hour_check_rates(blank, base_blank, index, min_region_cells=min_region_cells)["passed"])


def iter_archives(root, conn, min_region_cells=None):
    """Yield `(job, wired_fingerprint, valid, delta_rates_hz)` per verified sweep archive.

    Checks base fingerprint, neuron metadata, a single sweep digest and consistent wirings.
    `valid` is the archived guard flag. With `min_region_cells`, the guard is re-evaluated
    from the archived stimulus and blank rates, skipping regions with fewer cells.
    """
    native = index = None
    if min_region_cells is not None:
        native, index = _native_rates(root), region_index(conn.regions)
    fp = wiring_fingerprint(conn)
    metadata = connectome_meta_digest(conn)
    sweep, wirings = None, {}
    for path in sorted(Path(root).glob("*/draw_*/*/*/seed_*.npz")):
        with np.load(path, allow_pickle=False) as z:
            job = json.loads(z["job_spec"].item())
            if z["base_fingerprint"].item() != fp:
                raise ValueError(f"Base fingerprint mismatch at {path}")
            if not {"sweep_digest", "connectome_meta_digest"}.issubset(z.files):
                raise ValueError(f"Missing sweep provenance at {path}. Rerun in a fresh directory.")
            if z["connectome_meta_digest"].item() != metadata:
                raise ValueError(f"Connectome metadata mismatch at {path}")
            digest = z["sweep_digest"].item()
            if not digest or (sweep is not None and sweep != digest):
                raise ValueError(f"Mixed sweep configurations at {path}. Rerun in a fresh directory.")
            sweep = digest
            key = job["rung"], job["draw_id"]
            wired = z["wired_fingerprint"].item()
            if wirings.setdefault(key, wired) != wired:
                raise ValueError(f"Inconsistent wiring for {key}")
            valid = bool(z["rush_hour_evaluated"].item() and z["rush_hour_passed"].item())
            if native is not None:
                valid = bool(z["rush_hour_evaluated"].item()) and _guard(job, z, native, index, min_region_cells)
            delta = z["delta_rates_hz"]
            if delta.shape != conn.neuron_ids.shape or not np.isfinite(delta).all():
                raise ValueError(f"Invalid delta_rates_hz at {path}")
            yield job, wired, valid, np.asarray(delta)


def _read_trials(root, conn, masks, min_region_cells=None):
    fp = wiring_fingerprint(conn)
    rows, wirings = [], set()
    indices = {name: np.flatnonzero(mask) for name, mask in masks.items()}
    for job, wired, valid, delta in iter_archives(root, conn, min_region_cells):
        wirings.add((job["rung"], job["draw_id"]))
        for name, idx in indices.items():
            rows.append({**job, "roi": name, "n_cells": int(idx.size),
                         "wired_fingerprint": wired, "valid": valid,
                         "delta_rates_hz": float(delta[idx].mean(dtype=np.float64))})
    if not rows:
        raise FileNotFoundError(f"No completed sweep jobs in {root}")
    trials = pd.DataFrame(rows)
    if trials.duplicated(_PAIR + ["lesion"]).any():
        raise ValueError("Duplicate sweep job")
    logger.info("Loaded %d jobs, %d populations, %d wirings, base=%s",
                len(rows) // len(masks), len(masks), len(wirings), fp[:12])
    return trials


def _summary(frame, value):
    keys = _GROUP + ["lesion"]
    rows = []
    for key, group in frame.groupby(keys, observed=True):
        # Native wiring has only one draw. For surrogates weight each draw equally.
        values = group[value] if key[0] == "standard" else group.groupby("draw_id")[value].mean()
        stats = aggregate_trials(values)
        rows.append((*key, len(group), *(stats[name] for name in _STATS)))
    return pd.DataFrame(rows, columns=keys + ["n_trials"] + _STATS)


def summarize_results(
    run_dir: str | Path, conn: Connectome,
    roi_map: Mapping[str, str | np.ndarray] | None = None,
    *, interactions: Mapping[str, tuple[str, str]] | None = None, min_region_cells: int | None = None,
) -> dict[str, pd.DataFrame]:
    """Summarize delta Hz for whole brain, gamma KC and additional regex or mask ROIs.

    Trials retain failed guards for audit. Only passing jobs enter summaries.
    Deficits pair intact and lesion by wiring and replicate index (the runner
    assigns different RNG seeds per lesion). Interactions map a combined label
    to two constituents, default AB -> (A, B), and use complete deficit triples.
    Summary n counts seeds for standard and draw means for shuffled rungs.
    """
    trials = _read_trials(Path(run_dir), conn, _populations(conn, roi_map or {}), min_region_cells)
    good = trials.loc[trials.valid]
    intact = good.loc[good.lesion == "intact", _PAIR + ["delta_rates_hz"]]
    lesions = good.loc[good.lesion != "intact"]
    paired = lesions.merge(intact, on=_PAIR, suffixes=("", "_intact"), validate="many_to_one")
    paired["deficit_hz"] = paired.delta_rates_hz_intact - paired.delta_rates_hz
    if len(paired) < len(lesions):
        logger.warning("Excluded %d lesion rows lacking valid intact partners", len(lesions) - len(paired))
    wide = paired.pivot(index=_PAIR, columns="lesion", values="deficit_hz")
    contrasts = []
    for combined, (a, b) in ({"AB": ("A", "B")} if interactions is None else interactions).items():
        if len({combined, a, b}) != 3:
            raise ValueError("Interaction requires three distinct lesion labels")
        if {combined, a, b} <= set(wide):
            effect = (wide[combined] - wide[a] - wide[b]).dropna()
            contrasts.append(effect.rename("interaction_hz").reset_index().assign(lesion=combined))
    effects = pd.concat(contrasts) if contrasts else pd.DataFrame(columns=_PAIR + ["lesion", "interaction_hz"])
    logger.info("Population rows=%d excluded=%d deficits=%d interactions=%d",
                len(trials), len(trials) - len(good), len(paired), len(effects))
    return {
        "trials": trials,
        "activations": _summary(good, "delta_rates_hz"),
        "deficits": _summary(paired, "deficit_hz"),
        "interactions": _summary(effects, "interaction_hz"),
    }


def wiring_scores(trials, cfg):
    """Return one equal-task score and joint guard per complete intact draw.

    Expects a population named for each task, populated from the experiment's
    registered readout. Require the exact intended grid, even for split sweeps.
    """
    selected = trials.loc[(trials.lesion == "intact") & (trials.experiment == trials.roi)]
    columns = ["rung", "draw_id", "experiment", "seed_idx"]
    index = pd.MultiIndex.from_tuples([
        (mode, draw, task, seed)
        for mode in cfg.rungs for draw in range(1 if mode == "standard" else cfg.n_draws)
        for task in cfg.experiments for seed in range(cfg.n_seeds)
    ], names=columns)
    ordered = selected.set_index(columns).sort_index()
    if not ordered.index.equals(index.sort_values()) or not ordered.lesion_mode.eq(cfg.lesion_mode).all():
        raise ValueError("Expected the complete intact readout grid for this sweep")
    scores = ordered.groupby(level=["rung", "draw_id"]).agg(
        score=("delta_rates_hz", "mean"), valid=("valid", "all"),
        wiring=("wired_fingerprint", "first"))
    native = scores.loc[("standard", 0)]
    if not native.valid:
        raise ValueError("Native activity guard failed")
    logger.info("Wiring scores native=%g draws=%d valid=%d", native.score, len(scores), scores.valid.sum())
    return scores
