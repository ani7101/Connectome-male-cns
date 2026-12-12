"""Layer 4D. Lesion double dissociation on whole wirings (proposal 2x2 and 2x2x2 designs).

Lesion A (mushroom body gamma Kenyon cells) and lesion B (visual threat) are applied after rewiring. Each has
a size-, region- and degree-matched random control. For tasks X (reward) and Y (threat)
the specific deficit is d'(L, T) = d(L, T) - d(L_ctrl, T), where d is the paired intact
minus lesioned readout response. The double dissociation index of one graph is

    DDI = [d'(A, X) - d'(A, Y)] + [d'(B, Y) - d'(B, X)],

positive when each lesion selectively impairs its own task. Enhancing the other task also
raises the DDI, so a crossover uses the classical criterion: d'(A, X) > 0 and d'(B, Y) > 0
(each lesion impairs its own task) and both brackets positive. Readouts must exclude every
lesioned cell, otherwise a lesion can switch off the cells it is scored on. One DDI per whole graph feeds the same conditional
rank test as the wiring null, so original-versus-shuffled forms the third factor.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import product
import logging

import numpy as np
import pandas as pd

from connectome.aggregate import aggregate_trials
from connectome.data import select_population
from connectome.types import Connectome
from connectome.wiring import make_matched_random_mask

logger = logging.getLogger(__name__)
DEFAULT_LESIONS: dict[str, str] = {
    "A": r"^KCg(?:-|$)",         # mushroom body gamma Kenyon cells, upstream of MBON readouts (reward)
    "B": r"^LPLC2$|^LC4$",       # visual looming projection neurons (threat)
}
CTRL = "_ctrl"
_KEYS = ["rung", "draw_id", "experiment", "seed_idx"]


def build_lesion_masks(conn: Connectome, selectors: Mapping[str, str] | None = None, *,
                       controls: bool = True, combined: bool = False, seed: int = 0,
                       protect: np.ndarray | None = None, return_info: bool = False):
    """Return named lesion masks, optional matched controls `<name>_ctrl` and `AB` union.

    Controls never draw from `protect` (pass the union of readout cells) or from any lesion target.
    """
    selectors = dict(DEFAULT_LESIONS if selectors is None else selectors)
    matches = {}
    masks: dict[str, np.ndarray] = {}
    for i, (name, pattern) in enumerate(selectors.items()):
        if name == "intact" or name.endswith(CTRL):
            raise ValueError(f"Reserved lesion label {name!r}")
        mask = select_population(conn, pattern)
        if not mask.any():
            raise ValueError(f"Lesion {name!r} matched no neurons for {pattern!r}")
        masks[name] = mask
    targets = np.logical_or.reduce(list(masks.values()))
    blocked = targets if protect is None else targets | np.asarray(protect, dtype=bool)
    for i, (name, mask) in enumerate(list(masks.items())):
        if controls:
            ctrl, info = make_matched_random_mask(conn, mask, seed=seed + 7919 * (i + 1), return_info=True,
                                                  exclude=blocked & ~mask)
            matches[name] = info
            masks[name + CTRL] = ctrl
            logger.info("Lesion %s: %d cells, matched control info=%s", name, int(mask.sum()), info)
    if combined:
        if not {"A", "B"} <= set(masks):
            raise ValueError("Combined lesion needs labels A and B")
        masks["AB"] = masks["A"] | masks["B"]
    return (masks, matches) if return_info else masks


def lesion_free_readouts(conn: Connectome, readouts: Mapping[str, str],
                         masks: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Readout masks minus every lesioned or control cell, identical across all conditions."""
    lesioned = np.logical_or.reduce([np.asarray(m, dtype=bool) for m in masks.values()]) if masks else False
    out = {}
    for task, pattern in readouts.items():
        mask = select_population(conn, pattern) & ~lesioned
        if not mask.any():
            raise ValueError(f"Readout of {task!r} lies entirely inside the lesions; choose disjoint cells")
        out[task] = mask
        logger.info("Readout %s: %d lesion-free cells", task, int(mask.sum()))
    return out


def lesion_deficits(trials: pd.DataFrame, value: str = "delta_rates_hz") -> pd.DataFrame:
    """Pair every lesion with its intact job on the task's own readout: deficit = intact - lesion."""
    native = trials.loc[trials.roi == trials.experiment, _KEYS + ["lesion", "valid", value]]
    intact = native.loc[native.lesion == "intact"].drop(columns="lesion")
    lesioned = native.loc[native.lesion != "intact"]
    out = lesioned.merge(intact, on=_KEYS, suffixes=("", "_intact"), validate="many_to_one")
    out["deficit"] = out[f"{value}_intact"] - out[value]
    out["valid"] = out.valid & out.valid_intact
    return out[_KEYS + ["lesion", "valid", f"{value}_intact", value, "deficit"]].reset_index(drop=True)


def _specific(frame: pd.DataFrame, lesion: str, task: str) -> pd.Series:
    """Per-(graph, seed) control-subtracted deficit for one lesion and task."""
    idx = ["rung", "draw_id", "seed_idx"]
    pick = lambda name: frame.loc[(frame.lesion == name) & (frame.experiment == task)].set_index(idx)
    own = pick(lesion)
    d, ok = own.deficit, own.valid
    if (lesion + CTRL) in set(frame.lesion):
        ctrl = pick(lesion + CTRL).reindex(own.index)
        d, ok = d - ctrl.deficit, ok & ctrl.valid.fillna(False).astype(bool)
    return d.where(ok)


def dissociation_index(deficits: pd.DataFrame, task_x: str = "vinegar", task_y: str = "looming_threat",
                       lesion_a: str = "A", lesion_b: str = "B") -> dict[str, pd.DataFrame]:
    """Per-seed and per-graph DDI with crossover flags. Missing or failed jobs give NaN/invalid."""
    parts = {f"{l}_{t}": _specific(deficits, l, t)
             for l, t in product((lesion_a, lesion_b), (task_x, task_y))}
    seeds = pd.DataFrame(parts)
    a_sel = seeds[f"{lesion_a}_{task_x}"] - seeds[f"{lesion_a}_{task_y}"]
    b_sel = seeds[f"{lesion_b}_{task_y}"] - seeds[f"{lesion_b}_{task_x}"]
    seeds = seeds.assign(a_selectivity=a_sel, b_selectivity=b_sel, ddi=a_sel + b_sel).reset_index()
    graph = seeds.groupby(["rung", "draw_id"]).agg(
        ddi=("ddi", "mean"), a_selectivity=("a_selectivity", "mean"), b_selectivity=("b_selectivity", "mean"),
        **{name: (name, "mean") for name in parts}, n_seeds=("ddi", "size"), n_valid=("ddi", "count"))
    graph["valid"] = graph.n_valid == graph.n_seeds
    graph["crossover"] = (graph.valid & (graph[f"{lesion_a}_{task_x}"] > 0) & (graph[f"{lesion_b}_{task_y}"] > 0)
                          & (graph.a_selectivity > 0) & (graph.b_selectivity > 0))
    logger.info("DDI graphs=%d valid=%d crossover=%d", len(graph), int(graph.valid.sum()), int(graph.crossover.sum()))
    return {"per_seed": seeds, "per_graph": graph}


def sign_flip_test(values, n_perm: int = 10000, seed: int = 0) -> dict[str, float]:
    """One-sided paired test that the mean is positive. Exact enumeration up to 16 values."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0, "mean": float("nan"), "p": float("nan")}
    obs = x.mean()
    if x.size <= 16:
        signs = np.array(list(product((1.0, -1.0), repeat=x.size)))
        null = (signs * x).mean(axis=1)
        p = float(np.mean(null >= obs - 1e-12))
    else:
        rng = np.random.default_rng(seed)
        null = (rng.choice((1.0, -1.0), size=(n_perm, x.size)) * x).mean(axis=1)
        p = float((1 + np.count_nonzero(null >= obs - 1e-12)) / (n_perm + 1))
    return {"n": int(x.size), "mean": float(obs), "p": p}


def factorial_table(deficits: pd.DataFrame, tasks: tuple[str, str], lesions: tuple[str, str]) -> pd.DataFrame:
    """2x2x2 summary: wiring (original or each shuffled rung) x lesion x task, deficits in Hz.

    Original uses seeds as replicates; shuffled rungs average seeds within each draw first.
    """
    rows = []
    good = deficits.loc[deficits.valid]
    for (rung, lesion, task), grp in good.groupby(["rung", "lesion", "experiment"]):
        if lesion not in lesions or task not in tasks:
            continue
        vals = grp.deficit if rung == "standard" else grp.groupby("draw_id").deficit.mean()
        stats = aggregate_trials(vals)
        rows.append({"wiring": "original" if rung == "standard" else "shuffled", "rung": rung,
                     "lesion": lesion, "task": task, "n": stats["n"], "mean_deficit_hz": stats["mean"],
                     "ci_low": stats["ci_low"], "ci_high": stats["ci_high"]})
    return pd.DataFrame(rows)
