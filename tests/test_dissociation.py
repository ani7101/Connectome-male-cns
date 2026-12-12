"""Unit tests for src/connectome/dissociation.py (Layer 4D)."""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from connectome.data import make_synthetic_connectome, select_population
from connectome.dissociation import (DEFAULT_LESIONS, build_lesion_masks, dissociation_index, factorial_table,
                                     lesion_deficits, sign_flip_test)


def test_layer4d_imports_stay_below_layer5():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "src/connectome/dissociation.py").read_text())
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not {"connectome.hypothesis", "connectome.rl"} & mods
    assert not any("reference" in m for m in mods)


def test_masks_with_matched_disjoint_controls_and_union():
    conn = make_synthetic_connectome(150, seed=0)
    masks = build_lesion_masks(conn, combined=True, seed=3)
    assert set(masks) == {"A", "A_ctrl", "B", "B_ctrl", "AB"}
    for name in ("A", "B"):
        assert np.array_equal(masks[name], select_population(conn, DEFAULT_LESIONS[name]))
        assert masks[name + "_ctrl"].sum() == masks[name].sum()
        assert not (masks[name + "_ctrl"] & masks[name]).any()
    assert np.array_equal(masks["AB"], masks["A"] | masks["B"])
    with pytest.raises(ValueError):
        build_lesion_masks(conn, {"A": r"^does_not_exist$"})
    with pytest.raises(ValueError):
        build_lesion_masks(conn, {"intact": r"^LPLC2$"})


def _trials(effects, seeds=(0, 1), valid=True, rungs=(("standard", 0),)):
    """Readout rows: intact 10 Hz, lesion responses 10 - effect[(lesion, task)]."""
    rows = []
    for rung, draw in rungs:
        for task in ("reward", "threat"):
            for s in seeds:
                rows.append(dict(rung=rung, draw_id=draw, experiment=task, seed_idx=s, lesion="intact", roi=task,
                                 valid=True, delta_rates_hz=10.0))
                rows.append(dict(rung=rung, draw_id=draw, experiment=task, seed_idx=s, lesion="intact",
                                 roi="whole_brain", valid=True, delta_rates_hz=1.0))
                for lesion in ("A", "B", "A_ctrl", "B_ctrl"):
                    rows.append(dict(rung=rung, draw_id=draw, experiment=task, seed_idx=s, lesion=lesion, roi=task,
                                     valid=valid, delta_rates_hz=10.0 - effects.get((lesion, task), 0.0) - 0.1 * s))
    return pd.DataFrame(rows)


def test_crossover_ddi_with_control_subtraction():
    effects = {("A", "reward"): 6.0, ("A", "threat"): 1.0, ("B", "threat"): 5.0, ("B", "reward"): 0.5,
               ("A_ctrl", "reward"): 1.0, ("B_ctrl", "threat"): 0.5}
    deficits = lesion_deficits(_trials(effects))
    assert set(deficits.lesion) == {"A", "B", "A_ctrl", "B_ctrl"} and deficits.valid.all()
    out = dissociation_index(deficits, "reward", "threat")
    native = out["per_graph"].loc[("standard", 0)]
    # A: (6 - 1) - (1 - 0) = 4 ; B: (5 - 0.5) - (0.5 - 0) = 4  -> DDI 8. Seed offsets cancel against controls.
    assert native.a_selectivity == pytest.approx(4.0) and native.b_selectivity == pytest.approx(4.0)
    assert native.ddi == pytest.approx(8.0) and native.crossover and native.valid


def test_no_crossover_when_one_lesion_is_unspecific_and_invalid_propagates():
    effects = {("A", "reward"): 2.0, ("A", "threat"): 3.0, ("B", "threat"): 4.0}
    native = dissociation_index(lesion_deficits(_trials(effects)), "reward", "threat")["per_graph"].iloc[0]
    assert native.a_selectivity < 0 and not native.crossover
    bad = dissociation_index(lesion_deficits(_trials(effects, valid=False)), "reward", "threat")["per_graph"].iloc[0]
    assert not bad.valid and not bad.crossover and np.isnan(bad.ddi)


def test_sign_flip_exact_and_factorial_shape():
    assert sign_flip_test([1.0, 2.0, 3.0])["p"] == pytest.approx(1 / 8)
    assert sign_flip_test([1.0, -1.0])["p"] == pytest.approx(0.75)
    assert np.isnan(sign_flip_test([np.nan])["p"])
    big = sign_flip_test(np.ones(20), n_perm=999)
    assert big["p"] == pytest.approx(1 / 1000)
    effects = {("A", "reward"): 3.0, ("B", "threat"): 3.0}
    trials = _trials(effects, rungs=(("standard", 0), ("rung1_full_shuffle", 0), ("rung1_full_shuffle", 1)))
    table = factorial_table(lesion_deficits(trials), ("reward", "threat"), ("A", "B"))
    assert len(table) == 2 * 2 * 2 and set(table.wiring) == {"original", "shuffled"}
    row = table.query("wiring == 'original' and lesion == 'A' and task == 'reward'").iloc[0]
    assert row.mean_deficit_hz == pytest.approx(3.05) and row.n == 2
    assert table.query("wiring == 'shuffled'").n.eq(2).all()  # two draws, seeds averaged within draw


def test_enhancing_the_other_task_raises_ddi_but_is_not_a_crossover():
    # MaleCNS pattern: lesion A leaves reward unchanged but *increases* the threat response.
    effects = {("A", "threat"): -8.0, ("B", "threat"): 5.0}
    native = dissociation_index(lesion_deficits(_trials(effects)), "reward", "threat")["per_graph"].iloc[0]
    assert native.ddi > 0 and native.a_selectivity > 0 and native.b_selectivity > 0
    assert native.A_reward == pytest.approx(0.0) and not native.crossover


def test_lesion_free_readouts_exclude_lesioned_and_control_cells():
    from connectome.dissociation import lesion_free_readouts
    conn = make_synthetic_connectome(150, seed=0)
    readout = select_population(conn, r"^KCg(?:-|$)|^MBON|^DN_escape$")
    masks = build_lesion_masks(conn, seed=0, protect=readout)
    assert not ((masks["A_ctrl"] | masks["B_ctrl"]) & readout).any()
    readouts = lesion_free_readouts(conn, {"vinegar": r"^KCg(?:-|$)|^MBON", "looming_threat": r"^DN_escape$"}, masks)
    union = np.logical_or.reduce(list(masks.values()))
    assert not any((m & union).any() for m in readouts.values())
    assert np.array_equal(readouts["vinegar"], select_population(conn, r"^MBON") & ~union)
    with pytest.raises(ValueError):
        lesion_free_readouts(conn, {"vinegar": r"^KCg(?:-|$)"}, masks)
