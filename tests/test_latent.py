"""Unit tests for src/connectome/latent.py (Layer 4E, NMF reduction)."""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from connectome.data import make_synthetic_connectome, select_population
from connectome.dissociation import build_lesion_masks
from connectome.latent import (component_profiles, fit_nmf, latent_deficits, load_response_matrix,
                               participation_ratio, pooling_matrix, split_sign, task_separability)
from connectome.runner import SweepConfig, run_sweep
from connectome.sim import SimConfig

FAST = SimConfig(dt_ms=1.0, duration_ms=150.0, onset_ms=50.0, bg_rate_hz=25.0, bg_amp=4.5, noise_std=1.0,
                 w_scale=0.15, inh_gain=1.1)


def test_layer4e_imports_stay_below_layer5():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "src/connectome/latent.py").read_text())
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not {"connectome.hypothesis", "connectome.rl"} & mods


def test_pooling_averages_groups_and_excludes_driven_cells():
    conn = make_synthetic_connectome(150, seed=0)
    pool, names = pooling_matrix(conn)
    assert pool.shape == (150, names.size) and set(names) == set(conn.cell_types.astype(str))
    np.testing.assert_allclose(np.asarray(pool.sum(axis=0)).ravel(), 1.0)
    driven = select_population(conn, r"^LPLC2$")
    pool2, names2 = pooling_matrix(conn, exclude=driven)
    assert "LPLC2" not in names2 and names2.size == names.size - 1
    delta = np.where(driven, 100.0, 1.0)
    np.testing.assert_allclose(pool2.T @ delta, 1.0)
    X, feats = split_sign(np.array([[1.0, -2.0]]), np.array(["a", "b"]))
    np.testing.assert_array_equal(X, [[1.0, 0.0, 0.0, 2.0]])
    assert feats.tolist() == ["a+", "b+", "a-", "b-"]
    with pytest.raises(ValueError):
        pooling_matrix(conn, "bogus")


def test_fit_nmf_selects_rank_of_low_rank_data():
    rng = np.random.default_rng(0)
    X = rng.gamma(2.0, size=(60, 3)) @ rng.gamma(2.0, size=(3, 40))
    out = fit_nmf(X, max_components=8, target_explained=0.99)
    assert out["k"] <= 3 and out["explained"] >= 0.99
    assert [c["k"] for c in out["curve"]] == list(range(1, out["k"] + 1))
    fixed = fit_nmf(X, n_components=5)
    assert fixed["k"] == 5 and fixed["W"].shape == (60, 5) and len(fixed["curve"]) == 1
    prof = component_profiles(fixed["H"], np.array([f"f{i}" for i in range(40)]), top=3)
    assert len(prof) == 15
    with pytest.raises(ValueError):
        fit_nmf(-X)
    assert participation_ratio(np.eye(4)) == pytest.approx(4.0, rel=0.4)


def test_task_separability_and_latent_deficits():
    meta = pd.DataFrame([dict(rung="standard", draw_id=0, experiment=e, lesion=l, seed_idx=s, valid=True)
                         for e in ("x", "y") for l in ("intact", "A") for s in (0, 1)])
    Z = np.array([[1, 0], [1, 0], [0.5, 0], [0.5, 0], [0, 1], [0, 1], [0, 1], [0, 1]], dtype=float)
    sep = task_separability(Z, meta)
    assert sep.loc[("standard", 0)].score == pytest.approx(1.0)  # orthogonal task centroids
    same = task_separability(np.ones_like(Z), meta)
    assert same.loc[("standard", 0)].score == pytest.approx(0.0)
    d = latent_deficits(Z, meta)
    assert d.set_index(["experiment", "seed_idx"]).deficit.to_dict() == {
        ("x", 0): 0.5, ("x", 1): 0.5, ("y", 0): 0.0, ("y", 1): 0.0}


def test_load_response_matrix_from_sweep(tmp_path):
    conn = make_synthetic_connectome(150, seed=0)
    masks = build_lesion_masks(conn, seed=0)
    cfg = SweepConfig(rungs=("standard",), experiments=("vinegar", "looming_threat"), lesions=("intact", "A"),
                      lesion_masks={"A": masks["A"]}, n_seeds=2, out_dir=tmp_path, sim_cfg=FAST,
                      common_lesion_seeds=True)
    run_sweep(conn, cfg)
    data = load_response_matrix(tmp_path, conn, exclude=select_population(conn, r"^LPLC2$|^ORN_vinegar$"))
    assert data["X"].shape[0] == 8 and (data["X"] >= 0).all()
    assert set(data["meta"].lesion) == {"intact", "A"}
    assert not any(f.startswith(("LPLC2", "ORN_vinegar")) for f in data["features"])


def test_separability_marks_unresponsive_graph_invalid():
    rows, Z = [], []
    for draw, scale in ((0, 1.0), (1, 1.0), (2, 1e-6)):  # draw 2: task y barely responds
        for e, vec in (("x", [1.0, 0.0]), ("y", [0.0, 1.0])):
            rows.append(dict(rung="r", draw_id=draw, experiment=e, lesion="intact", seed_idx=0, valid=True))
            Z.append(np.array(vec) * (scale if e == "y" else 1.0) + (0.0 if draw < 2 else np.array([0, 0])))
    sep = task_separability(np.vstack(Z), pd.DataFrame(rows))
    assert sep.loc[("r", 0)].valid and sep.loc[("r", 1)].valid
    assert not sep.loc[("r", 2)].valid and not sep.loc[("r", 2)].responsive


def test_invalid_graph_cannot_raise_separability_floor():
    meta = pd.DataFrame([dict(rung=r, draw_id=0, experiment=e, lesion="intact", valid=r=="standard")
                         for r in ("standard", "invalid") for e in ("x", "y")])
    sep = task_separability(np.vstack([np.eye(2), np.eye(2)*1000]), meta)
    assert sep.loc[("standard", 0)].valid and not sep.loc[("invalid", 0)].valid
