"""Checks for scripts/rl_base_weights.py: weight-only gains on the base graph, reward, guard, splits, saved models."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rl_base_weights as rb  # noqa: E402
from connectome.data import make_synthetic_connectome  # noqa: E402
from connectome.wiring import wiring_fingerprint  # noqa: E402


@pytest.fixture(scope="module")
def conn():
    return make_synthetic_connectome(150, seed=0)


def test_gains_keep_every_synapse_and_sign(conn):
    blocks = rb.build_blocks(conn, min_edges=5)
    assert len(blocks.edge_block) == conn.W.nnz and blocks.n > 0 and (blocks.edges >= 5).all()
    np.testing.assert_array_equal(rb.apply_gains(conn, blocks, np.zeros(blocks.n)).W.toarray(), conn.W.toarray())
    b = blocks.labels.index(("LPLC2", "DN_readout"))
    theta = np.zeros(blocks.n)
    theta[b] = 9.0  # clipped to x2
    tuned = rb.apply_gains(conn, blocks, theta)
    ratio = tuned.W.data / conn.W.data
    assert tuned.W.nnz == conn.W.nnz and tuned.meta["mode"] == "rl_weight_tuned"
    np.testing.assert_allclose(ratio[blocks.edge_block == b], 2.0)
    np.testing.assert_allclose(ratio[blocks.edge_block != b], 1.0)
    assert (np.sign(tuned.W.data) == np.sign(conn.W.data)).all()
    assert rb.deviation(blocks, np.zeros(blocks.n)) == 0
    control = rb.random_control(blocks, 0.1, np.random.default_rng(0))
    assert rb.deviation(blocks, control) == pytest.approx(0.1, rel=1e-3) and np.abs(control).max() <= rb.LIM


def test_groups_follow_labels(conn):
    groups = rb.neuron_groups(conn)
    assert set(groups[conn.cell_types == "LPLC2"]) == {"LPLC2"}
    assert set(groups[conn.cell_types == "ORN_vinegar"]) == {"ORN_vinegar"}
    assert set(groups[np.isin(conn.cell_types, ["KCg-d", "KCg-m"])]) == {"KCg"}
    assert set(groups[conn.cell_types == "OL_IN"]) == {"OL"}


def test_score_ordering():
    def frame(deltas, passed=True):
        return pd.DataFrame([{"task": t, "scale": 1.0, "delta_hz": d, "passed": passed} for t, d in deltas.items()])

    targets = {"looming_threat": 15.0, "vinegar": 2.0, "female_fly": 1.0}
    base = rb.score(frame({"looming_threat": 15.0, "vinegar": 2.0, "female_fly": 0.2}), targets, 0.0)
    fixed = rb.score(frame({"looming_threat": 15.0, "vinegar": 2.0, "female_fly": 1.0}), targets, 0.2)
    lost = rb.score(frame({"looming_threat": 1.0, "vinegar": 2.0, "female_fly": 1.0}), targets, 0.2)
    capped = rb.score(frame({"looming_threat": 90.0, "vinegar": 9.0, "female_fly": 9.0}), targets, 0.2)
    floor = rb.score(frame({t: -99.0 for t in targets}), targets, 1.0)
    failed = rb.score(frame({t: 99.0 for t in targets}, passed=False), targets, 0.0)
    assert failed == rb.FLOOR < floor < lost < base < fixed == capped
    assert base == pytest.approx((1 + 1 + 0.2) / 3)
    val = rb.score(pd.DataFrame([{"task": "vinegar", "scale": 0.7, "delta_hz": 1.0, "passed": True}]), {("vinegar", 0.7): 2.0}, 0)
    assert val == pytest.approx(0.5)


def test_activity_check_skips_small_regions():
    regions = np.array(["big"] * 300 + ["tiny"] * 10)
    base = np.full(310, 5.0)
    tiny_blowup = base.copy()
    tiny_blowup[300:] = 50.0
    assert rb.activity_check(tiny_blowup, base, base, base, regions)[0]
    big_blowup = base.copy()
    big_blowup[:300] = 15.0
    ok, why = rb.activity_check(big_blowup, base, base, base, regions)
    assert not ok and "region_blowup:big" in why
    assert not rb.activity_check(base, np.zeros(310), base, base, regions)[0]  # silent blank


def test_split_seeds_never_overlap():
    fixed = [*rb.VAL_SEEDS, *rb.REF_SEEDS, *rb.TEST_SEEDS, *rb.READY_SEEDS]
    assert len(set(fixed)) == len(fixed) and min(fixed) > rb.TRAIN_SEED_MAX and max(fixed) < 2**31
    assert not set(rb.TRAIN_TASKS) & set(rb.UNSEEN_TASKS)
    assert max(rb.TRAIN_SCALE) < max(rb.VAL_SCALES) and min(rb.TRAIN_SCALE) > min(rb.VAL_SCALES)


def test_train_saves_top_models_that_reload_and_test(tmp_path, conn):
    script = [sys.executable, str(ROOT / "scripts/rl_base_weights.py")]
    common = ["--synthetic", "--duration-ms", "150", "--out-dir", str(tmp_path)]
    subprocess.run([*script, "train", *common, "--iterations", "2", "--pop-size", "2", "--seeds-per-iter", "1",
                    "--val-every", "1", "--top-k", "3"], check=True, capture_output=True)
    models = sorted((tmp_path / "models").glob("generalist_top*.json"))
    assert [m.stem for m in models] == ["generalist_top1", "generalist_top2"]  # only 2 checkpoints exist
    payload = json.loads(models[0].read_text())
    assert payload["selection"]["rank"] == 1 and payload["graph"]["wiring_fingerprint"] == wiring_fingerprint(conn)
    assert payload["trained_tasks"] == list(rb.TRAIN_TASKS)
    ranks = [json.loads(m.read_text())["selection"]["val_reward"] for m in models]
    assert ranks == sorted(ranks, reverse=True)
    tuned = rb.load_model(models[0], conn)
    assert tuned.W.nnz == conn.W.nnz and (np.sign(tuned.W.data) == np.sign(conn.W.data)).all()
    with pytest.raises(ValueError, match="different graph"):
        rb.load_model(models[0], make_synthetic_connectome(150, seed=1))
    subprocess.run([*script, "test", *common, "--models", str(models[0]), "--test-seeds", "2", "--unseen", "lc4_escape"],
                   check=True, capture_output=True)
    report = json.loads((tmp_path / "test_report.json").read_text())
    assert set(report["verdict"]) == {"generalist_top1", "random_like_generalist_top1"}
    summary = pd.read_csv(tmp_path / "test_summary.csv")
    assert set(summary.task) == {*rb.TRAIN_TASKS, "lc4_escape"} and summary[summary.model == "base"].retention.dropna().eq(1).all()
