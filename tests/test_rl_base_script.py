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
from connectome.experiments import EXPERIMENTS, run_experiment  # noqa: E402
from connectome.wiring import wiring_fingerprint  # noqa: E402


@pytest.fixture(scope="module")
def conn():
    return make_synthetic_connectome(150, seed=0)


def test_gains_keep_every_synapse_and_sign(conn):
    blocks = rb.build_blocks(conn, min_edges=5)
    assert len(blocks.edge_block) == conn.W.nnz and blocks.n > 0 and (blocks.edges >= 5).all()
    np.testing.assert_array_equal(rb.apply_gains(conn, blocks, np.zeros(blocks.n)).W.toarray(), conn.W.toarray())
    b = blocks.labels.index(("LPLC2", "DN_escape"))
    theta = np.zeros(blocks.n)
    theta[b] = 9.0  # clipped to x2
    tuned = rb.apply_gains(conn, blocks, theta)
    ratio = tuned.W.data / conn.W.data
    assert tuned.W.nnz == conn.W.nnz and tuned.meta["mode"] == "rl_weight_tuned"
    np.testing.assert_allclose(ratio[blocks.edge_block == b], 2.0)
    np.testing.assert_allclose(ratio[blocks.edge_block != b], 1.0)
    narrow = rb.apply_gains(conn, blocks, theta, lim=0.5).W.data / conn.W.data
    np.testing.assert_allclose(narrow[blocks.edge_block == b], 2 ** 0.5)
    assert (np.sign(tuned.W.data) == np.sign(conn.W.data)).all()
    assert rb.deviation(blocks, np.zeros(blocks.n)) == 0
    control = rb.random_control(blocks, 0.1, np.random.default_rng(0))
    assert rb.deviation(blocks, control) == pytest.approx(0.1, rel=1e-3) and np.abs(control).max() <= rb.LIM


def test_groups_follow_labels_and_split_the_readouts(conn):
    groups = rb.neuron_groups(conn)
    assert set(groups[conn.cell_types == "LPLC2"]) == {"LPLC2"}
    assert set(groups[conn.cell_types == "ORN_vinegar"]) == {"ORN_vinegar"}
    assert set(groups[np.isin(conn.cell_types, ["KCg-d", "KCg-m"])]) == {"KCg"}
    assert set(groups[conn.cell_types == "OL_IN"]) == {"OL"}
    # escape and approach readouts are separate knobs
    assert set(groups[conn.cell_types == "DN_escape"]) == {"DN_escape"}
    assert set(groups[conn.cell_types == "DN_approach"]) == {"DN_approach"}
    # MaleCNS pathway labels land in their middle-stage groups (first match wins)
    names = ["DNp01", "DNa02", "pIP10", "AOTU019", "TuTuA_2", "PVLP111", "LAL083", "PS049", "DM1_lPN", "VA2_adPN",
             "V_ilPN", "lLN2F_b", "il3LN6", "LHPV6a1", "ORN_VA2", "ORN_V"]
    want = ["DN_escape", "DN_approach", "DN_approach", "AOTU", "AOTU", "PVLP", "steering", "steering", "uPN_vinegar",
            "uPN_vinegar", "uPN", "AL_LN", "AL_LN", "LH", "ORN_vinegar", "ORN"]
    fake = conn.__class__(W=conn.W[:len(names), :len(names)], neuron_ids=np.arange(len(names)),
                          signs=np.ones(len(names), np.int8), regions=np.array(["cb_intrinsic"] * len(names)),
                          cell_types=np.array(names))
    assert rb.neuron_groups(fake).tolist() == want


def test_fast_job_matches_run_experiment(conn):
    src = {"synthetic": True, "data_dir": None, "calibration": None, "duration_ms": 150}
    rb._init(src, 5)
    cfg = rb._W["sim_cfg"]
    assert (cfg.duration_ms, cfg.onset_ms) == (150, 37.5)
    for task, scale in (("looming_threat", 0.9), ("female_fly", 1.2)):
        ref = run_experiment(conn, task, seed=7, sim_cfg=cfg, drive_amp=EXPERIMENTS[task].drive_amp * scale)
        key, t, s, sc, own, n_in, n_out, cross, stim, blank = rb._job(("base", None, task, 7, scale))
        assert own == pytest.approx(ref.stimulus.meta["readout_delta_hz"], abs=1e-4)
        np.testing.assert_allclose(stim, ref.stimulus.rates_hz, atol=1e-5)
        np.testing.assert_allclose(blank, ref.blank.rates_hz, atol=1e-5)
        assert cross[rb.TRAIN_TASKS.index(task)] == pytest.approx(own, abs=1e-6)


def test_credit_band_and_soft_min():
    rw = rb.Reward()
    assert rb.band_for("looming_threat", 20.0, rw) == (20.0, 30.0)
    assert rb.band_for("looming_threat", 0.4, rw) == pytest.approx((0.4, 1.4))  # weak base: +1 Hz room
    assert rb.band_for("female_fly", -0.2, rw) == (3.0, 10.0)
    assert rb.band_for("lc4_escape", 100.0, rw, keep=True) == (80.0, 125.0)
    assert rb.credit(25.0, 20.0, 30.0, rw) == 1.0
    assert rb.credit(239.5, 20.0, 29.5, rw) == pytest.approx(1 - 3.0)  # x8 overshoot is punished
    assert rb.credit(1e6, 20.0, 30.0, rw) == 1 - rw.max_miss
    assert rb.credit(-5.0, 3.0, 10.0, rw) == rb.credit(0.0, 3.0, 10.0, rw) < rb.credit(1.0, 3.0, 10.0, rw) < 1
    assert -1 <= rb.soft_min([1, -1], 0.5) < 0 < rb.soft_min([1, 0.9], 0.5) < 0.95
    assert rb.soft_min([0.3, 0.3], 0.5) == pytest.approx(0.3)


def _rows(model, deltas, cross=None, harm=0.0, passed=True, scale=1.0):
    cross = cross or {}
    return pd.DataFrame([{"model": model, "task": t, "scale": scale, "seed": 1, "delta_hz": d, "harm": harm, "passed": passed,
                          **{f"cross_{r}": (d if r == t else cross.get((t, r), 0.0)) for r in rb.TRAIN_TASKS}}
                         for t, d in deltas.items()])


def test_score_ordering():
    rw, norms = rb.Reward(), {"looming_threat": 15.0, "female_fly": 3.0, "vinegar": 2.5}
    base_d = {"looming_threat": 15.0, "female_fly": 0.0, "vinegar": 2.5}
    base = _rows("base", base_d)

    def s(deltas, dev=0.1, **kw):
        return rb.score(_rows("m", deltas, **kw), base, rw, dev, norms)["reward"]

    r_base = rb.score(base, base, rw, 0.0, norms)
    fixed = s({**base_d, "female_fly": 5.0})
    blown = s({"looming_threat": 150.0, "female_fly": 5.0, "vinegar": 4.8})  # the v1 generalist pattern
    leaky = s({**base_d, "female_fly": 5.0}, cross={("female_fly", "looming_threat"): 15.0})  # female drives escape
    harmful = s({**base_d, "female_fly": 5.0}, harm=0.2)
    failed = s({**base_d, "female_fly": 5.0}, passed=False)
    assert failed == rb.FLOOR < r_base["reward"] < blown < leaky < harmful < fixed
    assert fixed - leaky == pytest.approx(rw.sel * 1.0)  # one full leak (female drives escape at looming strength)
    assert fixed - harmful == pytest.approx(rw.harm * 0.2)
    assert r_base["credit_looming_threat"] == r_base["credit_vinegar"] == 1.0 and r_base["sel"] == r_base["harm"] == 0
    # matched targets: the band follows the base at the same drive scale, so a weak-drive trial is not a failure
    low = _rows("base", {"looming_threat": 1.4}, scale=0.8)
    assert rb.score(low, low, rw, 0.0, norms)["credit_looming_threat"] == 1.0
    held = rb.score(_rows("m", {"lc4_escape": 50.0}), _rows("base", {"lc4_escape": 100.0}), rw, 0.0, norms,
                    keep_tasks=("lc4_escape",))
    assert held["credit_lc4_escape"] == pytest.approx(1 - np.log2(80.5 / 50.5))


def test_harm_units_skip_task_cells(conn):
    ids, names = rb.harm_units(conn, min_cells=5)
    types = conn.cell_types.astype(str)
    for task_type in ("LPLC2", "LC10a", "ORN_vinegar", "pC1_a", "DN_escape", "DN_approach", "KCg-d", "MBON"):
        assert (ids[types == task_type] == -1).all()
    assert names and (ids >= 0).any()
    rates = np.random.default_rng(0).uniform(0, 20, len(types))
    assert rb.harm_value(rates, rates, ids, len(names)) == 0.0
    assert rb.harm_value(rates * 2, rates, ids, len(names)) > 0.5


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


def test_splits_never_overlap():
    fixed = [*rb.VAL_SEEDS, *rb.REF_SEEDS, *rb.TEST_SEEDS, *rb.READY_SEEDS]
    assert len(set(fixed)) == len(fixed) and min(fixed) > rb.TRAIN_SEED_MAX and max(fixed) < 2**31
    assert not set(rb.TRAIN_TASKS) & set(rb.UNSEEN_TASKS) and not set(rb.VAL_TASKS) & set(rb.TEST_TASKS)
    assert max(rb.TRAIN_SCALE) < max(rb.VAL_SCALES) and min(rb.TRAIN_SCALE) > min(rb.VAL_SCALES)
    low, high = rb.train_scales(np.random.default_rng(0), 2)
    assert 0.8 <= low <= 1.0 <= high <= 1.2
    assert rb.schedule(0.2, 0.05, 0, 15) == pytest.approx(0.2) and rb.schedule(0.2, 0.05, 14, 15) == pytest.approx(0.05)


def test_train_saves_top_models_that_reload_and_test(tmp_path, conn):
    script = [sys.executable, str(ROOT / "scripts/rl_base_weights.py")]
    common = ["--synthetic", "--duration-ms", "150", "--out-dir", str(tmp_path)]
    subprocess.run([*script, "train", *common, "--iterations", "2", "--pop-size", "2", "--seeds-per-iter", "1",
                    "--scales-per-task", "1", "--val-every", "1", "--top-k", "3"], check=True, capture_output=True)
    models = sorted((tmp_path / "models").glob("generalist_top*.json"))
    assert [m.stem for m in models] == ["generalist_top1", "generalist_top2"]  # only 2 checkpoints exist
    payload = json.loads(models[0].read_text())
    assert payload["selection"]["rank"] == 1 and payload["graph"]["wiring_fingerprint"] == wiring_fingerprint(conn)
    assert payload["trained_tasks"] == list(rb.TRAIN_TASKS) and payload["validation_tasks"] == list(rb.VAL_TASKS)
    assert payload["format_version"] == 2 and payload["reward"]["abs_bands"] == [["female_fly", 3.0, 10.0]]
    ranks = [json.loads(m.read_text())["selection"]["val_reward"] for m in models]
    assert ranks == sorted(ranks, reverse=True)
    history = pd.read_csv(tmp_path / "history.csv")
    assert {"sel", "harm", "soft_min", "credit_female_fly", "delta_looming_threat_s0"} <= set(history.columns)
    tuned = rb.load_model(models[0], conn)
    assert tuned.W.nnz == conn.W.nnz and (np.sign(tuned.W.data) == np.sign(conn.W.data)).all()
    with pytest.raises(ValueError, match="different graph"):
        rb.load_model(models[0], make_synthetic_connectome(150, seed=1))
    subprocess.run([*script, "test", *common, "--models", str(models[0]), "--test-seeds", "2", "--unseen", "lc4_escape",
                    "co2_avoidance"], check=True, capture_output=True)
    report = json.loads((tmp_path / "test_report.json").read_text())
    assert set(report["verdict"]) == {"generalist_top1", "random_like_generalist_top1"}
    summary = pd.read_csv(tmp_path / "test_summary.csv")
    assert set(summary.task) == {*rb.TRAIN_TASKS, "lc4_escape", "co2_avoidance"}
    assert summary[summary.model == "base"].retention.dropna().eq(1).all()
    assert set(summary.split) == {"train_task", "val_task", "test_task"}
    cross = pd.read_csv(tmp_path / "test_cross_talk.csv")
    assert len(cross[cross.model == "base"]) == 6 and cross[cross.model == "base"].increase_hz.eq(0).all()
