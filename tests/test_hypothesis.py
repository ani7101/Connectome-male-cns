"""Regression checks on inference units, guard failures and randomization."""
import numpy as np
import pytest

import connectome.hypothesis as h
from connectome.data import make_synthetic_connectome


def test_holm_and_exceedance_bounds():
    # Raw p values .01, .02, .03, .04, 1. Ties count against the native score.
    scores = {r: np.arange(99) < i for i, r in enumerate(h.RUNGS)}
    scores[h.RUNGS[-1]] = np.ones(99)
    rows = list(h.test_wiring_null(1., scores).values())
    assert [r["p_holm"] for r in rows] == pytest.approx([.05, .08, .09, .09, 1])
    assert [r["reject"] for r in rows] == [True, False, False, False, False]
    assert rows[0]["percentile"] == 100 and np.isnan(rows[0]["z"])
    flags = {r: np.ones(99, bool) for r in h.RUNGS}
    flags[h.RUNGS[0]][1] = False
    row = h.test_wiring_null(1., scores, flags)[h.RUNGS[0]]
    assert row["p"] == .02 and row["reject"] is None and row["failed"] == 1
    flags[h.RUNGS[0]][:] = False
    assert h.test_wiring_null(1., scores, flags)[h.RUNGS[0]]["p"] == 1


def test_smoke_and_input_validation():
    scores = dict.fromkeys(h.RUNGS, np.arange(10))
    with pytest.raises(ValueError, match="99"):
        h.test_wiring_null(11, scores)
    assert all(r["reject"] is None for r in h.test_wiring_null(11, scores, smoke=True).values())
    with pytest.raises(ValueError, match="five"):
        h.test_wiring_null(11, {}, smoke=True)
    with pytest.raises(ValueError, match="boolean"):
        h.test_wiring_null(11, scores, scores, smoke=True)
    with pytest.raises(ValueError, match="finite"):
        h.test_wiring_null(11, dict.fromkeys(h.RUNGS, [np.nan]), smoke=True)


def test_distribution_test_exact_permutation_and_seed():
    a, b = np.zeros(4), np.ones(4)
    out = h.test_sim_vs_real_null(a, b)
    assert out["u"] == 0 and out["ks"] == out["wasserstein"] == 1
    assert out["exact"] and out["permutation_p"] == pytest.approx(2 / 70)
    assert h.test_sim_vs_real_null(a, a)["permutation_p"] == 1
    small = h.test_sim_vs_real_null(a, b, 10, seed=7)
    assert not small["exact"] and small == h.test_sim_vs_real_null(a, b, 10, seed=7)
    assert small["permutation_p"] >= 1/11
    for bad in ([1], [np.nan, 1], [[1, 2]]):
        with pytest.raises(ValueError):
            h.test_sim_vs_real_null(a, bad)


def test_calibration_rejects_no_op(monkeypatch):
    graphs = [make_synthetic_connectome(18, seed=i) for i in range(10)]
    metric = lambda c: float(c.W.toarray().ravel() @ np.arange(324))
    check = h.calibrate_shuffle(graphs[0], h.RUNGS[0], metric)
    assert check["smoke"] and check["changed"] and 0 < check["p"] <= 1
    monkeypatch.setattr(h, "make_exchangeable_draws", lambda g, r, n, s: [g] * n)
    out = h.calibrate_shuffle(graphs, h.RUNGS[0], metric)
    assert not out["passed"] and out["rejection_rate"] == 0


def test_raster_nulls_and_frozen_budget():
    x = np.array([[0, 1, 0, 1, 1, 0], [1, 0, 1, 0, 0, 1], [1, 0, 0, 0, 0, 0]])
    before = x.copy()
    for a, b in zip(x, h.isi_shuffle(x)):
        assert a.sum() == b.sum()
        assert sorted(np.diff(np.flatnonzero(a))) == sorted(np.diff(np.flatnonzero(b)))
    np.testing.assert_array_equal(h.identity_shuffle(x).sum(axis=0), x.sum(axis=0))
    y, accepted = h.margin_swap(x, max_attempts=100)
    assert 0 < accepted <= 100
    for axis in [0, 1]:
        np.testing.assert_array_equal(y.sum(axis), x.sum(axis))
    np.testing.assert_array_equal(x, before)
    assert h.margin_swap(np.ones((3, 4)), max_attempts=20)[1] == 0
    with pytest.raises(ValueError):
        h.margin_swap([[3]])


def test_independent_known_null_graphs():
    output = h.known_null_calibration(graphs=10)
    assert set(output) == set(h.RUNGS)
    for row in output.values():
        assert sum(row["rank_counts"]) == 10 and row["varying"] > 0
        assert 0 <= row["uniformity_p"] <= 1


def test_joint_family_with_ties():
    adjusted = h.holm_adjust({"kc": .048, "a": .01, "b": .01, "c": .6, "d": .9, "e": .8})
    assert adjusted == pytest.approx({"a": .06, "b": .06, "kc": .192, "c": 1, "d": 1, "e": 1})
