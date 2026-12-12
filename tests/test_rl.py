"""Synthetic checks for sign-constrained search, scoring and held-out evaluation."""

from dataclasses import replace

import numpy as np
import pytest

from connectome.data import make_synthetic_connectome
from connectome.experiments import DEFAULT_SIM_CFG
from connectome.rl import WiringOptEnv, train_efficient_wiring
from connectome.wiring import REWIRING_MODES, wiring_fingerprint


@pytest.fixture(scope="module")
def env():
    return WiringOptEnv(make_synthetic_connectome(150), radius=80.,
                        sim_cfg=replace(DEFAULT_SIM_CFG, duration_ms=120, onset_ms=30))


def test_block_direction_pruning_and_signs(env):
    graph = env.conn
    original = wiring_fingerprint(graph)
    action, _ = env.reset(seed=0)
    assert env.observation_space.contains(action)
    assert wiring_fingerprint(env.transform(action)) == original
    action[env.blocks.index(("OL", "VNC"))] = 0.1
    action[env.blocks.index(("VNC", "OL"))] = 1.5
    modified = env.transform(action)
    expected = graph.W.toarray()
    ol, vnc = graph.regions == "OL", graph.regions == "VNC"
    expected[np.ix_(vnc, ol)] = 0
    expected[np.ix_(ol, vnc)] *= 1.5
    np.testing.assert_array_equal(modified.W.toarray(), expected)
    assert 0 < modified.W.nnz < graph.W.nnz
    assert wiring_fingerprint(graph) == original
    for invalid in (-1., 2.1, np.nan):
        with pytest.raises(ValueError, match="gain"):
            env.step(np.full_like(action, invalid))


def test_score_and_failed_guard(env, monkeypatch):
    action, _ = env.reset()
    obs, reward, done, truncated, info = env.step(action)
    assert done and not truncated and info["rush_hour_passed"]
    np.testing.assert_array_equal(obs, action)
    assert set(info["per_experiment"]) == {"looming_threat", "vinegar", "female_fly"}
    assert reward == pytest.approx(np.mean(list(info["per_experiment"].values())) - env.penalty)

    def failed(conn, name, seed, sim_cfg, *, baseline):
        assert baseline is env._baseline[name]
        metadata = {"rush_hour": {"passed": name != "vinegar"}, "readout_delta_hz": 1000}
        return replace(baseline, stimulus=replace(baseline.stimulus, meta=metadata))

    monkeypatch.setattr("connectome.rl.run_experiment", failed)
    _, penalty, _, _, failed_info = env.step(action)
    assert not failed_info["rush_hour_passed"] and penalty < reward


def test_holdout_efficiency_and_optimization(env):
    result = train_efficient_wiring(env, steps=2, pop_size=3, seed=0)
    assert result["evaluation_seed"] == env.sim_seed + 1
    assert result["training_reward"] >= env.evaluate(env.conn)["reward"]
    assert set(result["rungs"]) == set(REWIRING_MODES) - {"standard"}
    assert all(x["rush_hour_passed"] for x in result["rungs"].values())
    assert result["learned"]["rush_hour_passed"] and result["initial"]["rush_hour_passed"]
    assert result["learned"]["reward"] > result["initial"]["reward"]
    assert result["learned"]["active_fraction"] < 1
    assert wiring_fingerprint(result["connectome"]) == wiring_fingerprint(env.transform(result["action"]))
    with pytest.raises(ValueError, match="positive integers"):
        train_efficient_wiring(env, steps=0)
    with pytest.raises(ValueError, match="radius"):
        WiringOptEnv(env.conn, radius=np.nan)
