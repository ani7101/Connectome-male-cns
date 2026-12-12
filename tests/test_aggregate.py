"""Layer 4A statistics on synthetic trial vectors."""

import numpy as np
import pandas as pd
import pytest

from connectome.aggregate import aggregate_trials, integrate_readouts, variation_across_experiments


def test_trial_summary_matches_direct_bootstrap_and_preserves_input():
    x = np.array([-5., -3., -1.])
    original = x.copy()
    expected = np.random.default_rng(42).choice(x, size=(100, 3)).mean(axis=1)
    low, high = np.percentile(expected, [2.5, 97.5])
    stats = aggregate_trials(x, n_boot=100, seed=42)
    assert stats == pytest.approx({
        "n": 3, "mean": -3, "sd": 2, "sem": 2 / np.sqrt(3),
        "median": -3, "iqr": 2, "ci_low": low, "ci_high": high, "cv": 2 / 3,
    })
    assert stats == aggregate_trials(x, n_boot=100, seed=42)
    np.testing.assert_array_equal(x, original)


def test_singleton_and_zero_mean():
    stats = aggregate_trials([4.])
    assert stats["mean"] == stats["ci_low"] == stats["ci_high"] == 4.
    assert all(np.isnan(stats[k]) for k in ("sd", "sem", "cv"))
    assert np.isnan(aggregate_trials([-1, 1])["cv"])


@pytest.mark.parametrize("values", [[], [np.nan], [1, np.inf], [[0]], 1])
def test_invalid_trials(values):
    with pytest.raises(ValueError):
        aggregate_trials(values)


def test_invalid_bootstrap_count():
    with pytest.raises(ValueError):
        aggregate_trials([1], n_boot=0)


def test_nested_variance_on_unbalanced_draws():
    df = pd.DataFrame({
        "experiment": ["a", "a", "a", "b"], "draw_id": [0, 0, 1, 0],
        "seed_idx": [0, 1, 0, 0], "rate": [0, 2, 4, 6],
    })
    orig = df.copy()
    components = variation_across_experiments(df, "rate")
    assert components == pytest.approx({
        "within_draw_seed_variance": 0.5, "between_draw_wiring_variance": 1.5,
        "between_experiment_variance": 3, "total_variance": 5,
    })
    pd.testing.assert_frame_equal(orig, df)


def test_variance_rejects_aliased_or_missing_trials():
    df = pd.DataFrame({"experiment": ["a", "a"], "draw": [1, 1], "seed": [0, 1], "x": [1, 3]})
    assert variation_across_experiments(df, "x")["within_draw_seed_variance"] == 1
    for invalid in (df.assign(seed=0), df.assign(draw=np.nan), df.assign(rung=["a", "b"]),
                    df.drop(columns="experiment"), df.assign(x=np.inf)):
        with pytest.raises(ValueError):
            variation_across_experiments(invalid, "x")


def test_variance_guard_and_lesion_direction():
    frame = pd.DataFrame({"experiment": ["vinegar"] * 3, "draw_id": [0] * 3,
                          "seed_idx": [0, 1, 2], "value": [1, 3, 999],
                          "valid": [True, True, False], "lesion_mode": ["outgoing"] * 3})
    assert variation_across_experiments(frame, "value")["total_variance"] == 1
    with pytest.raises(ValueError, match="No valid"):
        variation_across_experiments(frame.assign(valid=False), "value")
    frame.loc[1, "lesion_mode"] = "incoming"
    with pytest.raises(ValueError, match="lesion_mode"):
        variation_across_experiments(frame, "value")


def test_fixed_task_bootstrap_and_guard_policy():
    frame = pd.DataFrame({"experiment": ["a", "a", "b", "b"], "seed_idx": [0, 1, 0, 1],
                          "valid": True, "delta_rates_hz": [0., 2., 10., 14.]})
    result = integrate_readouts(frame, ["a", "b"], 2)
    assert result == integrate_readouts(frame.iloc[::-1], ["b", "a"], 2)
    assert result["mean_hz"] == 6.5
    rng = np.random.default_rng(0)
    means = [rng.choice(x, (2000, 2)).mean(axis=1) for x in ([0., 2.], [10., 14.])]
    np.testing.assert_allclose(result["ci95_hz"], np.percentile(np.mean(means, axis=0), [2.5, 97.5]))
    for bad in (frame.iloc[:-1], pd.concat([frame, frame.iloc[:1]]), frame.assign(seed_idx=1)):
        with pytest.raises(ValueError, match="one readout"):
            integrate_readouts(bad, ["a", "b"], 2)
    frame.loc[1, "valid"] = False
    failed = integrate_readouts(frame, ["a", "b"], 2)
    assert failed["mean_hz"] is failed["ci95_hz"] is None
    assert failed["tasks"]["a"]["failed"] == 1
    assert failed["tasks"]["a"]["mean_hz"] is None
    assert failed["tasks"]["b"]["mean_hz"] == 12.
