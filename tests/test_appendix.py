"""Layer 4C onset, units, and population checks."""

import numpy as np
import pytest

from connectome.appendix import calcium_filter, compare_sim_vs_real, load_empirical_kc


def test_calcium_impulse_and_channel_independence():
    x = np.zeros((600, 2))
    x[4, 0] = 1
    filtered = calcium_filter(x)
    t = np.arange(596) * 0.05
    kernel = np.exp(-t) - np.exp(-t / 0.15)
    np.testing.assert_allclose(filtered[4:, 0], kernel / kernel.sum())
    assert not filtered[:5].any() and not filtered[:, 1].any()
    np.testing.assert_array_equal(filtered[:, 0], calcium_filter(x[:, 0]))
    for kwargs in (dict(bin_ms=0), dict(tau_rise=2), dict(tau_decay=np.nan)):
        with pytest.raises(ValueError):
            calcium_filter(x, **kwargs)


def test_fixture_label_and_first_second():
    fixture = load_empirical_kc()
    x = fixture.to_numpy().copy()
    x[25:] = 100
    result = compare_sim_vs_real(x, fixture)
    assert result["source"] == "synthetic"
    assert result["response_samples"] == 20
    assert result["sim_delta"] == result["real_delta"] == 4.5


def test_csv_alignment_and_sparseness(tmp_path):
    path = tmp_path / "gamma.csv"
    path.write_text("time_ms,cell_id,rate_hz\n50,B,1\n50,A,5\n-50,A,1\n-50,B,1\n0,A,3\n0,B,1\n")
    data = load_empirical_kc(path)
    out = compare_sim_vs_real([[1, 1], [5, 1]], data, bin_ms=100, onset_ms=50)
    assert out["shape_r"] == pytest.approx(1)
    assert out["sim_delta"] == out["real_delta"] == 1.5
    assert out["rate_mae_hz"] == out["sparseness_gap"] == 0
    assert out["sim_sparseness"] == 1


def test_fluorescence_keeps_units_separate(tmp_path):
    path = tmp_path / "gamma.csv"
    rates = np.array([0, 0, 3, 2, 1])
    fluor = calcium_filter(rates) * 2 - 0.1
    np.savetxt(path, np.c_[np.arange(-2, 3) / 20, fluor], delimiter=",", header="time_s,dff", comments="")
    out = compare_sim_vs_real(rates, load_empirical_kc(path), onset_ms=100)
    assert out["shape_r"] == pytest.approx(1)
    assert out["real_delta"] == pytest.approx(2 * out["sim_delta"])
    assert np.isnan(out["rate_mae_hz"]) and np.isnan(out["real_sparseness"])


def test_invalid_traces(tmp_path):
    path = tmp_path / "gamma.csv"
    for text in ("t,x\n1,2", "time_s,rate_hz\n0,-1\n1,2", "time_s,dff\n0,2\n0,3"):
        path.write_text(text)
        with pytest.raises(ValueError):
            load_empirical_kc(path)
    with pytest.raises(ValueError, match="overlapping"):
        compare_sim_vs_real([1, 2], [3, 4])
    assert np.isnan(compare_sim_vs_real([1] * 6, [2] * 6)["shape_r"])


def test_constant_spontaneous_rates_have_no_calcium_response():
    empirical = load_empirical_kc()
    empirical.attrs["signal"] = "dff"
    sim = np.tile([5., 7.], (len(empirical), 1))
    result = compare_sim_vs_real(sim, empirical)
    np.testing.assert_allclose(result["sim_trace"], 6.)
    assert result["sim_delta"] == pytest.approx(0)
    sim[5:] += 2
    assert compare_sim_vs_real(sim, empirical)["sim_delta"] > 0


def test_kc_response_scores_count_units_and_align_bins():
    from connectome.appendix import kc_response_scores

    fly = load_empirical_kc()
    fly["second"] = 7 - fly.kc
    model = np.column_stack([fly.kc, fly.kc * 10 + 1, np.ones(len(fly))])
    sim_scores, real_scores = kc_response_scores(model, fly, onset_ms=250)
    np.testing.assert_allclose(sim_scores, [1, 1, 0])
    np.testing.assert_allclose(real_scores, [1, -1])
    fly.attrs["signal"] = "dff"
    filtered, _ = kc_response_scores(model, fly, onset_ms=250)
    assert 0 < filtered[0] < 1 and filtered[2] == 0
