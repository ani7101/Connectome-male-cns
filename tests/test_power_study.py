"""Checks for scripts/power_study.py: exact intervals, Holm power and the per-rung effect row."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from connectome.hypothesis import RUNGS

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("power_study", ROOT / "scripts/power_study.py")
power_study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(power_study)


def test_clopper_pearson_known_values():
    lo, hi = power_study.clopper_pearson(0, 1000)
    assert lo == 0 and hi == pytest.approx(1 - 0.025 ** (1 / 1000), rel=1e-6)
    lo, hi = power_study.clopper_pearson(9, 1000)
    assert lo == pytest.approx(stats.beta.ppf(.025, 9, 992)) and hi == pytest.approx(stats.beta.ppf(.975, 10, 991))


@pytest.mark.parametrize("pi", [0.002, 0.009, 0.02])
def test_holm_power_matches_binomial_when_one_rung_varies(pi):
    """With four rungs at p = 1, the varying rung is tested at 0.05 / 5: reject iff k <= 9 of 1000 draws."""
    pis = {r: 1.0 for r in RUNGS} | {RUNGS[3]: pi}
    simulated = power_study.holm_power(pis, 1000, sims=40000)[RUNGS[3]]
    assert simulated == pytest.approx(stats.binom.cdf(9, 1000, pi), abs=0.01)
    assert all(power_study.holm_power(pis, 1000, sims=1000)[r] == 0 for r in RUNGS if r != RUNGS[3])


def test_mc_row_counts_invalid_draws_as_exceedances():
    null = pd.DataFrame({"score": np.r_[np.zeros(97), 5.0, 0.0, 0.0], "valid": [True] * 98 + [False, False]})
    row = power_study.mc_row(1.0, null, "score", n_boot=200)
    assert row["n_draws"] == 100 and row["invalid"] == 2 and row["exceed_incl_invalid"] == 3
    assert row["p_mc"] == pytest.approx(4 / 101) and row["pi_hat"] == pytest.approx(0.03)
    assert row["null_mean"] == pytest.approx(5 / 98)
