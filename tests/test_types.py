"""Unit tests for frozen Layer 0 data contracts."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
import scipy.sparse

from connectome import Connectome, PairedSimResult, SimResult


def _make_sim_result(rate: float) -> SimResult:
    counts = scipy.sparse.csr_matrix(np.array([[1, 0], [0, 2]], dtype=np.uint8))
    rates = np.array([rate, rate + 1.0], dtype=np.float32)
    return SimResult(
        counts=counts,
        rates_hz=rates,
        dt_ms=0.5,
        bin_ms=50.0,
        duration_ms=1000.0,
        onset_ms=250.0,
    )


def test_connectome_defaults_and_immutability() -> None:
    w = scipy.sparse.csr_matrix(np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float32))
    conn = Connectome(
        W=w,
        neuron_ids=np.array([101, 102], dtype=np.int64),
        signs=np.array([1, -1], dtype=np.int8),
        regions=np.array(["OL", "MB"]),
        cell_types=np.array(["LPLC2", "KCg-d"]),
    )

    assert conn.sides is None
    assert conn.coords is None
    assert conn.meta == {}
    assert conn.W.shape == (2, 2)

    with pytest.raises(FrozenInstanceError):
        conn.sides = np.array(["L", "R"])  # type: ignore[misc]


def test_connectome_meta_default_is_independent() -> None:
    w = scipy.sparse.csr_matrix((1, 1), dtype=np.float32)
    c1 = Connectome(
        W=w,
        neuron_ids=np.array([1], dtype=np.int64),
        signs=np.array([1], dtype=np.int8),
        regions=np.array(["MB"]),
        cell_types=np.array(["KCg-d"]),
    )
    c2 = Connectome(
        W=w,
        neuron_ids=np.array([2], dtype=np.int64),
        signs=np.array([-1], dtype=np.int8),
        regions=np.array(["OL"]),
        cell_types=np.array(["LPLC2"]),
    )

    assert c1.meta is not c2.meta


def test_sim_result_defaults_and_immutability() -> None:
    res = _make_sim_result(5.0)
    assert res.meta == {}
    assert res.dt_ms == 0.5
    assert res.bin_ms == 50.0
    assert res.duration_ms == 1000.0
    assert res.onset_ms == 250.0

    with pytest.raises(FrozenInstanceError):
        res.dt_ms = 1.0  # type: ignore[misc]


def test_paired_sim_result_instantiation_and_immutability() -> None:
    stim = _make_sim_result(10.0)
    blank = _make_sim_result(2.0)
    delta = stim.rates_hz - blank.rates_hz
    paired = PairedSimResult(
        stimulus=stim,
        blank=blank,
        delta_rates_hz=delta,
        experiment="vinegar",
        seed=42,
    )

    assert paired.experiment == "vinegar"
    assert paired.seed == 42
    assert np.allclose(paired.delta_rates_hz, np.array([8.0, 8.0], dtype=np.float32))

    with pytest.raises(FrozenInstanceError):
        paired.seed = 7  # type: ignore[misc]
