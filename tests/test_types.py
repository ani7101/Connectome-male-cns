"""Unit tests for frozen Layer 0 data contracts."""

import json
import pickle
from dataclasses import FrozenInstanceError

import numpy as np
import pytest
import scipy.sparse

from connectome.types import Connectome, PairedSimResult, SimResult


def _make_sim_result(rate: float, meta: dict[str, object] | None = None) -> SimResult:
    counts = scipy.sparse.csr_matrix(np.array([[1, 0], [0, 2]], dtype=np.uint8))
    rates = np.array([rate, rate + 1.0], dtype=np.float32)
    return SimResult(
        counts=counts,
        rates_hz=rates,
        dt_ms=0.5,
        bin_ms=50.0,
        duration_ms=1000.0,
        onset_ms=250.0,
        meta={} if meta is None else meta,
    )


def _make_connectome() -> Connectome:
    w = scipy.sparse.csr_matrix(np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float32))
    return Connectome(
        W=w,
        neuron_ids=np.array([101, 102], dtype=np.int64),
        signs=np.array([1, -1], dtype=np.int8),
        regions=np.array(["OL", "MB"]),
        cell_types=np.array(["LPLC2", "KCg-d"]),
        sides=np.array(["L", "R"]),
        coords=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
        meta={"source": "synthetic", "nested": {"count": 2}},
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
    assert isinstance(conn.meta, dict)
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
    assert isinstance(res.meta, dict)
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


def test_constructor_alias_mutations_do_not_leak() -> None:
    w = scipy.sparse.csr_matrix(np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float32))
    neuron_ids = np.array([101, 102], dtype=np.int64)
    signs = np.array([1, -1], dtype=np.int8)
    regions = np.array(["OL", "MB"])
    cell_types = np.array(["LPLC2", "KCg-d"])
    sides = np.array(["L", "R"])
    coords = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    meta = {"source": "alias-test", "nested": {"count": 2}}

    conn = Connectome(
        W=w,
        neuron_ids=neuron_ids,
        signs=signs,
        regions=regions,
        cell_types=cell_types,
        sides=sides,
        coords=coords,
        meta=meta,
    )

    w.data[0] = 999.0
    neuron_ids[0] = -1
    signs[0] = 0
    regions[0] = "ZZ"
    cell_types[0] = "NONE"
    sides[0] = "M"
    coords[0, 0] = -99.0
    meta["source"] = "mutated"
    meta["nested"]["count"] = 999

    assert conn.W.data[0] == pytest.approx(1.0)
    assert conn.neuron_ids[0] == 101
    assert conn.signs[0] == 1
    assert conn.regions[0] == "OL"
    assert conn.cell_types[0] == "LPLC2"
    assert conn.sides is not None and conn.sides[0] == "L"
    assert conn.coords is not None and conn.coords[0, 0] == pytest.approx(1.0)
    assert conn.meta["source"] == "alias-test"
    assert conn.meta["nested"]["count"] == 2

    counts = scipy.sparse.csr_matrix(np.array([[1, 0], [0, 2]], dtype=np.uint8))
    stim_rates = np.array([10.0, 11.0], dtype=np.float32)
    sim_meta = {"tag": "orig"}
    stim = SimResult(
        counts=counts,
        rates_hz=stim_rates,
        dt_ms=0.5,
        bin_ms=50.0,
        duration_ms=1000.0,
        onset_ms=250.0,
        meta=sim_meta,
    )
    blank = _make_sim_result(2.0)
    delta = np.array([8.0, 8.0], dtype=np.float32)
    paired = PairedSimResult(
        stimulus=stim,
        blank=blank,
        delta_rates_hz=delta,
        experiment="vinegar",
        seed=42,
    )

    counts.data[0] = 77
    stim_rates[0] = 999.0
    sim_meta["tag"] = "mutated"
    delta[0] = -999.0

    assert paired.stimulus.counts.data[0] == 1
    assert paired.stimulus.rates_hz[0] == pytest.approx(10.0)
    assert paired.stimulus.meta["tag"] == "orig"
    assert paired.delta_rates_hz[0] == pytest.approx(8.0)


def test_direct_payload_writes_raise() -> None:
    conn = _make_connectome()

    with pytest.raises(ValueError):
        conn.W.data[0] = 5.0
    with pytest.raises(ValueError):
        conn.W.indices[0] = 0
    with pytest.raises(ValueError):
        conn.W.indptr[0] = 1
    with pytest.raises(ValueError):
        conn.neuron_ids[0] = 999
    with pytest.raises(ValueError):
        conn.signs[0] = 0
    with pytest.raises(ValueError):
        conn.regions[0] = "ZZ"
    with pytest.raises(ValueError):
        conn.cell_types[0] = "ZZ"
    assert conn.sides is not None
    with pytest.raises(ValueError):
        conn.sides[0] = "M"
    assert conn.coords is not None
    with pytest.raises(ValueError):
        conn.coords[0, 0] = 99.0

    with pytest.raises(TypeError):
        conn.meta["k"] = "v"
    with pytest.raises(TypeError):
        del conn.meta["source"]
    with pytest.raises(TypeError):
        conn.meta.clear()
    with pytest.raises(TypeError):
        conn.meta.pop("source")
    with pytest.raises(TypeError):
        conn.meta.popitem()
    with pytest.raises(TypeError):
        conn.meta.setdefault("k", "v")
    with pytest.raises(TypeError):
        conn.meta.update({"k": "v"})
    with pytest.raises(TypeError):
        conn.meta |= {"k": "v"}
    with pytest.raises(TypeError):
        conn.meta["nested"]["count"] = 5

    stim = _make_sim_result(10.0, meta={"k": 1})
    blank = _make_sim_result(2.0)
    paired = PairedSimResult(
        stimulus=stim,
        blank=blank,
        delta_rates_hz=stim.rates_hz - blank.rates_hz,
        experiment="vinegar",
        seed=42,
    )

    with pytest.raises(ValueError):
        paired.stimulus.counts.data[0] = 9
    with pytest.raises(ValueError):
        paired.stimulus.rates_hz[0] = 99.0
    with pytest.raises(TypeError):
        paired.stimulus.meta["k"] = 2
    with pytest.raises(ValueError):
        paired.delta_rates_hz[0] = 99.0


def test_pickle_json_matmul_and_csr_copy_work() -> None:
    conn = _make_connectome()
    assert json.loads(json.dumps(conn.meta)) == {"source": "synthetic", "nested": {"count": 2}}

    x = np.array([2.0, 3.0], dtype=np.float32)
    assert np.allclose(conn.W @ x, np.array([3.0, -2.0], dtype=np.float32))

    w_copy = conn.W.copy()
    w_copy.data[0] = 42.0
    assert conn.W.data[0] == pytest.approx(1.0)

    stim = _make_sim_result(10.0, meta={"a": 1})
    blank = _make_sim_result(2.0)
    paired = PairedSimResult(
        stimulus=stim,
        blank=blank,
        delta_rates_hz=stim.rates_hz - blank.rates_hz,
        experiment="looming",
        seed=7,
    )

    conn_rt = pickle.loads(pickle.dumps(conn))
    paired_rt = pickle.loads(pickle.dumps(paired))

    assert np.array_equal(conn_rt.W.toarray(), conn.W.toarray())
    assert np.array_equal(conn_rt.neuron_ids, conn.neuron_ids)
    assert conn_rt.meta == conn.meta
    assert isinstance(conn_rt.meta, dict)
    assert np.allclose(paired_rt.delta_rates_hz, paired.delta_rates_hz)
    assert paired_rt.stimulus.meta == paired.stimulus.meta

    with pytest.raises(ValueError):
        conn_rt.W.data[0] = 0.0
    with pytest.raises(TypeError):
        conn_rt.meta["k"] = "v"
    with pytest.raises(ValueError):
        paired_rt.delta_rates_hz[0] = 0.0
