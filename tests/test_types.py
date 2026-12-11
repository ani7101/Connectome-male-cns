"""Unit tests for frozen Layer 0 data contracts."""

import json
import pickle
from dataclasses import FrozenInstanceError

import numpy as np
import pytest
import scipy.sparse
from scipy.sparse.linalg import svds

from connectome.types import Connectome, FrozenCSRMatrix, FrozenDict, PairedSimResult, SimResult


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


def _assert_irreversibly_readonly(arr: np.ndarray) -> None:
    assert not arr.flags.writeable
    with pytest.raises(ValueError):
        arr.setflags(write=True)
    if isinstance(arr.base, np.ndarray):
        with pytest.raises(ValueError):
            arr.base.setflags(write=True)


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
    assert isinstance(conn.meta, FrozenDict)
    assert isinstance(conn.W, FrozenCSRMatrix)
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
    assert isinstance(res.meta, FrozenDict)
    assert isinstance(res.counts, FrozenCSRMatrix)
    assert res.dt_ms == 0.5
    assert res.bin_ms == 50.0
    assert res.duration_ms == 1000.0
    assert res.onset_ms == 250.0

    with pytest.raises(FrozenInstanceError):
        res.dt_ms = 1.0  # type: ignore[misc]


def test_paired_sim_result_instantiation_and_immutability() -> None:
    stim = _make_sim_result(10.0)
    blank = _make_sim_result(2.0)
    paired = PairedSimResult(
        stimulus=stim,
        blank=blank,
        delta_rates_hz=stim.rates_hz - blank.rates_hz,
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
    tags = ["control"]
    nested_xs = [1, 2]
    meta = {"tags": tags, "nested": {"xs": nested_xs}}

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
    tags.append("leaked")
    nested_xs.append(999)
    meta["nested"]["xs"] = [0]

    assert conn.W.data[0] == pytest.approx(1.0)
    assert conn.neuron_ids[0] == 101
    assert conn.signs[0] == 1
    assert conn.regions[0] == "OL"
    assert conn.cell_types[0] == "LPLC2"
    assert conn.sides is not None and conn.sides[0] == "L"
    assert conn.coords is not None and conn.coords[0, 0] == pytest.approx(1.0)
    assert conn.meta["tags"] == ("control",)
    assert conn.meta["nested"]["xs"] == (1, 2)


def test_direct_payload_writes_and_setflags_raise() -> None:
    conn = _make_connectome()

    for arr in (
        conn.W.data,
        conn.W.indices,
        conn.W.indptr,
        conn.neuron_ids,
        conn.signs,
        conn.regions,
        conn.cell_types,
    ):
        _assert_irreversibly_readonly(arr)
    assert conn.sides is not None and conn.coords is not None
    _assert_irreversibly_readonly(conn.sides)
    _assert_irreversibly_readonly(conn.coords)

    with pytest.raises(ValueError):
        conn.W.data[0] = 5.0
    with pytest.raises(ValueError):
        conn.signs[0] = 0
    with pytest.raises(ValueError):
        conn.coords[0, 0] = 99.0

    for op in (
        lambda: conn.meta.__setitem__("k", "v"),
        lambda: conn.meta.__delitem__("source"),
        lambda: conn.meta.clear(),
        lambda: conn.meta.pop("source"),
        lambda: conn.meta.popitem(),
        lambda: conn.meta.setdefault("k", "v"),
        lambda: conn.meta.update({"k": "v"}),
        lambda: conn.meta.__ior__({"k": "v"}),
        lambda: conn.meta["nested"].__setitem__("count", 5),
    ):
        with pytest.raises(TypeError):
            op()

    stim = _make_sim_result(10.0, meta={"k": 1})
    blank = _make_sim_result(2.0)
    paired = PairedSimResult(
        stimulus=stim,
        blank=blank,
        delta_rates_hz=stim.rates_hz - blank.rates_hz,
        experiment="vinegar",
        seed=42,
    )

    _assert_irreversibly_readonly(stim.rates_hz)
    _assert_irreversibly_readonly(stim.counts.data)
    _assert_irreversibly_readonly(paired.delta_rates_hz)
    with pytest.raises(TypeError):
        paired.stimulus.meta["k"] = 2


def test_frozen_csr_blocks_structural_edits_and_allows_reads() -> None:
    conn = _make_connectome()
    sim = _make_sim_result(4.0)
    w = conn.W

    with pytest.raises(TypeError):
        conn.W.resize((1, 1))
    with pytest.raises(TypeError):
        sim.counts.resize((1, 1))
    with pytest.raises(TypeError):
        conn.W[0, 0] = 3.0
    with pytest.raises(TypeError):
        conn.W.eliminate_zeros()
    with pytest.raises(TypeError):
        conn.W.prune()
    with pytest.raises(TypeError):
        conn.W.setdiag(1.0)
    with pytest.raises(TypeError):
        conn.W.data = np.array([9.0, 9.0], dtype=np.float32)
    with pytest.raises(TypeError):
        conn.W.extra = 123
    with pytest.raises(TypeError):
        del conn.W.data
    with pytest.raises(TypeError):
        w += w
    with pytest.raises(TypeError):
        w -= w
    with pytest.raises(TypeError):
        w *= 2.0
    with pytest.raises(TypeError):
        w /= 2.0

    w.check_format(full_check=True)
    w.sum_duplicates()
    w.sort_indices()
    object.__setattr__(w, "_has_canonical_format", False)
    with pytest.raises(TypeError):
        w.sum_duplicates()
    object.__setattr__(w, "_has_canonical_format", True)
    object.__setattr__(w, "_has_sorted_indices", False)
    with pytest.raises(TypeError):
        w.sort_indices()
    object.__setattr__(w, "_has_sorted_indices", True)

    w_copy = conn.W.copy()
    assert type(w_copy) is scipy.sparse.csr_matrix
    assert w_copy.has_canonical_format
    assert w_copy.has_sorted_indices
    w_copy.data[0] = 42.0
    w_copy.resize((1, 1))
    assert conn.W.shape == (2, 2)
    assert conn.W.data[0] == pytest.approx(1.0)

    w_f64 = conn.W.astype(np.float64)
    assert type(w_f64) is scipy.sparse.csr_matrix
    assert w_f64.dtype == np.float64

    x = np.array([2.0, 3.0], dtype=np.float32)
    assert np.allclose(conn.W @ x, np.array([3.0, -2.0], dtype=np.float32))
    assert np.allclose(conn.W.T @ x, np.array([-3.0, 2.0], dtype=np.float32))
    assert conn.W.tocoo().nnz == 2
    assert (conn.W + conn.W).nnz == 2

    w3 = FrozenCSRMatrix(
        np.array([[0.0, 2.0, 0.0], [-1.0, 0.0, 0.5], [0.2, -0.3, 1.0]], dtype=np.float32)
    )
    _, s, _ = svds(w3.astype(np.float64), k=1)
    assert s.shape == (1,) and s[0] > 0.0


def test_noncanonical_csr_is_canonicalized_before_freezing() -> None:
    data = np.array([1.0, 2.0, -1.0], dtype=np.float32)
    indices = np.array([1, 1, 0], dtype=np.int32)
    indptr = np.array([0, 2, 3], dtype=np.int32)
    w_dup = scipy.sparse.csr_matrix((data, indices, indptr), shape=(2, 2))
    assert not w_dup.has_canonical_format

    conn = Connectome(
        W=w_dup,
        neuron_ids=np.array([1, 2], dtype=np.int64),
        signs=np.array([1, -1], dtype=np.int8),
        regions=np.array(["OL", "MB"]),
        cell_types=np.array(["LPLC2", "KCg-d"]),
    )

    assert not w_dup.has_canonical_format
    assert w_dup.nnz == 3
    assert conn.W.has_canonical_format
    assert conn.W.has_sorted_indices
    assert conn.W.nnz == 2
    assert conn.W[0, 1] == pytest.approx(3.0)
    assert conn.W.count_nonzero() == 2


def test_frozen_csr_eliminates_explicit_zeros_and_cancelling_duplicates() -> None:
    # All entries cancel or are explicit zeros -> nnz == 0 and indptr is all zeros
    w_zero_raw = scipy.sparse.csr_matrix(
        (
            np.array([0.0, 2.0, -2.0], dtype=np.float32),
            np.array([0, 1, 1], dtype=np.int32),
            np.array([0, 3, 3], dtype=np.int32),
        ),
        shape=(2, 2),
    )
    assert w_zero_raw.nnz == 3

    conn_zero = Connectome(
        W=w_zero_raw,
        neuron_ids=np.array([1, 2], dtype=np.int64),
        signs=np.array([1, -1], dtype=np.int8),
        regions=np.array(["OL", "MB"]),
        cell_types=np.array(["LPLC2", "KCg-d"]),
    )
    assert w_zero_raw.nnz == 3
    assert conn_zero.W.nnz == 0
    assert len(conn_zero.W.data) == 0
    assert len(conn_zero.W.indices) == 0
    assert np.array_equal(conn_zero.W.indptr, np.array([0, 0, 0], dtype=np.int32))
    assert conn_zero.W.has_canonical_format
    assert conn_zero.W.has_sorted_indices

    # Mixed explicit zeros, cancelling duplicates, and nonzero entry on SimResult.counts
    counts_raw = scipy.sparse.csr_matrix(
        (
            np.array([0, 2, -2, 3], dtype=np.int32),
            np.array([0, 1, 1, 0], dtype=np.int32),
            np.array([0, 3, 4], dtype=np.int32),
        ),
        shape=(2, 2),
    )
    assert counts_raw.nnz == 4

    sim = SimResult(
        counts=counts_raw,
        rates_hz=np.array([0.0, 5.0], dtype=np.float32),
        dt_ms=0.5,
        bin_ms=50.0,
        duration_ms=1000.0,
        onset_ms=250.0,
    )
    assert counts_raw.nnz == 4
    assert sim.counts.nnz == 1
    assert np.array_equal(sim.counts.data, np.array([3], dtype=np.int32))
    assert np.array_equal(sim.counts.indices, np.array([0], dtype=np.int32))
    assert np.array_equal(sim.counts.indptr, np.array([0, 0, 1], dtype=np.int32))
    assert sim.counts.has_canonical_format
    assert sim.counts.has_sorted_indices

    # Explicit zeros and cancelling duplicates on SimResult.counts reducing to nnz == 0
    counts_all_zero = scipy.sparse.csr_matrix(
        (
            np.array([0, 1, -1], dtype=np.int32),
            np.array([0, 1, 1], dtype=np.int32),
            np.array([0, 1, 3], dtype=np.int32),
        ),
        shape=(2, 2),
    )
    sim_zero = SimResult(
        counts=counts_all_zero,
        rates_hz=np.array([0.0, 0.0], dtype=np.float32),
        dt_ms=0.5,
        bin_ms=50.0,
        duration_ms=1000.0,
        onset_ms=250.0,
    )
    assert sim_zero.counts.nnz == 0
    assert len(sim_zero.counts.data) == 0
    assert len(sim_zero.counts.indices) == 0
    assert np.array_equal(sim_zero.counts.indptr, np.array([0, 0, 0], dtype=np.int32))


def test_object_dtype_and_metadata_freezing() -> None:
    conn = Connectome(
        W=scipy.sparse.csr_matrix((2, 2), dtype=np.float32),
        neuron_ids=np.array([1, 2], dtype=np.int64),
        signs=np.array([1, -1], dtype=np.int8),
        regions=np.array(["OL", "MB"], dtype=object),
        cell_types=np.array(["LPLC2", "KCg-d"], dtype=object),
        meta={
            "tags": ["control"],
            "nested": {"xs": [1, 2]},
            "labels": {"a", "b"},
            "vec": np.array([1.0, 2.0], dtype=np.float32),
            "sub_w": scipy.sparse.csr_matrix([[1.0]], dtype=np.float32),
        },
    )

    assert conn.regions.dtype.kind == "U"
    _assert_irreversibly_readonly(conn.regions)
    assert conn.meta["tags"] == ("control",)
    assert conn.meta["nested"]["xs"] == (1, 2)
    assert conn.meta["labels"] == frozenset({"a", "b"})
    _assert_irreversibly_readonly(conn.meta["vec"])
    assert isinstance(conn.meta["sub_w"], FrozenCSRMatrix)

    with pytest.raises(AttributeError):
        conn.meta["tags"].append("mut")
    with pytest.raises(TypeError):
        conn.meta["nested"]["xs"] = (3,)
    with pytest.raises(AttributeError):
        conn.meta["labels"].add("c")
    with pytest.raises(TypeError):
        conn.meta["sub_w"].resize((1, 1))

    json_conn = Connectome(
        W=scipy.sparse.csr_matrix((1, 1), dtype=np.float32),
        neuron_ids=np.array([1], dtype=np.int64),
        signs=np.array([1], dtype=np.int8),
        regions=np.array(["MB"]),
        cell_types=np.array(["KCg-d"]),
        meta={"tags": ["control"], "nested": {"xs": [1, 2]}},
    )
    assert json.loads(json.dumps(json_conn.meta)) == {
        "tags": ["control"],
        "nested": {"xs": [1, 2]},
    }

    with pytest.raises(TypeError):
        Connectome(
            W=scipy.sparse.csr_matrix((1, 1), dtype=np.float32),
            neuron_ids=np.array([1], dtype=np.int64),
            signs=np.array([1], dtype=np.int8),
            regions=np.array(["mixed", 1], dtype=object),
            cell_types=np.array(["KCg-d"]),
        )
    for bad_meta in ({"buf": bytearray(b"x")}, {"obj": object()}):
        with pytest.raises(TypeError):
            _make_sim_result(1.0, meta=bad_meta)


def test_pickle_roundtrip_preserves_frozen_csr_and_readonly_arrays() -> None:
    conn = _make_connectome()
    stim = _make_sim_result(10.0, meta={"arr": np.array([1.0, 2.0], dtype=np.float32)})
    blank = _make_sim_result(2.0)
    paired = PairedSimResult(
        stimulus=stim,
        blank=blank,
        delta_rates_hz=stim.rates_hz - blank.rates_hz,
        experiment="looming",
        seed=7,
    )

    fw_rt = pickle.loads(pickle.dumps(conn.W))
    assert type(fw_rt) is FrozenCSRMatrix
    _assert_irreversibly_readonly(fw_rt.data)
    with pytest.raises(TypeError):
        fw_rt.resize((1, 1))

    conn_rt = pickle.loads(pickle.dumps(conn))
    paired_rt = pickle.loads(pickle.dumps(paired))

    assert type(conn_rt.W) is FrozenCSRMatrix
    assert type(paired_rt.stimulus.counts) is FrozenCSRMatrix
    assert np.array_equal(conn_rt.W.toarray(), conn.W.toarray())
    assert conn_rt.meta == conn.meta
    assert np.allclose(paired_rt.delta_rates_hz, paired.delta_rates_hz)

    _assert_irreversibly_readonly(conn_rt.W.data)
    _assert_irreversibly_readonly(conn_rt.signs)
    assert conn_rt.coords is not None
    _assert_irreversibly_readonly(conn_rt.coords)
    _assert_irreversibly_readonly(paired_rt.stimulus.rates_hz)
    _assert_irreversibly_readonly(paired_rt.stimulus.counts.data)
    _assert_irreversibly_readonly(paired_rt.stimulus.meta["arr"])
    _assert_irreversibly_readonly(paired_rt.delta_rates_hz)

    with pytest.raises(TypeError):
        conn_rt.W.resize((1, 1))
    with pytest.raises(TypeError):
        paired_rt.stimulus.counts.resize((1, 1))
    with pytest.raises(TypeError):
        conn_rt.meta["k"] = "v"


@pytest.mark.parametrize("roundtrip", [False, True])
def test_array_headers_are_isolated(roundtrip: bool) -> None:
    res = _make_sim_result(3.0, meta={"nested": [np.arange(2)]})
    if roundtrip:
        res = pickle.loads(pickle.dumps(res))
    for read in (
        lambda: res.rates_hz,
        lambda: res.counts.data,
        lambda: res.counts.indices,
        lambda: res.counts.indptr,
        lambda: res.meta["nested"][0],
    ):
        expected = read().copy()
        exposed = read()
        exposed.shape = (1, -1)
        exposed.dtype = np.uint8
        assert isinstance(exposed.base, bytes)
        assert read().dtype == expected.dtype
        np.testing.assert_array_equal(read(), expected)


@pytest.mark.parametrize("field_dtype", ["i4", object])
def test_metadata_rejects_numpy_record_views(field_dtype) -> None:
    records = np.zeros(1, dtype=[("value", field_dtype)])
    with pytest.raises(TypeError, match="np.void"):
        _make_sim_result(1.0, meta={"records": [records[0]]})
