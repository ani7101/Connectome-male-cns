"""Unit tests for Layer 1A connectome loading, binary adapters, caching, masks, and fixtures."""

from __future__ import annotations

import json
import logging
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from connectome.data import (
    _encode_meta,
    load_binary_connectome,
    load_connectome,
    load_mask,
    load_npz,
    make_synthetic_connectome,
    save_npz,
    select_population,
)
from connectome.types import Connectome, FrozenCSRMatrix, FrozenDict


def _write_table_pair(tmp_path: Path, ext: str, *, alias_cols: bool = False, include_opt: bool = True) -> tuple[Path, Path]:
    neurons = pd.DataFrame({
        "bodyId" if alias_cols else "neuron_id": [10, 20, 30],
        "nt_sign" if alias_cols else "sign": [0.9, -0.8, 0.05],
        "superclass" if alias_cols else "region": ["OL", "MB", "LH"],
        "type" if alias_cols else "cell_type": ["LPLC2", "KCg-d", "pC1_a"],
    })
    if include_opt:
        neurons["hemisphere" if alias_cols else "side"] = ["L", "R", "M"]
        neurons["soma_x" if alias_cols else "x"] = [1.0, 2.0, 3.0]
        neurons["soma_y" if alias_cols else "y"] = [4.0, 5.0, 6.0]
        neurons["soma_z" if alias_cols else "z"] = [7.0, 8.0, 9.0]
    edges = pd.DataFrame({
        "bodyId_pre" if alias_cols else "pre": [10, 20, 20, 30, 10],
        "bodyId_post" if alias_cols else "post": [20, 30, 10, 10, 999],
        "synapses" if alias_cols else "weight": [8, 6, 3, 10, 12],
    })
    e_path, n_path = tmp_path / f"edges{ext}", tmp_path / f"neurons{ext}"
    if ext == ".csv":
        edges.to_csv(e_path, index=False)
        neurons.to_csv(n_path, index=False)
    elif ext == ".parquet":
        edges.to_parquet(e_path, index=False)
        neurons.to_parquet(n_path, index=False)
    elif ext == ".feather":
        edges.to_feather(e_path)
        neurons.to_feather(n_path)
    return e_path, n_path


@pytest.mark.parametrize("ext", [".csv", ".parquet", ".feather"])
def test_load_connectome_formats_and_filtering(tmp_path: Path, caplog: pytest.LogCaptureFixture, ext: str) -> None:
    e_path, n_path = _write_table_pair(tmp_path, ext, alias_cols=(ext != ".csv"), include_opt=True)
    with caplog.at_level(logging.DEBUG, logger="connectome.data"):
        conn = load_connectome(e_path, n_path, min_synapses=5)

    assert isinstance(conn, Connectome)
    assert conn.W.shape == (3, 3)
    assert conn.W.dtype == np.float32
    assert list(conn.signs) == [1, -1, 0]
    assert list(conn.sides) == ["L", "R", "M"]
    assert conn.coords is not None and conn.coords.shape == (3, 3)
    # 10->20 (8 * +1 = +8) at [post=1, pre=0]; 20->30 (6 * -1 = -6) at [post=2, pre=1];
    # 20->10 (w=3 < 5 dropped); 30->10 (sign=0 dropped); 10->999 (unknown ID dropped)
    expected = np.array([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0], [0.0, -6.0, 0.0]], dtype=np.float32)
    np.testing.assert_allclose(conn.W.toarray(), expected)
    assert any("Resolved edge columns" in r.message for r in caplog.records)
    assert any("Dropping 1 edges" in r.message for r in caplog.records)
    assert any("load_connectome: N=3" in r.message for r in caplog.records)


def test_load_connectome_col_map_and_optional_omitted(tmp_path: Path) -> None:
    edges = pd.DataFrame({"src": [1, 2], "dst": [2, 1], "cnt": [-7, 5]})
    neurons = pd.DataFrame({"nid": [1, 2], "s": [-1, 1], "reg": ["OL", "MB"], "ct": ["LPLC2", "KCg-d"]})
    ep, np_ = tmp_path / "e.csv", tmp_path / "n.csv"
    edges.to_csv(ep, index=False)
    neurons.to_csv(np_, index=False)
    conn = load_connectome(
        ep, np_, min_synapses=5,
        col_map={"pre": "src", "post": "dst", "weight": "cnt", "neuron_id": "nid", "sign": "s", "region": "reg", "cell_type": "ct"},
    )
    assert conn.sides is None and conn.coords is None
    np.testing.assert_allclose(conn.W.toarray(), np.array([[0.0, 5.0], [-7.0, 0.0]], dtype=np.float32))


def test_load_connectome_errors(tmp_path: Path) -> None:
    ep, np_ = _write_table_pair(tmp_path, ".csv")
    with pytest.raises(FileNotFoundError):
        load_connectome(tmp_path / "missing.csv", np_)
    bad_ext = tmp_path / "edges.txt"
    bad_ext.write_text("a,b,c\n")
    with pytest.raises(ValueError, match="Unsupported table extension"):
        load_connectome(bad_ext, np_)
    bad_edges = tmp_path / "bad_edges.csv"
    pd.DataFrame({"pre": [10], "post": [20]}).to_csv(bad_edges, index=False)
    with pytest.raises(ValueError, match="Missing required column"):
        load_connectome(bad_edges, np_)
    with pytest.raises(ValueError, match="Mapped column"):
        load_connectome(ep, np_, col_map={"pre": "nope"})
    dup_neurons = tmp_path / "dup.csv"
    pd.DataFrame({"neuron_id": [1, 1], "sign": [1, -1], "region": ["OL", "MB"], "cell_type": ["A", "B"]}).to_csv(dup_neurons, index=False)
    with pytest.raises(ValueError, match="Duplicate neuron_id"):
        load_connectome(ep, dup_neurons)


def _write_binary_fixture(root: Path) -> None:
    n, min_w = 4, 3
    meta = {
        "N": n, "minWeight": min_w, "superclasses": ["OL", "MB", "VNC"],
        "types": ["LPLC2", "KCg-d", "KCg-m", "DN_escape"],
    }
    (root / "meta.json").write_text(json.dumps(meta))
    body_ids = np.array([100, 101, 102, 103], dtype=np.int64)
    soma = np.arange(12, dtype=np.float32).reshape(4, 3)
    indeg = np.zeros(n, dtype=np.uint32)
    outdeg = np.zeros(n, dtype=np.uint32)
    cls_arr = np.zeros(n, dtype=np.uint16)
    nt = np.zeros(n, dtype=np.uint8)
    sc = np.array([0, 1, 1, 2], dtype=np.uint8)
    side = np.array([1, 2, 3, 0], dtype=np.uint8)
    neurons_bytes = b"".join([
        struct.pack("<2I", 1, n), body_ids.tobytes(), soma.tobytes(),
        indeg.tobytes(), outdeg.tobytes(), cls_arr.tobytes(), nt.tobytes(), sc.tobytes(), side.tobytes(),
    ])
    (root / "neurons.bin").write_bytes(neurons_bytes)
    # Edges (pre -> post): 0->1 (w=6), 0->3 (w=4 < 5), 1->2 (w=9), 2->3 (w=7)
    indptr = np.array([0, 2, 3, 4, 4], dtype=np.uint32)
    indices = np.array([1, 3, 2, 3], dtype=np.uint32)
    weights = np.array([6, 4, 9, 7], dtype=np.uint16)
    graph_bytes = b"".join([struct.pack("<2I", min_w, len(weights)), indptr.tobytes(), indices.tobytes(), weights.tobytes()])
    (root / f"graph_w{min_w}.bin").write_bytes(graph_bytes)
    np.array([0.8, -0.6, 0.1, 0.9], dtype=np.float32).tofile(root / "ntsign.bin")


def test_load_binary_connectome(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    _write_binary_fixture(tmp_path)
    with caplog.at_level(logging.INFO, logger="connectome.data"):
        conn = load_binary_connectome(tmp_path, min_synapses=5)
    assert list(conn.neuron_ids) == [100, 101, 102, 103]
    assert list(conn.signs) == [1, -1, 0, 1]
    assert list(conn.sides) == ["L", "R", "M", "U"]
    assert list(conn.regions) == ["OL", "MB", "MB", "VNC"]
    assert list(conn.cell_types) == ["LPLC2", "KCg-d", "KCg-m", "DN_escape"]
    expected = np.zeros((4, 4), dtype=np.float32)
    expected[1, 0] = 6.0   # 0 -> 1 (+1)
    expected[2, 1] = -9.0  # 1 -> 2 (-1)
    np.testing.assert_allclose(conn.W.toarray(), expected)
    assert any("load_binary_connectome: N=4" in r.message for r in caplog.records)

    (tmp_path / "ntsign.bin").write_bytes(b"short")
    with pytest.raises(ValueError, match="ntsign.bin"):
        load_binary_connectome(tmp_path)
    (tmp_path / "graph_w3.bin").unlink()
    with pytest.raises(FileNotFoundError):
        load_binary_connectome(tmp_path)


def test_save_and_load_npz_roundtrip(tmp_path: Path) -> None:
    conn = make_synthetic_connectome(n_neurons=36, seed=7)
    cache = tmp_path / "sub" / "conn.npz"
    save_npz(conn, cache)
    assert [p.name for p in cache.parent.iterdir()] == ["conn.npz"]
    loaded = load_npz(cache)
    np.testing.assert_array_equal(loaded.W.toarray(), conn.W.toarray())
    np.testing.assert_array_equal(loaded.neuron_ids, conn.neuron_ids)
    np.testing.assert_array_equal(loaded.signs, conn.signs)
    np.testing.assert_array_equal(loaded.regions, conn.regions)
    np.testing.assert_array_equal(loaded.cell_types, conn.cell_types)
    assert loaded.sides is not None and conn.sides is not None
    np.testing.assert_array_equal(loaded.sides, conn.sides)
    assert loaded.coords is not None and conn.coords is not None
    np.testing.assert_allclose(loaded.coords, conn.coords)
    assert dict(loaded.meta) == dict(conn.meta)

    no_opt = Connectome(
        W=conn.W, neuron_ids=conn.neuron_ids, signs=conn.signs, regions=conn.regions, cell_types=conn.cell_types,
        meta={"nested": {"k": [1, 2]}},
    )
    cache2 = tmp_path / "no_opt.npz"
    save_npz(no_opt, cache2)
    loaded2 = load_npz(cache2)
    assert loaded2.sides is None and loaded2.coords is None
    assert loaded2.meta["nested"]["k"] == (1, 2)
    with pytest.raises(FileNotFoundError):
        load_npz(tmp_path / "missing.npz")


def test_select_population_and_load_mask(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    conn = make_synthetic_connectome(n_neurons=36, seed=1)
    with caplog.at_level(logging.DEBUG, logger="connectome.data"):
        kc_mask = select_population(conn, r"^KCg(?:-|$)")
    assert kc_mask.dtype == bool and kc_mask.shape == (36,) and kc_mask.sum() > 0
    assert set(conn.cell_types[kc_mask]) == {"KCg-d", "KCg-m"}
    assert any("select_population" in r.message for r in caplog.records)
    with pytest.raises(ValueError, match="Invalid regex"):
        select_population(conn, "[unclosed")

    p_bool = tmp_path / "bool.json"
    bool_vals = [i % 3 == 0 for i in range(36)]
    p_bool.write_text(json.dumps(bool_vals))
    np.testing.assert_array_equal(load_mask(p_bool, conn), np.array(bool_vals))

    p_ids = tmp_path / "ids.json"
    p_ids.write_text(json.dumps([int(conn.neuron_ids[0]), int(conn.neuron_ids[5])]))
    assert np.flatnonzero(load_mask(p_ids, conn)).tolist() == [0, 5]

    p_pats = tmp_path / "pats.json"
    p_pats.write_text(json.dumps(["^LPLC2$", "^pC1_"]))
    assert set(conn.cell_types[load_mask(p_pats, conn)]) == {"LPLC2", "pC1_a"}

    p_dict = tmp_path / "spec.json"
    p_dict.write_text(json.dumps({"thrTyped": ["^LC10a$"], "regions": ["VNC"], "bodyIds": [int(conn.neuron_ids[3])]}))
    m_dict = load_mask(p_dict, conn)
    assert m_dict[3] and set(conn.cell_types[select_population(conn, "^LC10a$") & m_dict]) == {"LC10a"}

    p_bad_len = tmp_path / "bad_len.json"
    p_bad_len.write_text(json.dumps([True, False]))
    with pytest.raises(ValueError, match="Boolean mask length"):
        load_mask(p_bad_len, conn)
    p_bad_dict = tmp_path / "bad_dict.json"
    p_bad_dict.write_text(json.dumps({"unknown": [1]}))
    with pytest.raises(ValueError, match="recognized keys"):
        load_mask(p_bad_dict, conn)
    p_bad_json = tmp_path / "bad.json"
    p_bad_json.write_text("{not valid")
    with pytest.raises(ValueError, match="Invalid JSON"):
        load_mask(p_bad_json, conn)


def test_make_synthetic_connectome_structure_and_determinism(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="connectome.data"):
        c1 = make_synthetic_connectome(n_neurons=180, seed=42)
        c2 = make_synthetic_connectome(n_neurons=180, seed=42)
        c3 = make_synthetic_connectome(n_neurons=180, seed=99)

    np.testing.assert_array_equal(c1.W.toarray(), c2.W.toarray())
    np.testing.assert_allclose(c1.coords, c2.coords)
    assert not np.array_equal(c1.W.toarray(), c3.W.toarray())
    assert set(c1.regions) == {"OL", "AL", "MB", "LH", "CX", "VNC"}
    for ct in ("LPLC2", "ORN_vinegar", "KCg-d", "KCg-m", "MBON", "LC10a", "pC1_a", "DN_escape", "DN_approach"):
        assert ct in set(c1.cell_types)
    assert set(c1.signs) == {-1, 0, 1}
    assert set(c1.sides) == {"L", "R", "M"}
    assert c1.coords is not None and c1.coords.shape == (180, 3)
    assert np.unique(np.abs(c1.W.data)).size > 1  # unequal weights
    assert np.count_nonzero(c1.W.diagonal()) > 0  # native self-loops
    # Pathway density (AL -> MB) exceeds non-pathway density (VNC -> AL)
    al_idx, mb_idx, vnc_idx = c1.regions == "AL", c1.regions == "MB", c1.regions == "VNC"
    al_mb_dens = c1.W[np.ix_(mb_idx, al_idx)].nnz / (mb_idx.sum() * al_idx.sum())
    vnc_al_dens = c1.W[np.ix_(al_idx, vnc_idx)].nnz / (al_idx.sum() * vnc_idx.sum())
    assert al_mb_dens > vnc_al_dens
    assert any("make_synthetic_connectome: N=180" in r.message for r in caplog.records)
    with pytest.raises(ValueError):
        make_synthetic_connectome(n_neurons=0)


def test_load_mask_thr_typed_matches_whole_cell_type(tmp_path: Path) -> None:
    cell_types = np.array(["T4a", "T4b", "LT41", "aDT4", "DNp01", "DNp01_x"], dtype=str)
    n = len(cell_types)
    conn = Connectome(
        W=sp.csr_matrix((n, n), dtype=np.float32),
        neuron_ids=np.arange(n, dtype=np.int64),
        signs=np.ones(n, dtype=np.int8),
        regions=np.full(n, "OL", dtype=str),
        cell_types=cell_types,
    )
    p_thr = tmp_path / "thr.json"
    p_thr.write_text(json.dumps({"thrTyped": ["T4.*", "DNp01"]}))
    mask = load_mask(p_thr, conn)
    assert cell_types[mask].tolist() == ["T4a", "T4b", "DNp01"]

    p_single = tmp_path / "thr_single.json"
    p_single.write_text(json.dumps({"thrTyped": "DNp01"}))
    assert cell_types[load_mask(p_single, conn)].tolist() == ["DNp01"]

    p_empty = tmp_path / "thr_empty.json"
    p_empty.write_text(json.dumps({"thrTyped": []}))
    assert not load_mask(p_empty, conn).any()

    # General regex search in select_population remains unanchored
    search_mask = select_population(conn, "T4")
    assert cell_types[search_mask].tolist() == ["T4a", "T4b", "LT41", "aDT4"]

    p_bad = tmp_path / "thr_bad.json"
    p_bad.write_text(json.dumps({"thrTyped": ["[unclosed"]}))
    with pytest.raises(ValueError, match="Invalid regex"):
        load_mask(p_bad, conn)

    p_ci = tmp_path / "thr_ci.json"
    p_ci.write_text(json.dumps({"thrTyped": ["(?i)dnp01"]}))
    assert cell_types[load_mask(p_ci, conn)].tolist() == ["DNp01"]

    for bad_val in (False, 0, {}, None):
        p_malformed = tmp_path / f"thr_malformed_{type(bad_val).__name__}.json"
        p_malformed.write_text(json.dumps({"thrTyped": bad_val}))
        with pytest.raises(ValueError, match="Expected list or string"):
            load_mask(p_malformed, conn)


def test_save_and_load_npz_preserves_metadata_types(tmp_path: Path) -> None:
    base = make_synthetic_connectome(n_neurons=12, seed=3)
    num_arr = np.array([[1.5, -2.25, 0.0]], dtype=np.float32)
    str_arr = np.array(["T4a", "DNp01"], dtype="<U5")
    meta_csr = sp.csr_matrix(np.array([[0.0, 3.5], [-2.0, 0.0]], dtype=np.float32))
    empty_csr = sp.csr_matrix((2, 3), dtype=np.float64)
    conn = Connectome(
        W=base.W,
        neuron_ids=base.neuron_ids,
        signs=base.signs,
        regions=base.regions,
        cell_types=base.cell_types,
        sides=base.sides,
        coords=base.coords,
        meta={
            "num_arr": num_arr,
            "str_arr": str_arr,
            "raw_bytes": b"\x00\x01hello\xff",
            "empty_bytes": b"",
            "fset": frozenset({"alpha", 7, ("nested", b"ok")}),
            "tup": (1, "two", np.array([3, 4], dtype=np.uint8)),
            "nested": {
                "inner_list": [10, 20],
                1: "int_key",
                ("pair", 2): b"tuple_key",
                "__meta_type__": "literal_user_value",
            },
            "csr": meta_csr,
            "empty_csr": empty_csr,
            "np_f32": np.float32(1.25),
            "np_i64": np.int64(-9),
            "np_bool": np.bool_(True),
            "np_bytes": np.bytes_(b"abc"),
            "scalars": {"s": "ok", "i": 5, "f": 2.5, "b": False, "n": None},
        },
    )
    cache = tmp_path / "typed_meta.npz"
    save_npz(conn, cache)
    loaded = load_npz(cache)

    m = loaded.meta
    assert isinstance(m, FrozenDict)
    assert isinstance(m["num_arr"], np.ndarray) and m["num_arr"].dtype == np.float32 and m["num_arr"].shape == (1, 3)
    np.testing.assert_array_equal(m["num_arr"], num_arr)
    assert isinstance(m["str_arr"], np.ndarray) and m["str_arr"].dtype == np.dtype("<U5") and m["str_arr"].shape == (2,)
    np.testing.assert_array_equal(m["str_arr"], str_arr)
    assert isinstance(m["raw_bytes"], bytes) and type(m["raw_bytes"]) is bytes and m["raw_bytes"] == b"\x00\x01hello\xff"
    assert isinstance(m["empty_bytes"], bytes) and type(m["empty_bytes"]) is bytes and m["empty_bytes"] == b""
    assert isinstance(m["fset"], frozenset) and m["fset"] == frozenset({"alpha", 7, ("nested", b"ok")})
    assert isinstance(m["tup"], tuple) and m["tup"][:2] == (1, "two")
    assert isinstance(m["tup"][2], np.ndarray) and m["tup"][2].dtype == np.uint8
    np.testing.assert_array_equal(m["tup"][2], np.array([3, 4], dtype=np.uint8))
    assert isinstance(m["nested"], FrozenDict)
    assert m["nested"]["inner_list"] == (10, 20)
    assert m["nested"][1] == "int_key"
    assert m["nested"][("pair", 2)] == b"tuple_key"
    assert m["nested"]["__meta_type__"] == "literal_user_value"
    assert isinstance(m["csr"], FrozenCSRMatrix) and m["csr"].dtype == np.float32 and m["csr"].shape == (2, 2)
    np.testing.assert_array_equal(m["csr"].toarray(), meta_csr.toarray())
    assert isinstance(m["empty_csr"], FrozenCSRMatrix) and m["empty_csr"].dtype == np.float64 and m["empty_csr"].shape == (2, 3)
    assert isinstance(m["np_f32"], np.float32) and m["np_f32"] == np.float32(1.25)
    assert isinstance(m["np_i64"], np.int64) and m["np_i64"] == np.int64(-9)
    assert isinstance(m["np_bool"], np.bool_) and m["np_bool"] == np.bool_(True)
    assert type(m["np_bytes"]) is np.bytes_ and m["np_bytes"] == np.bytes_(b"abc")
    assert dict(m["scalars"]) == {"s": "ok", "i": 5, "f": 2.5, "b": False, "n": None}

    with pytest.raises(TypeError, match="Unsupported"):
        _encode_meta({"bad": object()}, {})
    with pytest.raises(TypeError, match="Unsupported"):
        _encode_meta({"bad": np.void(b"x")}, {})


def test_npz_meta_format_versioning(tmp_path: Path) -> None:
    base = make_synthetic_connectome(n_neurons=8, seed=11)
    legacy_meta = {"__meta_type__": "experiment", "nested": {"k": [1, 2]}}

    # Unversioned v1 cache (no meta_format_version key) loads meta_json as plain JSON
    v1_path = tmp_path / "legacy_v1.npz"
    np.savez_compressed(
        v1_path,
        W_data=base.W.data,
        W_indices=base.W.indices,
        W_indptr=base.W.indptr,
        W_shape=np.array(base.W.shape, dtype=np.int64),
        neuron_ids=base.neuron_ids,
        signs=base.signs,
        regions=base.regions,
        cell_types=base.cell_types,
        has_sides=np.array(False),
        has_coords=np.array(False),
        meta_json=np.array(json.dumps(legacy_meta)),
    )
    loaded_v1 = load_npz(v1_path)
    assert loaded_v1.meta["__meta_type__"] == "experiment"
    assert loaded_v1.meta["nested"]["k"] == (1, 2)

    # Versioned v2 cache stores meta_format_version=2 and preserves __meta_type__ key
    v2_conn = Connectome(
        W=base.W,
        neuron_ids=base.neuron_ids,
        signs=base.signs,
        regions=base.regions,
        cell_types=base.cell_types,
        meta=legacy_meta,
    )
    v2_path = tmp_path / "versioned_v2.npz"
    save_npz(v2_conn, v2_path)
    with np.load(v2_path, allow_pickle=False) as z:
        assert int(z["meta_format_version"].item()) == 2
    loaded_v2 = load_npz(v2_path)
    assert loaded_v2.meta["__meta_type__"] == "experiment"
    assert loaded_v2.meta["nested"]["k"] == (1, 2)

    # Unsupported version raises ValueError
    v99_path = tmp_path / "future_v99.npz"
    with np.load(v2_path, allow_pickle=False) as z:
        payload = {k: z[k] for k in z.files}
    payload["meta_format_version"] = np.array(99, dtype=np.int32)
    np.savez_compressed(v99_path, **payload)
    with pytest.raises(ValueError, match="Unsupported meta_format_version"):
        load_npz(v99_path)


def test_npz_intermediate_44ae27d_unversioned_typed_meta(tmp_path: Path) -> None:
    base = make_synthetic_connectome(n_neurons=8, seed=13)
    arr = np.array([1.5, -2.5, 3.0], dtype=np.float32)
    empty_arr = np.empty((0, 2), dtype=np.int16)
    meta_csr = sp.csr_matrix(np.array([[0.0, 4.0], [-1.0, 0.0]], dtype=np.float32))
    typed_payload: dict[str, object] = {}
    encoded_meta = _encode_meta(
        {
            "arr": arr,
            "empty_arr": empty_arr,
            "scalar": np.int64(42),
            "csr": meta_csr,
            "tup": (1, "a"),
            "raw_bytes": b"xy",
            "__meta_type__": "experiment",
        },
        typed_payload,
    )
    inter_path = tmp_path / "intermediate_44ae27d.npz"
    np.savez_compressed(
        inter_path,
        W_data=base.W.data,
        W_indices=base.W.indices,
        W_indptr=base.W.indptr,
        W_shape=np.array(base.W.shape, dtype=np.int64),
        neuron_ids=base.neuron_ids,
        signs=base.signs,
        regions=base.regions,
        cell_types=base.cell_types,
        has_sides=np.array(False),
        has_coords=np.array(False),
        meta_json=np.array(json.dumps(encoded_meta)),
        **typed_payload,
    )
    loaded = load_npz(inter_path)
    assert isinstance(loaded.meta["arr"], np.ndarray)
    np.testing.assert_array_equal(loaded.meta["arr"], arr)
    assert isinstance(loaded.meta["empty_arr"], np.ndarray) and loaded.meta["empty_arr"].shape == (0, 2)
    assert isinstance(loaded.meta["scalar"], np.int64) and loaded.meta["scalar"] == np.int64(42)
    assert isinstance(loaded.meta["csr"], FrozenCSRMatrix)
    np.testing.assert_array_equal(loaded.meta["csr"].toarray(), meta_csr.toarray())
    assert loaded.meta["tup"] == (1, "a")
    assert loaded.meta["raw_bytes"] == b"xy"
    assert loaded.meta["__meta_type__"] == "experiment"

    # Unversioned 44ae27d cache with only inline typed tags (no __meta_arr_ / __meta_csr_ entries)
    # preserves plain JSON under meta_format="auto" and decodes under meta_format="typed"
    inline_path = tmp_path / "intermediate_inline.npz"
    inline_encoded = _encode_meta({"tup": (3, 4), "raw_bytes": b"ok"}, {})
    np.savez_compressed(
        inline_path,
        W_data=base.W.data,
        W_indices=base.W.indices,
        W_indptr=base.W.indptr,
        W_shape=np.array(base.W.shape, dtype=np.int64),
        neuron_ids=base.neuron_ids,
        signs=base.signs,
        regions=base.regions,
        cell_types=base.cell_types,
        has_sides=np.array(False),
        has_coords=np.array(False),
        meta_json=np.array(json.dumps(inline_encoded)),
    )
    loaded_inline_auto = load_npz(inline_path)
    assert dict(loaded_inline_auto.meta["tup"]) == {"__meta_type__": "tuple", "items": (3, 4)}
    assert dict(loaded_inline_auto.meta["raw_bytes"]) == {"__meta_type__": "bytes", "data": "b2s="}

    loaded_inline_typed = load_npz(inline_path, meta_format="typed")
    assert loaded_inline_typed.meta["tup"] == (3, 4)
    assert loaded_inline_typed.meta["raw_bytes"] == b"ok"


def test_npz_meta_format_override_and_ambiguous_tags(tmp_path: Path) -> None:
    base = make_synthetic_connectome(n_neurons=8, seed=17)
    ambiguous_meta = {"note": {"__meta_type__": "bytes", "data": "YQ=="}}
    common = dict(
        W_data=base.W.data,
        W_indices=base.W.indices,
        W_indptr=base.W.indptr,
        W_shape=np.array(base.W.shape, dtype=np.int64),
        neuron_ids=base.neuron_ids,
        signs=base.signs,
        regions=base.regions,
        cell_types=base.cell_types,
        has_sides=np.array(False),
        has_coords=np.array(False),
        meta_json=np.array(json.dumps(ambiguous_meta)),
    )

    # Explicit meta_format_version=1 strictly honors plain JSON
    explicit_v1 = tmp_path / "explicit_v1.npz"
    np.savez_compressed(explicit_v1, **common, meta_format_version=np.array(1, dtype=np.int32))
    loaded_v1 = load_npz(explicit_v1)
    assert dict(loaded_v1.meta["note"]) == {"__meta_type__": "bytes", "data": "YQ=="}

    # Unversioned archive without __meta_arr_*/__meta_csr_* preserves plain dict under "auto",
    # and decodes {"note": b"a"} when meta_format="typed"
    unversioned = tmp_path / "unversioned_ambiguous.npz"
    np.savez_compressed(unversioned, **common)
    loaded_auto = load_npz(unversioned)
    assert dict(loaded_auto.meta["note"]) == {"__meta_type__": "bytes", "data": "YQ=="}
    loaded_typed = load_npz(unversioned, meta_format="typed")
    assert loaded_typed.meta["note"] == b"a"

    # meta_format="plain" forces plain JSON even on v2 caches
    v2_path = tmp_path / "v2_plain_override.npz"
    save_npz(
        Connectome(
            W=base.W,
            neuron_ids=base.neuron_ids,
            signs=base.signs,
            regions=base.regions,
            cell_types=base.cell_types,
            meta={"raw_bytes": b"a"},
        ),
        v2_path,
    )
    loaded_plain = load_npz(v2_path, meta_format="plain")
    assert dict(loaded_plain.meta["raw_bytes"]) == {"__meta_type__": "bytes", "data": "YQ=="}

    with pytest.raises(ValueError, match="Unsupported meta_format"):
        load_npz(unversioned, meta_format="invalid")
