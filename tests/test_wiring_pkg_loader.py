"""load_connectome on tiny fake Janelia files: cohort, signs, cutoff, cache, NT conflicts."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")       # importing wiring compiles the swap kernel
pytest.importorskip("pyarrow")     # feather / parquet files

from wiring import load_connectome  # noqa: E402
from wiring.connectome import FILES  # noqa: E402


def write_fake(d, nt_rows=None, extra_edge=None):
    ann = pd.DataFrame({"bodyId": [30, 10, 20, 40, 50], "status": ["Traced", "Traced", "Traced", "Orphan", "Traced"],
                        "type": ["KCg-m", "ORN", "MN1", None, "DNp01"], "class": [None, "olfactory", None, None, None],
                        "superclass": ["cb_intrinsic", "cb_sensory", "vnc_motor", None, "descending_neuron"],
                        "instance": None, "somaSide": "L"})
    nt = pd.DataFrame(nt_rows or {"body": [10, 20, 30, 50, 40],
                                  "consensus_nt": ["acetylcholine", "Glu", "gaba", "unclear", "gaba"]})
    edges = [(10, 30, 7), (30, 20, 2), (20, 10, 1), (30, 50, 4), (50, 20, 9)] + ([extra_edge] if extra_edge else [])
    w = pd.DataFrame(edges, columns=["body_pre", "body_post", "weight"]).assign(type_pre="x", type_post="y")
    ann.to_feather(d / FILES["annotations"])
    nt.to_feather(d / FILES["neurotransmitters"])
    w.to_feather(d / FILES["weights"])


def test_load_cohort_signs_flows_cutoff(tmp_path):
    write_fake(tmp_path)
    con = load_connectome(tmp_path)
    assert con.body_ids.tolist() == [10, 20, 30, 50]                      # Traced only, ascending
    assert con.sign.tolist() == [1, -1, -1, 1]                             # ACh +, Glu -, GABA -, unclear +
    assert con.neurons.flow.tolist() == ["sensory", "motor", "central", "central"]
    assert con.n_edges == 5
    con2 = load_connectome(tmp_path, min_synapses=3)
    assert sorted(con2.count.tolist()) == [4, 7, 9]                       # cutoff on positive counts


def test_cache_roundtrip_and_key(tmp_path):
    data, cache = tmp_path / "raw", tmp_path / "cache"
    data.mkdir()
    write_fake(data)
    a = load_connectome(data, cache_dir=cache)
    b = load_connectome(data, cache_dir=cache)
    assert a.fingerprint == b.fingerprint
    load_connectome(data, min_synapses=2, cache_dir=cache)
    assert len([p for p in cache.iterdir() if p.is_dir() and ".tmp" not in p.name]) == 2
    write_fake(data, extra_edge=(10, 50, 3))                               # source changed -> new cache
    c = load_connectome(data, cache_dir=cache)
    assert c.n_edges == 6 and c.fingerprint != a.fingerprint


def test_conflicting_nt_rows_raise(tmp_path):
    write_fake(tmp_path, nt_rows={"body": [10, 10, 20, 30, 50], "consensus_nt": ["gaba", "acetylcholine", "glutamate",
                                                                               "gaba", "unclear"]})
    with pytest.raises(ValueError, match="conflicting"):
        load_connectome(tmp_path)


def test_edge_outside_cohort_raises(tmp_path):
    write_fake(tmp_path, extra_edge=(40, 10, 5))                           # body 40 is an Orphan
    with pytest.raises(ValueError, match="outside the Traced cohort"):
        load_connectome(tmp_path)


def test_histamine_branch(tmp_path):
    write_fake(tmp_path, nt_rows={"body": [10, 20, 30, 50], "consensus_nt": ["histamine", "glutamate", "gaba", "unclear"]})
    assert load_connectome(tmp_path).sign[0] == 1
    assert load_connectome(tmp_path, inhibitory={"gaba", "glutamate", "histamine"}).sign[0] == -1
