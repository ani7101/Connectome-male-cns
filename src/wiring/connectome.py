"""The native wiring: neurons in a fixed order plus one row per directed connection."""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from wiring.labels import FLOWS, INHIBITORY_NT, flow_from_superclass, normalize_nt, sign_from_nt

LOADER_VERSION = 1
BASE_URL = "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/"
FILES = {
    "annotations": "body-annotations-male-cns-v1.0-minconf-0.5.feather",
    "neurotransmitters": "body-neurotransmitters-male-cns-v1.0.feather",
    "weights": "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather",
}
NEURON_COLUMNS = ["bodyId", "type", "class", "superclass", "instance", "somaSide"]


@dataclass(frozen=True, eq=False)
class Connectome:
    """Native wiring. Neuron i is row and column i of every adjacency matrix built from it.

    Edges are unique, sorted by (pre, post), and have positive synapse counts. `weight` is the
    signed value a Shiu-style simulator multiplies by its per-synapse voltage.
    """

    body_ids: np.ndarray   # (N,) int64, strictly ascending
    pre: np.ndarray        # (E,) int32, presynaptic neuron index
    post: np.ndarray       # (E,) int32, postsynaptic neuron index
    count: np.ndarray      # (E,) int32, synapse count, >= min_synapses
    sign: np.ndarray       # (N,) int8, +1 excitatory, -1 inhibitory
    flow: np.ndarray       # (N,) int8, index into labels.FLOWS
    neurons: pd.DataFrame  # (N,) labels for selecting neurons: bodyId, type, superclass, consensus_nt, ...
    min_synapses: int = 1

    def __post_init__(self):
        n, e = len(self.body_ids), len(self.pre)
        if not (len(self.post) == len(self.count) == e and len(self.sign) == len(self.flow) == len(self.neurons) == n):
            raise ValueError("array lengths disagree")
        if n > 1 and not np.all(np.diff(self.body_ids) > 0):
            raise ValueError("body_ids must be strictly ascending")
        if e and (self.pre.min() < 0 or self.post.min() < 0 or max(self.pre.max(), self.post.max()) >= n):
            raise ValueError("edge endpoint out of range")
        key = self.pre.astype(np.int64) * n + self.post
        if e > 1 and not np.all(key[1:] > key[:-1]):
            raise ValueError("edges must be unique and sorted by (pre, post)")
        if e and self.count.min() < max(1, self.min_synapses):
            raise ValueError("synapse counts below min_synapses")
        if not np.isin(self.sign, (-1, 1)).all():
            raise ValueError("sign must be +1 or -1")
        if n and (self.flow.min() < 0 or self.flow.max() >= len(FLOWS)):
            raise ValueError("flow code out of range")
        for a in (self.body_ids, self.pre, self.post, self.count, self.sign, self.flow):
            a.setflags(write=False)        # shuffles must copy; checks compare against these

    @property
    def n(self) -> int:
        return len(self.body_ids)

    @property
    def n_edges(self) -> int:
        return len(self.pre)

    @cached_property
    def weight(self) -> np.ndarray:
        """Signed synapse count per edge: count * sign of the presynaptic neuron (int32, read-only)."""
        w = (self.count * self.sign[self.pre]).astype(np.int32)
        w.setflags(write=False)
        return w

    @cached_property
    def fingerprint(self) -> str:
        """Hash of everything a shuffle can depend on. Keys the hub cache."""
        h = hashlib.sha256()
        for a in (self.body_ids, self.pre, self.post, self.count, self.sign, self.flow):
            h.update(np.ascontiguousarray(a).tobytes())
        h.update(str(self.min_synapses).encode())
        return h.hexdigest()[:16]

    # ------------------------------------------------------------------ selection
    def neuron_mask(self, sel) -> np.ndarray:
        """Boolean (N,) mask. `sel` is None (all), a bool array, bodyIds, or {column: value(s)}.

        Example: con.neuron_mask({"type": ["KCg-m", "KCg-d"]})
        """
        if sel is None:
            return np.ones(self.n, bool)
        if isinstance(sel, dict):
            mask = np.ones(self.n, bool)
            for col, val in sel.items():
                if col not in self.neurons.columns:
                    raise ValueError(f"no neuron label column {col!r}; available: {list(self.neurons.columns)}")
                one = isinstance(val, (str, bytes)) or not hasattr(val, "__iter__")   # any scalar, incl. float / None
                mask &= self.neurons[col].isin([val] if one else list(val)).to_numpy()
            return mask
        arr = np.asarray(sel)
        if arr.dtype == bool:
            if arr.shape != (self.n,):
                raise ValueError("boolean neuron mask must have shape (N,)")
            return arr
        missing = np.setdiff1d(arr, self.body_ids)
        if len(missing):
            raise ValueError(f"{len(missing)} bodyIds are not in this connectome, e.g. {missing[:3]}")
        return np.isin(self.body_ids, arr)

    def edge_mask(self, pre=None, post=None) -> np.ndarray:
        """Boolean (E,) mask of edges whose source matches `pre` and target matches `post`."""
        return self.neuron_mask(pre)[self.pre] & self.neuron_mask(post)[self.post]

    def group_codes(self, by: str = "flow") -> tuple[np.ndarray, int]:
        """Integer group per neuron and the number of groups. `by` is "flow" or a neurons column."""
        if by == "flow":
            return self.flow.astype(np.int64), len(FLOWS)
        if by not in self.neurons.columns:
            raise ValueError(f"no neuron label column {by!r}; available: {list(self.neurons.columns)}")
        # astype(object) first: a categorical column cannot take a fill value outside its categories
        labels = self.neurons[by].astype(object).fillna("none").astype(str).to_numpy()
        names, codes = np.unique(labels, return_inverse=True)
        return codes.astype(np.int64), len(names)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_arrays(cls, pre, post, count, sign, flow, body_ids=None, neurons=None, min_synapses=1):
        """Build from raw arrays (any edge order). Used for toy graphs and by the loader."""
        pre, post = np.asarray(pre, np.int64), np.asarray(post, np.int64)
        count, sign, flow = np.asarray(count, np.int64), np.array(sign, np.int8), np.array(flow, np.int8)
        n = len(sign)
        body_ids = np.arange(n, dtype=np.int64) if body_ids is None else np.array(body_ids, np.int64)
        order = np.lexsort((post, pre))
        pre, post, count = pre[order], post[order], count[order]
        key = pre * n + post
        if len(key) > 1 and np.any(key[1:] == key[:-1]):
            raise ValueError("duplicate (pre, post) edges")
        if neurons is None:
            neurons = pd.DataFrame({"bodyId": body_ids})
        neurons = neurons.reset_index(drop=True).assign(flow=[FLOWS[i] for i in flow], sign=sign)
        return cls(body_ids, pre.astype(np.int32), post.astype(np.int32), count.astype(np.int32),
                   sign, flow, neurons, int(min_synapses))


def load_connectome(data_dir, min_synapses: int = 1, cache_dir=None, inhibitory=INHIBITORY_NT) -> Connectome:
    """Load the MaleCNS v1.0 Traced cohort from the Janelia flat files in `data_dir`.

    Neurons: every body with status == "Traced", ordered by ascending bodyId.
    Edges: every traced-to-traced connection with at least `min_synapses` synapses.
    The cutoff is applied here, once, before any shuffle.
    """
    data_dir = Path(data_dir)
    cache = None
    if cache_dir:
        h = hashlib.sha256(f"v{LOADER_VERSION}|min{min_synapses}|inh={sorted(inhibitory)}".encode())
        for key in sorted(FILES):                       # source identity: name, size, modification time
            st = (data_dir / FILES[key]).stat()
            h.update(f"|{FILES[key]}|{st.st_size}|{st.st_mtime_ns}".encode())
        cache = Path(cache_dir) / f"male_cns_v1.0_traced_min{min_synapses}_{h.hexdigest()[:12]}"
    if cache is not None and cache.is_dir():
        a = np.load(cache / "arrays.npz")
        neurons = pd.read_parquet(cache / "neurons.parquet")
        return Connectome(a["body_ids"], a["pre"], a["post"], a["count"], a["sign"], a["flow"], neurons, min_synapses)

    ann = pd.read_feather(data_dir / FILES["annotations"], columns=NEURON_COLUMNS + ["status"])
    ann = ann.loc[ann.status.eq("Traced"), NEURON_COLUMNS].sort_values("bodyId").reset_index(drop=True)
    body = ann.bodyId.to_numpy(np.int64)
    if len(body) > 1 and not np.all(np.diff(body) > 0):
        raise ValueError("duplicate Traced bodyIds in the annotations")

    nt = pd.read_feather(data_dir / FILES["neurotransmitters"], columns=["body", "consensus_nt"])
    nt = nt.assign(consensus_nt=normalize_nt(nt.consensus_nt)).drop_duplicates()
    conflict = nt.body[nt.body.duplicated()]
    if len(conflict):
        raise ValueError(f"{conflict.nunique()} bodies have conflicting consensus_nt, e.g. {conflict.iloc[:3].tolist()}")
    ann["consensus_nt"] = nt.set_index("body").consensus_nt.reindex(body).fillna("unknown").to_numpy()

    edges = pd.read_feather(data_dir / FILES["weights"], columns=["body_pre", "body_post", "weight"])
    edges = edges.loc[edges.weight >= min_synapses]
    pre = np.searchsorted(body, edges.body_pre.to_numpy())
    post = np.searchsorted(body, edges.body_post.to_numpy())
    pre_c, post_c = np.minimum(pre, len(body) - 1), np.minimum(post, len(body) - 1)
    inside = (body[pre_c] == edges.body_pre.to_numpy()) & (body[post_c] == edges.body_post.to_numpy())
    if not inside.all():
        raise ValueError(f"{(~inside).sum()} edges touch bodies outside the Traced cohort")

    con = Connectome.from_arrays(pre, post, edges.weight.to_numpy(), sign_from_nt(ann.consensus_nt, inhibitory),
                                 flow_from_superclass(ann.superclass), body, ann, min_synapses)
    if cache is not None:                # write a complete copy aside, then publish it with one rename
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=cache.parent, prefix=cache.name + ".tmp"))
        np.savez(tmp / "arrays.npz", body_ids=con.body_ids, pre=con.pre, post=con.post, count=con.count,
                 sign=con.sign, flow=con.flow)
        con.neurons.to_parquet(tmp / "neurons.parquet")
        try:
            os.rename(tmp, cache)
        except OSError:                  # another job published the same cache first
            shutil.rmtree(tmp, ignore_errors=True)
    return con
