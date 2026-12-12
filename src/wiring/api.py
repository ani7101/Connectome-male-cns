"""The one entry point: shuffle_wiring(con, kind, seed=..., draw=...) -> Wiring."""
from __future__ import annotations

import hashlib
import json
import operator
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from wiring.checks import INVARIANTS, Edges, run_checks
from wiring.registry import KINDS, DrawContext
from wiring.report import by_weight_bin

INT32_MAX = np.iinfo(np.int32).max


class ShuffleCheckError(RuntimeError):
    """A draw broke an invariant its kind promises, or returned malformed edges."""


@dataclass(eq=False)
class Wiring:
    """A (possibly shuffled) wiring.

    W[i, j] = signed synapse count from neuron i (pre) to neuron j (post), scipy CSR, int32.
    Row and column i both mean body_ids[i]. Multiply by the simulator's per-synapse weight once.
    """

    W: sp.csr_matrix
    body_ids: np.ndarray
    kind: str
    seed: int
    draw: int
    params: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def edges(self) -> pd.DataFrame:
        """One row per connection: pre_body, post_body, weight (signed synapse count)."""
        coo = self.W.tocoo()
        return pd.DataFrame({"pre_body": self.body_ids[coo.row], "post_body": self.body_ids[coo.col],
                             "weight": coo.data})

    def save(self, path) -> None:
        header = dict(kind=self.kind, seed=self.seed, draw=self.draw, params=self.params, meta=self.meta)
        np.savez_compressed(path, data=self.W.data, indices=self.W.indices, indptr=self.W.indptr,
                            shape=np.array(self.W.shape), body_ids=self.body_ids,
                            header=np.array(json.dumps(header, default=str)))

    @classmethod
    def load(cls, path) -> "Wiring":
        path = Path(path)
        if not path.exists() and path.with_name(path.name + ".npz").exists():
            path = path.with_name(path.name + ".npz")       # save() adds .npz when the name lacks it
        z = np.load(path)
        h = json.loads(str(z["header"]))
        W = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
        return cls(W, z["body_ids"], h["kind"], h["seed"], h["draw"], h["params"], h["meta"])


def list_kinds() -> pd.DataFrame:
    """Registered shuffle kinds and the invariants each one promises."""
    return pd.DataFrame([(k.name, k.summary, ", ".join(k.preserves)) for k in KINDS.values()],
                        columns=["kind", "summary", "preserves"])


def shuffle_wiring(con, kind: str, *, seed: int = 0, draw: int = 0, scope=None, check: bool = True,
                   **params) -> Wiring:
    """Return draw number `draw` of shuffle `kind`.

    seed:  fixes the whole family of draws (keep it constant for a study).
    draw:  which member of the family (0, 1, 2, ...). Same (kind, seed, draw, scope, params) = same wiring.
    scope: None (whole brain), {"pre": sel, "post": sel} with sel as in Connectome.neuron_mask, or a
           boolean mask over native edges. Only the selected native connections may change; the rest
           stay native. Topology kinds may move a selected connection to a target that another
           selected connection had (with a dict scope that target is always inside the post set).
    params: kind-specific options, e.g. sweeps=10 for degree/region, group="superclass" for region.
    """
    if kind not in KINDS:
        raise KeyError(f"unknown shuffle kind {kind!r}; registered: {sorted(KINDS)}")
    k = KINDS[kind]
    unknown = set(k.preserves) - set(INVARIANTS)
    if unknown:
        raise ValueError(f"kind {kind!r} promises unknown invariants {sorted(unknown)}")
    seed, draw = operator.index(seed), operator.index(draw)     # rejects 1.5, accepts numpy ints
    if seed < 0 or draw < 0:
        raise ValueError("seed and draw must be non-negative integers")

    movable = (con.pre != con.post) & _scope_mask(con, scope)
    movable.setflags(write=False)
    ctx = DrawContext(kind, seed, draw, movable)
    t0 = time.perf_counter()
    pre, post, w = _validated(con, kind, k.func(con, ctx, **params))
    t_shuffle = time.perf_counter() - t0

    order = np.lexsort((post, pre))
    e = Edges(pre[order], post[order], w[order])
    checks = run_checks(con, e, k.preserves, movable, params) if check else {}
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ShuffleCheckError(f"{kind} draw {draw} broke {failed}")

    indptr = np.zeros(con.n + 1, np.int64)
    np.cumsum(np.bincount(e.pre, minlength=con.n), out=indptr[1:])
    W = sp.csr_matrix((e.weight, e.post, indptr), shape=(con.n, con.n))
    meta = dict(n_neurons=con.n, n_edges=con.n_edges, min_synapses=con.min_synapses,
                connectome=con.fingerprint, scope=_describe(scope),
                movable_edges=int(movable.sum()), movable_digest=hashlib.sha256(np.packbits(movable)).hexdigest()[:16],
                preserves=list(checks), checks_passed=bool(checks) or None, seconds=round(t_shuffle, 3),
                changed=_changed(con, e), inputs=_input_change(con, e), **ctx.info)
    return Wiring(W, con.body_ids, kind, seed, draw, {k_: _plain(v) for k_, v in params.items()}, meta)


def _validated(con, kind, out):
    """Integer arrays of one entry per native edge, endpoints in range, nonzero int32 weights."""
    try:
        pre, post, w = (np.asarray(a) for a in out)
    except (TypeError, ValueError) as exc:
        raise ShuffleCheckError(f"{kind} must return (pre, post, weight)") from exc
    for name, a in (("pre", pre), ("post", post), ("weight", w)):
        if a.dtype.kind not in "iu":
            raise ShuffleCheckError(f"{kind} returned non-integer {name} ({a.dtype})")
        if a.shape != (con.n_edges,):
            raise ShuffleCheckError(f"{kind} returned {name} of shape {a.shape}, expected ({con.n_edges},)")
    if con.n_edges:
        if min(pre.min(), post.min()) < 0 or max(pre.max(), post.max()) >= con.n:
            raise ShuffleCheckError(f"{kind} returned an endpoint outside 0..{con.n - 1}")
        if (w == 0).any() or np.abs(w.astype(np.int64)).max() > INT32_MAX:
            raise ShuffleCheckError(f"{kind} returned a zero or out-of-range weight")
    return pre.astype(np.int32), post.astype(np.int32), w.astype(np.int32)


def _scope_mask(con, scope) -> np.ndarray:
    if scope is None:
        return np.ones(con.n_edges, bool)
    if isinstance(scope, dict):
        extra = set(scope) - {"pre", "post"}
        if extra:
            raise ValueError(f"scope keys must be 'pre' and/or 'post', got {sorted(extra)}")
        return con.edge_mask(scope.get("pre"), scope.get("post"))
    mask = np.asarray(scope)
    if mask.dtype != bool or mask.shape != (con.n_edges,):
        raise ValueError("scope must be None, a dict, or a boolean mask over native edges")
    return mask.copy()


def _describe(scope):
    if scope is None or isinstance(scope, dict):
        return json.loads(json.dumps(scope, default=lambda v: f"<{len(v)} values>" if hasattr(v, "__len__") else str(v)))
    return "edge mask"


def _changed(con, e) -> dict:
    """Native connections no longer present with the same signed weight, per synapse-count bin.

    Compared by (pre, post) coordinates, so relabelling equal edges does not count as change.
    """
    key = e.pre.astype(np.int64) * con.n + e.post
    native = con.pre.astype(np.int64) * con.n + con.post
    if not len(key):
        return by_weight_bin(con.count, np.ones(con.n_edges, bool))
    pos = np.clip(np.searchsorted(key, native), 0, len(key) - 1)
    same = (key[pos] == native) & (e.weight[pos] == con.weight)
    return by_weight_bin(con.count, ~same)


def _input_change(con, e) -> dict:
    """Fraction of neurons whose total excitatory / inhibitory input or total output changed."""
    def totals(pre, post, w):
        w = w.astype(np.int64)
        exc = np.bincount(post, weights=np.where(w > 0, w, 0), minlength=con.n)
        inh = np.bincount(post, weights=np.where(w < 0, -w, 0), minlength=con.n)
        out = np.bincount(pre, weights=np.abs(w), minlength=con.n)
        return exc, inh, out
    a, b = totals(con.pre, con.post, con.weight), totals(e.pre, e.post, e.weight)
    names = ("exc_input_changed_frac", "inh_input_changed_frac", "output_changed_frac")
    return {name: round(float((x != y).mean()), 4) for name, x, y in zip(names, a, b)}


def _plain(v):
    return str(v) if isinstance(v, Path) else v
