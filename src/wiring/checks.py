"""Invariant checks. Every draw is checked against COMMON plus what its kind promises.

Each check compares the native connectome `con` with a shuffled edge list `e` (sorted by
(pre, post)) and returns True when the property is exactly preserved.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Edges(NamedTuple):
    pre: np.ndarray
    post: np.ndarray
    weight: np.ndarray   # signed synapse count


COMMON = ("edge_count", "no_duplicates", "count_multiset", "frozen_unchanged")


def _same_multiset(a_cols, b_cols) -> bool:
    """True when the rows (zip of columns) of a and b are the same multiset."""
    if len(a_cols) != len(b_cols) or len({len(c) for c in (*a_cols, *b_cols)}) > 1:
        raise ValueError("multiset comparison needs the same columns, all of one length")
    oa, ob = np.lexsort(a_cols[::-1]), np.lexsort(b_cols[::-1])
    return all(np.array_equal(x[oa], y[ob]) for x, y in zip(a_cols, b_cols))


def edge_count(con, e, movable, params):
    return len(e.pre) == con.n_edges


def no_duplicates(con, e, movable, params):
    key = e.pre.astype(np.int64) * con.n + e.post
    return bool(np.all(key[1:] > key[:-1]))


def count_multiset(con, e, movable, params):
    """The list of synapse counts (ignoring sign) is unchanged."""
    return np.array_equal(np.sort(np.abs(e.weight)), np.sort(con.count))


def frozen_unchanged(con, e, movable, params):
    """Autapses and edges outside the scope keep their place and value; no new autapse appears."""
    fixed = ~movable
    key = e.pre.astype(np.int64) * con.n + e.post
    want = con.pre[fixed].astype(np.int64) * con.n + con.post[fixed]
    if len(want):
        if not len(key):
            return False
        pos = np.clip(np.searchsorted(key, want), 0, len(key) - 1)
        if not (np.array_equal(key[pos], want) and np.array_equal(e.weight[pos], con.weight[fixed])):
            return False
    return int((e.pre == e.post).sum()) == int((con.pre == con.post).sum())


def identical(con, e, movable, params):
    return (np.array_equal(e.pre, con.pre) and np.array_equal(e.post, con.post)
            and np.array_equal(e.weight, con.weight))


def topology(con, e, movable, params):
    """Same set of connections (who connects to whom)."""
    return np.array_equal(e.pre, con.pre) and np.array_equal(e.post, con.post)


def signed_multiset(con, e, movable, params):
    """The list of signed weights is unchanged (global E and I counts and mass)."""
    return np.array_equal(np.sort(e.weight), np.sort(con.weight))


def dale(con, e, movable, params):
    """Every connection carries the sign of its presynaptic neuron."""
    return bool(np.all(np.sign(e.weight) == con.sign[e.pre]))


def sign_multiset(con, e, movable, params):
    """Per source sign, the list of synapse counts is unchanged."""
    return _same_multiset([con.sign[con.pre], con.count], [con.sign[e.pre], np.abs(e.weight)])


def out_multiset(con, e, movable, params):
    """Each neuron keeps its list of outgoing weights (so out-degree and out-strength)."""
    return _same_multiset([con.pre, con.weight], [e.pre, e.weight])


def in_multiset_by_sign(con, e, movable, params):
    """Each neuron keeps its list of incoming weights per source sign (in-degree, E and I input)."""
    return _same_multiset([con.post, con.sign[con.pre], con.weight], [e.post, con.sign[e.pre], e.weight])


def group_pair_budget(con, e, movable, params):
    """Per (source sign, source group, target group): same list of weights (counts and mass)."""
    g, _ = con.group_codes(params.get("group", "flow"))
    s0, s1 = con.sign[con.pre], con.sign[e.pre]
    return _same_multiset([s0, g[con.pre], g[con.post], con.weight], [s1, g[e.pre], g[e.post], e.weight])


def partner_group_multisets(con, e, movable, params):
    """Each neuron keeps its weights per partner group, on both the output and the input side."""
    g, _ = con.group_codes(params.get("group", "flow"))
    out_ok = _same_multiset([con.pre, g[con.post], con.weight], [e.pre, g[e.post], e.weight])
    in_ok = _same_multiset([con.post, con.sign[con.pre], g[con.pre], con.weight],
                           [e.post, con.sign[e.pre], g[e.pre], e.weight])
    return out_ok and in_ok


INVARIANTS = {f.__name__: f for f in (
    edge_count, no_duplicates, count_multiset, frozen_unchanged, identical, topology, signed_multiset,
    dale, sign_multiset, out_multiset, in_multiset_by_sign, group_pair_budget, partner_group_multisets)}


def run_checks(con, e: Edges, preserves, movable, params) -> dict[str, bool]:
    names = list(COMMON) + [p for p in preserves if p not in COMMON]
    return {name: bool(INVARIANTS[name](con, e, movable, params)) for name in names}
