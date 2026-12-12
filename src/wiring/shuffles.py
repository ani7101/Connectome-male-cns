"""Weight shuffles: every connection stays where it is, only the synapse counts move.

They differ only in which edges may trade counts with each other (one "group").
"""
from __future__ import annotations

import numpy as np

from wiring.registry import register


def permute_within(groups: np.ndarray, values: np.ndarray, movable: np.ndarray,
                   rng: np.random.Generator) -> np.ndarray:
    """Uniformly random permutation of `values` among movable edges with the same group.

    Edges that are not movable keep their value.
    """
    out = np.array(values, copy=True)
    idx = np.flatnonzero(movable)
    slots = idx[np.argsort(groups[idx], kind="stable")]       # each group's positions, in order
    shuffled = idx[rng.permutation(len(idx))]                  # uniform random order ...
    order = shuffled[np.argsort(groups[shuffled], kind="stable")]  # ... kept within each group
    out[slots] = values[order]
    return out


@register("native", preserves=("identical",))
def native(con, ctx):
    """The native wiring, unchanged (baseline)."""
    return con.pre, con.post, con.weight


@register("full", preserves=("topology", "signed_multiset"))
def full(con, ctx):
    """Permute signed weights across all connections. Breaks Dale's law (ladder rung 1)."""
    groups = np.zeros(con.n_edges, np.int64)
    return con.pre, con.post, permute_within(groups, con.weight, ctx.movable, ctx.rng())


@register("sign", preserves=("topology", "dale", "sign_multiset"))
def sign(con, ctx):
    """Permute synapse counts among connections whose sources share a sign (ladder rung 2)."""
    src_sign = con.sign[con.pre]
    count = permute_within(src_sign.astype(np.int64), con.count, ctx.movable, ctx.rng())
    return con.pre, con.post, (src_sign * count).astype(np.int32)


@register("within_neuron", preserves=("topology", "dale", "sign_multiset", "out_multiset"))
def within_neuron(con, ctx):
    """Permute each neuron's outgoing synapse counts among its own targets (the "gentle" shuffle)."""
    count = permute_within(con.pre.astype(np.int64), con.count, ctx.movable, ctx.rng())
    return con.pre, con.post, (con.sign[con.pre] * count).astype(np.int32)
