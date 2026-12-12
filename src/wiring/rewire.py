"""Topology shuffles that keep every neuron's inputs and outputs (ladder rungs 3 and 4).

One move: pick edges A->B and C->D with the same stratum and the same synapse count, and swap
their targets to A->D and C->B. Each neuron keeps its outgoing weight list and its incoming
weight list per source sign; only who connects to whom changes. Moves that would create a self
loop or a duplicate edge are rejected.

Draws use the Besag-Clifford hub scheme. One leg runs from native to a hub, then every draw is
an independent leg from that hub. Every leg makes the same fixed number of attempted moves, and
a rejected attempt still counts as one. Native and draws are then exchangeable, so rank-based
p-values are exact even if the chain has not fully mixed. Use one hub per test: never pool draws
made from different seeds, scopes or settings.
"""
from __future__ import annotations

import hashlib
import numbers
import os
import tempfile
from pathlib import Path

import numpy as np
from numba import njit

from wiring.registry import register
from wiring.report import by_weight_bin

KERNEL_VERSION = 1
MAX_HUBS_IN_MEMORY = 4
_HUBS: dict[str, np.ndarray] = {}   # in-memory hub cache: key -> post array of the hub (oldest evicted)


def swap_groups(stratum: np.ndarray, count: np.ndarray):
    """Edges that may swap with each other: same stratum and same count. stratum < 0 = frozen.

    Returns (live, members, ptr, group_of): group g holds members[ptr[g]:ptr[g+1]].
    """
    if (stratum < -1).any():
        raise ValueError("strata must be >= 0, or -1 for frozen edges")
    live = np.flatnonzero(stratum >= 0)
    radix = int(count.max()) + 1 if len(count) else 1
    if len(live) and (int(stratum.max()) + 1) * radix >= 2**62:
        raise ValueError("too many strata x synapse-count values to pack into int64 keys")
    key = stratum[live].astype(np.int64) * radix + count[live]
    order = np.argsort(key, kind="stable")
    members, ks = live[order].astype(np.int64), key[order]
    new = np.ones(len(ks), bool)
    new[1:] = ks[1:] != ks[:-1]
    ptr = np.append(np.flatnonzero(new), len(ks)).astype(np.int64)
    group_of = np.full(len(stratum), -1, np.int64)
    group_of[members] = np.cumsum(new) - 1
    return live.astype(np.int64), members, ptr, group_of


@njit(cache=True)
def _swap_targets(pre, post, live, members, ptr, group_of, n, n_steps, seed, stats):
    np.random.seed(seed)
    exists = dict()
    for e in range(len(pre)):
        exists[pre[e] * n + post[e]] = 1
    for _ in range(n_steps):
        stats[0] += 1
        e1 = live[np.random.randint(len(live))]
        g = group_of[e1]
        lo, hi = ptr[g], ptr[g + 1]
        if hi - lo < 2:
            stats[1] += 1
            continue
        e2 = members[lo + np.random.randint(hi - lo)]
        a, b, c, d = pre[e1], post[e1], pre[e2], post[e2]
        if e1 == e2 or a == c or b == d or a == d or c == b:
            continue
        if (a * n + d) in exists or (c * n + b) in exists:
            continue
        del exists[a * n + b]
        del exists[c * n + d]
        exists[a * n + d] = 1
        exists[c * n + b] = 1
        post[e1] = d
        post[e2] = b
        stats[2] += 1


def run_leg(pre, post, groups, n: int, n_steps: int, seed: int):
    """One leg of `n_steps` attempted swaps starting from `post`. Returns (new post, stats)."""
    live, members, ptr, group_of = groups
    out = np.array(post, dtype=np.int64)
    stats = np.zeros(3, np.int64)
    if len(live):
        _swap_targets(np.asarray(pre, np.int64), out, live, members, ptr, group_of, n, n_steps, seed, stats)
    return out.astype(np.int32), dict(zip(("attempted", "singleton_group", "accepted"), stats.tolist()))


def _hub_key(con, ctx, stratum, n_steps) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(stratum).tobytes())
    h.update(f"{con.fingerprint}|{ctx.kind}|{ctx.seed}|{n_steps}|v{KERNEL_VERSION}".encode())
    return h.hexdigest()[:24]


def rewire(con, ctx, stratum: np.ndarray, sweeps: float, hub_dir=None):
    """Draw `ctx.draw` of a target-swap null with the given strata (frozen edges = -1)."""
    if isinstance(sweeps, bool) or not (isinstance(sweeps, numbers.Real) and np.isfinite(sweeps) and sweeps > 0):
        raise ValueError(f"sweeps must be a positive number, got {sweeps!r}")
    stratum = np.where(ctx.movable, stratum, -1).astype(np.int64)
    groups = swap_groups(stratum, con.count)
    live, members, ptr, group_of = groups
    n_steps = int(round(sweeps * len(live)))
    key = _hub_key(con, ctx, stratum, n_steps)
    path = Path(hub_dir) / f"hub_{key}.npy" if hub_dir else None
    hub, source = _HUBS.get(key), "memory"
    if hub is None and path is not None and path.exists():
        hub, source = np.load(path), "disk"
    if hub is None:
        hub, hub_stats = run_leg(con.pre, con.post, groups, con.n, n_steps, ctx.kernel_seed("hub"))
        source = "computed"
        ctx.info["hub_leg"] = hub_stats
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.stem + ".", suffix=".tmp")  # unique per writer
            with os.fdopen(fd, "wb") as f:
                np.save(f, hub)
            os.replace(tmp, path)          # atomic: concurrent jobs never read a half-written hub
    _HUBS.pop(key, None)
    _HUBS[key] = hub
    while len(_HUBS) > MAX_HUBS_IN_MEMORY:
        _HUBS.pop(next(iter(_HUBS)))
    post, stats = run_leg(con.pre, hub, groups, con.n, n_steps, ctx.kernel_seed("draw"))

    sizes = np.diff(ptr)
    single = np.zeros(con.n_edges, bool)
    single[members[np.repeat(sizes == 1, sizes)]] = True     # no same-stratum, same-count partner
    ctx.info.update(hub_key=key, hub_source=source, sweeps=sweeps, steps_per_leg=n_steps, draw_leg=stats,
                    frozen_no_partner=by_weight_bin(con.count[live], single[live]))
    return con.pre, post, con.weight


@register("degree", preserves=("dale", "sign_multiset", "out_multiset", "in_multiset_by_sign"))
def degree(con, ctx, sweeps: float = 10.0, hub_dir=None):
    """Swap targets between same-sign, same-count edges: keeps every neuron's totals (rung 3)."""
    stratum = (con.sign[con.pre] > 0).astype(np.int64)
    return rewire(con, ctx, stratum, sweeps, hub_dir)


@register("region", preserves=("dale", "sign_multiset", "out_multiset", "in_multiset_by_sign",
                               "group_pair_budget", "partner_group_multisets"))
def region(con, ctx, sweeps: float = 10.0, group: str = "flow", hub_dir=None):
    """Like degree, but only between edges with the same (source group, target group) (rung 4)."""
    g, ng = con.group_codes(group)
    s = (con.sign[con.pre] > 0).astype(np.int64)
    stratum = (s * ng + g[con.pre]) * ng + g[con.post]
    return rewire(con, ctx, stratum, sweeps, hub_dir)
