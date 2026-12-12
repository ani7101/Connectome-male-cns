"""Registry of shuffle kinds. Adding a new shuffle method is one decorated function.

    @register("my_shuffle", preserves=("topology", "dale"))
    def my_shuffle(con, ctx, my_param=1.0):
        rng = ctx.rng()
        ...
        return pre, post, weight     # one entry per native edge; weight = signed synapse count

`preserves` names invariants from wiring.checks.INVARIANTS. Every draw is checked against them
(plus the common ones), so a new method cannot silently break what it promises.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

ROLES = {"hub": 0, "draw": 1}


@dataclass(frozen=True)
class Kind:
    name: str
    func: Callable
    preserves: tuple[str, ...]
    summary: str


KINDS: dict[str, Kind] = {}


def register(name: str, *, preserves: tuple[str, ...] = (), summary: str = ""):
    """Decorator that adds a shuffle function to KINDS under `name`."""
    def deco(func):
        if name in KINDS:
            raise ValueError(f"shuffle kind {name!r} is already registered")
        doc = summary or (func.__doc__ or "").strip().split("\n")[0]
        KINDS[name] = Kind(name, func, tuple(preserves), doc)
        return func
    return deco


def kind_id(name: str) -> int:
    """Stable number for a kind name, so seeds do not depend on registration order."""
    return zlib.crc32(name.encode())


@dataclass
class DrawContext:
    """What a shuffle function receives besides the connectome."""

    kind: str
    seed: int
    draw: int
    movable: np.ndarray                         # (E,) bool: edges the shuffle may change
    info: dict = field(default_factory=dict)    # anything the function wants reported in Wiring.meta

    def seed_sequence(self, role: str = "draw") -> np.random.SeedSequence:
        """Independent random stream per (seed, kind, role, draw). The hub stream ignores `draw`."""
        index = self.draw if role == "draw" else 0
        return np.random.SeedSequence([self.seed, kind_id(self.kind), ROLES[role], index])

    def rng(self, role: str = "draw") -> np.random.Generator:
        return np.random.default_rng(self.seed_sequence(role))

    def kernel_seed(self, role: str = "draw") -> int:
        """uint32 seed for numba kernels (they use np.random.seed)."""
        return int(self.seed_sequence(role).generate_state(1, np.uint32)[0])
