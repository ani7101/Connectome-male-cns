"""Frozen data contracts for the modular connectome framework."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse


@dataclass(frozen=True)
class Connectome:
    """Immutable connectome graph and per-neuron metadata."""

    W: scipy.sparse.csr_matrix        # (N, N) signed weights (post x pre)
    neuron_ids: np.ndarray            # (N,) int64 bodyIds
    signs: np.ndarray                 # (N,) int8 (+1 exc, -1 inh, 0 mod/unk)
    regions: np.ndarray               # (N,) str region / superclass
    cell_types: np.ndarray            # (N,) str (e.g. 'KCg-d', 'LPLC2', 'LC10a', 'pC1_a')
    sides: np.ndarray | None = None   # (N,) str ('L', 'R', 'M')
    coords: np.ndarray | None = None  # (N, 3) float32 for Rung 5 proximity
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SimResult:
    """Immutable single-run spiking simulation summary."""

    counts: scipy.sparse.csr_matrix   # (T_bins, N) uint8/int32 binned spike counts
    rates_hz: np.ndarray              # (N,) float32 mean firing rate in stimulus window
    dt_ms: float
    bin_ms: float
    duration_ms: float
    onset_ms: float
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PairedSimResult:
    """Immutable paired stimulus-vs-blank experiment result."""

    stimulus: SimResult
    blank: SimResult
    delta_rates_hz: np.ndarray        # stimulus.rates_hz - blank.rates_hz
    experiment: str
    seed: int
