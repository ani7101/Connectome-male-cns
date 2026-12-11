"""Frozen data contracts for the modular connectome framework."""

import copy
from dataclasses import dataclass, field
from typing import Any, NoReturn

import numpy as np
import scipy.sparse


class FrozenDict(dict[Any, Any]):
    """Picklable read-only dict wrapper for frozen contract metadata."""

    def _immutable(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise TypeError(f"{type(self).__name__} is immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable
    __ior__ = _immutable

    def __reduce__(self) -> tuple[type["FrozenDict"], tuple[dict[Any, Any]]]:
        return (type(self), (dict(self),))


def _freeze_array(arr: np.ndarray, *, copy_data: bool = True) -> np.ndarray:
    frozen = np.array(arr, copy=True) if copy_data else arr
    frozen.setflags(write=False)
    return frozen


def _freeze_csr(
    mat: scipy.sparse.csr_matrix, *, copy_data: bool = True
) -> scipy.sparse.csr_matrix:
    frozen = mat.copy() if copy_data else mat
    frozen.data.setflags(write=False)
    frozen.indices.setflags(write=False)
    frozen.indptr.setflags(write=False)
    return frozen


def _freeze_meta(meta: dict[Any, Any]) -> FrozenDict:
    copied = copy.deepcopy(dict(meta))
    return FrozenDict(
        {
            key: _freeze_meta(val) if isinstance(val, dict) else val
            for key, val in copied.items()
        }
    )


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

    def __post_init__(self) -> None:
        self._freeze_fields(copy_data=True)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._freeze_fields(copy_data=False)

    def _freeze_fields(self, *, copy_data: bool) -> None:
        object.__setattr__(self, "W", _freeze_csr(self.W, copy_data=copy_data))
        for attr in ("neuron_ids", "signs", "regions", "cell_types"):
            object.__setattr__(
                self, attr, _freeze_array(getattr(self, attr), copy_data=copy_data)
            )
        for opt_attr in ("sides", "coords"):
            val = getattr(self, opt_attr)
            if val is not None:
                object.__setattr__(
                    self, opt_attr, _freeze_array(val, copy_data=copy_data)
                )
        if copy_data or not isinstance(self.meta, FrozenDict):
            object.__setattr__(self, "meta", _freeze_meta(self.meta))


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

    def __post_init__(self) -> None:
        self._freeze_fields(copy_data=True)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._freeze_fields(copy_data=False)

    def _freeze_fields(self, *, copy_data: bool) -> None:
        object.__setattr__(
            self, "counts", _freeze_csr(self.counts, copy_data=copy_data)
        )
        object.__setattr__(
            self, "rates_hz", _freeze_array(self.rates_hz, copy_data=copy_data)
        )
        if copy_data or not isinstance(self.meta, FrozenDict):
            object.__setattr__(self, "meta", _freeze_meta(self.meta))


@dataclass(frozen=True)
class PairedSimResult:
    """Immutable paired stimulus-vs-blank experiment result."""

    stimulus: SimResult
    blank: SimResult
    delta_rates_hz: np.ndarray        # stimulus.rates_hz - blank.rates_hz
    experiment: str
    seed: int

    def __post_init__(self) -> None:
        self._freeze_fields(copy_data=True)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._freeze_fields(copy_data=False)

    def _freeze_fields(self, *, copy_data: bool) -> None:
        object.__setattr__(
            self,
            "delta_rates_hz",
            _freeze_array(self.delta_rates_hz, copy_data=copy_data),
        )
