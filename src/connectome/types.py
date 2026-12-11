"""Frozen data contracts for the modular connectome framework."""

from dataclasses import dataclass, field
from typing import Any, ClassVar, NoReturn

import numpy as np
import scipy.sparse


class FrozenDict(dict[Any, Any]):
    """Picklable read-only dict wrapper for frozen contract metadata."""

    def _immutable(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise TypeError(f"{type(self).__name__} is immutable")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _immutable

    def __reduce__(self) -> tuple[type["FrozenDict"], tuple[dict[Any, Any]]]:
        return (type(self), (dict(self),))


def _freeze_array(arr: np.ndarray) -> np.ndarray:
    """Return a contiguous read-only array backed by immutable bytes."""
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(arr).__name__}")
    if arr.dtype == object or arr.dtype.hasobject:
        if arr.dtype == object and all(isinstance(x, str) for x in arr.flat):
            arr = arr.astype(np.str_)
        else:
            raise TypeError("Unsupported object-dtype numpy.ndarray")
    return np.ndarray(arr.shape, dtype=arr.dtype, buffer=arr.tobytes(order="C"))


def _array_header(arr: np.ndarray) -> np.ndarray:
    """Share only the immutable bytes of a normalized snapshot."""
    return np.ndarray(arr.shape, dtype=arr.dtype, buffer=arr.base)


def _block_if_frozen(method_name: str) -> Any:
    super_method = getattr(scipy.sparse.csr_matrix, method_name)

    def _wrapped(self: "FrozenCSRMatrix", *args: Any, **kwargs: Any) -> Any:
        if getattr(self, "_frozen", False):
            raise TypeError(f"{type(self).__name__} is immutable")
        return super_method(self, *args, **kwargs)

    _wrapped.__name__ = method_name
    return _wrapped


class FrozenCSRMatrix(scipy.sparse.csr_matrix):
    """Canonical, structurally immutable, bytes-backed CSR matrix."""

    def __init__(
        self, arg1: Any, shape: tuple[int, int] | None = None,
        dtype: Any = None, copy: bool = False, *, maxprint: int | None = None,
    ) -> None:
        super().__init__(arg1, shape=shape, dtype=dtype, copy=True)
        if maxprint is not None:
            self.maxprint = maxprint
        super().sum_duplicates()
        super().eliminate_zeros()
        super().sort_indices()
        self.data = _freeze_array(self.data)
        self.indices = _freeze_array(self.indices)
        self.indptr = _freeze_array(self.indptr)
        object.__setattr__(self, "_frozen", True)

    def __getattribute__(self, name: str) -> Any:
        value = super().__getattribute__(name)
        if name in ("data", "indices", "indptr") and getattr(self, "_frozen", False):
            return _array_header(value)
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_frozen", False):
            raise TypeError(f"{type(self).__name__} is immutable")
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if getattr(self, "_frozen", False):
            raise TypeError(f"{type(self).__name__} is immutable")
        super().__delattr__(name)

    for _m in ("resize", "eliminate_zeros", "prune", "setdiag",
               "__setitem__", "__iadd__", "__isub__", "__imul__", "__itruediv__"):
        locals()[_m] = _block_if_frozen(_m)
    del _m

    def sum_duplicates(self) -> None:
        if not getattr(self, "_frozen", False):
            super().sum_duplicates()
        elif not self.has_canonical_format:
            raise TypeError(f"{type(self).__name__} is immutable")

    def sort_indices(self) -> None:
        if not getattr(self, "_frozen", False):
            super().sort_indices()
        elif not self.has_sorted_indices:
            raise TypeError(f"{type(self).__name__} is immutable")

    def check_format(self, full_check: bool = True) -> None:
        # SciPy may replace index buffers even during validation.
        if getattr(self, "_frozen", False):
            self.copy().check_format(full_check=full_check)
        else:
            super().check_format(full_check=full_check)

    def copy(self) -> scipy.sparse.csr_matrix:
        out = scipy.sparse.csr_matrix(
            (self.data.copy(), self.indices.copy(), self.indptr.copy()),
            shape=self.shape, dtype=self.dtype, copy=False,
        )
        out.has_canonical_format = self.has_canonical_format
        out.has_sorted_indices = self.has_sorted_indices
        return out

    def astype(self, dtype: Any, casting: str = "unsafe", copy: bool = True) -> scipy.sparse.csr_matrix:
        return self.copy().astype(dtype, casting=casting, copy=copy)

    def _binopt(self, other: Any, op: str) -> scipy.sparse.csr_matrix:
        return self.copy()._binopt(other, op)

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), ((self.data, self.indices, self.indptr), self.shape))


def _freeze_meta_value(val: Any, array_fn=_freeze_array) -> Any:
    """Recursively freeze metadata values into immutable equivalents."""
    if isinstance(val, dict):
        return FrozenDict({_freeze_meta_value(k, array_fn): _freeze_meta_value(v, array_fn) for k, v in val.items()})
    if isinstance(val, (list, tuple)):
        return tuple(_freeze_meta_value(item, array_fn) for item in val)
    if isinstance(val, (set, frozenset)):
        return frozenset(_freeze_meta_value(item, array_fn) for item in val)
    if isinstance(val, np.ndarray):
        return array_fn(val)
    if isinstance(val, scipy.sparse.csr_matrix):
        return val if isinstance(val, FrozenCSRMatrix) else FrozenCSRMatrix(val)
    if isinstance(val, np.void):
        raise TypeError("Unsupported metadata value of type np.void")
    if isinstance(val, (str, int, float, bool, bytes, type(None), np.generic)):
        return val
    raise TypeError(f"Unsupported metadata value of type {type(val).__name__}")


def _freeze_meta(meta: dict[Any, Any]) -> FrozenDict:
    if not isinstance(meta, dict):
        raise TypeError(f"Expected dict metadata, got {type(meta).__name__}")
    return _freeze_meta_value(meta)


class _FrozenContract:
    """Mixin freezing CSR, array, and metadata payloads on init and unpickle."""

    _csr_fields: ClassVar[tuple[str, ...]] = ()
    _array_fields: ClassVar[tuple[str, ...]] = ()
    _opt_array_fields: ClassVar[tuple[str, ...]] = ()
    _has_meta: ClassVar[bool] = False

    def __getattribute__(self, name: str) -> Any:
        value = super().__getattribute__(name)
        if isinstance(value, np.ndarray):
            return _array_header(value)
        if name == "meta":
            return _freeze_meta_value(value, _array_header)
        return value

    def __post_init__(self) -> None:
        self._freeze_fields()

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._freeze_fields()

    def _freeze_fields(self) -> None:
        for attr in self._csr_fields:
            val = vars(self)[attr]
            if not isinstance(val, FrozenCSRMatrix) or not isinstance(val.data.base, bytes):
                object.__setattr__(self, attr, FrozenCSRMatrix(val))
        for attr in self._array_fields:
            object.__setattr__(self, attr, _freeze_array(vars(self)[attr]))
        for attr in self._opt_array_fields:
            if (val := vars(self)[attr]) is not None:
                object.__setattr__(self, attr, _freeze_array(val))
        if self._has_meta:
            object.__setattr__(self, "meta", _freeze_meta(vars(self)["meta"]))


@dataclass(frozen=True)
class Connectome(_FrozenContract):
    """Immutable connectome graph and per-neuron metadata."""

    W: scipy.sparse.csr_matrix        # (N, N) signed weights (post x pre)
    neuron_ids: np.ndarray            # (N,) int64 bodyIds
    signs: np.ndarray                 # (N,) int8 (+1 exc, -1 inh, 0 mod/unk)
    regions: np.ndarray               # (N,) str region / superclass
    cell_types: np.ndarray            # (N,) str (e.g. 'KCg-d', 'LPLC2', 'LC10a', 'pC1_a')
    sides: np.ndarray | None = None   # (N,) str ('L', 'R', 'M')
    coords: np.ndarray | None = None  # (N, 3) float32 for Rung 5 proximity
    meta: dict[str, Any] = field(default_factory=dict)

    _csr_fields: ClassVar[tuple[str, ...]] = ("W",)
    _array_fields: ClassVar[tuple[str, ...]] = ("neuron_ids", "signs", "regions", "cell_types")
    _opt_array_fields: ClassVar[tuple[str, ...]] = ("sides", "coords")
    _has_meta: ClassVar[bool] = True


@dataclass(frozen=True)
class SimResult(_FrozenContract):
    """Immutable single-run spiking simulation summary."""

    counts: scipy.sparse.csr_matrix   # (T_bins, N) uint8/int32 binned spike counts
    rates_hz: np.ndarray              # (N,) float32 mean firing rate in stimulus window
    dt_ms: float
    bin_ms: float
    duration_ms: float
    onset_ms: float
    meta: dict[str, Any] = field(default_factory=dict)

    _csr_fields: ClassVar[tuple[str, ...]] = ("counts",)
    _array_fields: ClassVar[tuple[str, ...]] = ("rates_hz",)
    _has_meta: ClassVar[bool] = True


@dataclass(frozen=True)
class PairedSimResult(_FrozenContract):
    """Immutable paired stimulus-vs-blank experiment result."""

    stimulus: SimResult
    blank: SimResult
    delta_rates_hz: np.ndarray        # stimulus.rates_hz - blank.rates_hz
    experiment: str
    seed: int

    _array_fields: ClassVar[tuple[str, ...]] = ("delta_rates_hz",)
