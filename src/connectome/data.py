"""Layer 1A: Connectome loading, binary adapters, NPZ caching, masks, and synthetic fixtures."""

from __future__ import annotations

import json, logging, os, re, tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from connectome.types import Connectome

logger = logging.getLogger(__name__)

_EDGE_COLS = {"pre": ("pre", "bodyId_pre", "pre_id", "source"), "post": ("post", "bodyId_post", "post_id", "target"), "weight": ("weight", "synapses", "n_synapses", "count")}
_NEURON_COLS = {
    "neuron_id": ("neuron_id", "bodyId", "body_id", "id"), "sign": ("sign", "nt_sign", "ntsign"),
    "region": ("region", "superclass", "roi"), "cell_type": ("cell_type", "type", "celltype"),
    "side": ("side", "hemisphere"), "x": ("x", "soma_x", "pos_x"), "y": ("y", "soma_y", "pos_y"), "z": ("z", "soma_z", "pos_z"),
}
_SIDE_MAP = np.array(["U", "L", "R", "M"], dtype="U1")
_SYNTH_SLOTS = (
    ("OL", "LPLC2", 1), ("OL", "LC10a", 1), ("OL", "OL_IN", -1), ("AL", "ORN_vinegar", 1), ("AL", "AL_IN", -1),
    ("MB", "KCg-d", 1), ("MB", "KCg-m", 1), ("MB", "MBON", 1), ("MB", "MB_MOD", 0), ("LH", "pC1_a", 1),
    ("LH", "LH_IN", -1), ("CX", "CX_PN", 1), ("CX", "CX_IN", -1), ("CX", "CX_MOD", 0),
    ("VNC", "DN_escape", 1), ("VNC", "DN_approach", 1), ("VNC", "VNC_IN", -1), ("MB", "KCg-d", 1),
)
_CENTERS = {"OL": (0.0, 0.0, 0.0), "AL": (40.0, 0.0, 0.0), "MB": (80.0, 20.0, 0.0), "LH": (80.0, -20.0, 0.0), "CX": (110.0, 0.0, 20.0), "VNC": (160.0, 0.0, -20.0)}
_PATHWAYS = {"OL": ("VNC", "LH", "OL"), "AL": ("MB", "LH", "AL"), "MB": ("MB", "LH", "VNC"), "LH": ("VNC", "LH"), "CX": ("VNC", "CX"), "VNC": ("VNC",)}


def _read_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing table file: {path}")
    readers = {".csv": pd.read_csv, ".parquet": pd.read_parquet, ".feather": pd.read_feather}
    if (ext := path.suffix.lower()) not in readers:
        raise ValueError(f"Unsupported table extension {ext!r} for {path}")
    return readers[ext](path)


def _resolve_cols(df: pd.DataFrame, defaults: dict[str, tuple[str, ...]], required: set[str], col_map: dict[str, str] | None) -> dict[str, str]:
    resolved, overrides, cols = {}, col_map or {}, set(df.columns)
    for key, cands in defaults.items():
        if key in overrides:
            if overrides[key] not in cols:
                raise ValueError(f"Mapped column {overrides[key]!r} for {key!r} not found in {sorted(cols)}")
            resolved[key] = overrides[key]
        elif (hit := next((c for c in cands if c in cols), None)) is not None:
            resolved[key] = hit
        elif key in required:
            raise ValueError(f"Missing required column {key!r}; tried {cands}, found {sorted(cols)}")
    return resolved


def _finalize(post_idx: np.ndarray, pre_idx: np.ndarray, abs_w: np.ndarray, neuron_ids: np.ndarray, signs: np.ndarray, regions: np.ndarray, cell_types: np.ndarray, sides: np.ndarray | None, coords: np.ndarray | None, meta: dict[str, Any], label: str) -> Connectome:
    n = len(neuron_ids)
    s = np.asarray(signs, dtype=np.float32)
    signs_i8 = np.where(s > 0.2, 1, np.where(s < -0.2, -1, 0)).astype(np.int8)
    W = sp.csr_matrix(((abs_w.astype(np.float32) * signs_i8[pre_idx]).astype(np.float32), (post_idx, pre_idx)), shape=(n, n), dtype=np.float32)
    W.eliminate_zeros()
    conn = Connectome(W=W, neuron_ids=neuron_ids, signs=signs_i8, regions=regions, cell_types=cell_types, sides=sides, coords=coords, meta=meta)
    logger.info("%s: N=%d neurons, nnz=%d edges, signs(+1/-1/0)=(%d/%d/%d)", label, n, conn.W.nnz, int((signs_i8 > 0).sum()), int((signs_i8 < 0).sum()), int((signs_i8 == 0).sum()))
    return conn


def load_connectome(edges_path: str | Path, neurons_path: str | Path, min_synapses: int = 5, col_map: dict[str, str] | None = None) -> Connectome:
    """Load tabular edge and neuron files (.csv/.parquet/.feather) into a Connectome."""
    edges_df, neurons_df = _read_table(Path(edges_path)), _read_table(Path(neurons_path))
    e_cols = _resolve_cols(edges_df, _EDGE_COLS, {"pre", "post", "weight"}, col_map)
    n_cols = _resolve_cols(neurons_df, _NEURON_COLS, {"neuron_id", "sign", "region", "cell_type"}, col_map)
    logger.debug("Resolved edge columns=%s, neuron columns=%s", e_cols, n_cols)
    neuron_ids = neurons_df[n_cols["neuron_id"]].to_numpy(dtype=np.int64)
    id_index = pd.Index(neuron_ids)
    if not id_index.is_unique:
        raise ValueError("Duplicate neuron_id entries in neurons table")
    sides = neurons_df[n_cols["side"]].fillna("U").astype(str).to_numpy() if "side" in n_cols else None
    coords = neurons_df[[n_cols["x"], n_cols["y"], n_cols["z"]]].to_numpy(dtype=np.float32) if all(k in n_cols for k in ("x", "y", "z")) else None
    raw_w = edges_df[e_cols["weight"]].to_numpy(dtype=np.float32)
    keep = np.abs(raw_w) >= min_synapses
    logger.info("Filtered edges (min_synapses=%d): kept %d / %d rows", min_synapses, int(keep.sum()), len(raw_w))
    pre_idx = id_index.get_indexer(edges_df[e_cols["pre"]].to_numpy(dtype=np.int64)[keep])
    post_idx = id_index.get_indexer(edges_df[e_cols["post"]].to_numpy(dtype=np.int64)[keep])
    weights, valid = np.abs(raw_w[keep]), (pre_idx >= 0) & (post_idx >= 0)
    if not np.all(valid):
        logger.warning("Dropping %d edges with missing pre/post neuron IDs", int((~valid).sum()))
        pre_idx, post_idx, weights = pre_idx[valid], post_idx[valid], weights[valid]
    return _finalize(post_idx, pre_idx, weights, neuron_ids, neurons_df[n_cols["sign"]].to_numpy(), neurons_df[n_cols["region"]].fillna("unknown").astype(str).to_numpy(), neurons_df[n_cols["cell_type"]].fillna("unknown").astype(str).to_numpy(), sides, coords, {"source": "table", "min_synapses": int(min_synapses)}, "load_connectome")


def load_binary_connectome(data_dir: str | Path, min_synapses: int = 5) -> Connectome:
    """Load MaleCNS flat binary files (meta.json, neurons.bin, graph_w*.bin, ntsign.bin)."""
    root = Path(data_dir)
    for req in ("meta.json", "neurons.bin", "ntsign.bin"):
        if not (root / req).is_file():
            raise FileNotFoundError(f"Missing binary connectome file: {root / req}")
    meta = json.loads((root / "meta.json").read_text())
    n, min_w = int(meta["N"]), int(meta.get("minWeight", 3))
    graph_path = root / f"graph_w{min_w}.bin"
    if not graph_path.is_file():
        raise FileNotFoundError(f"Missing binary graph file: {graph_path}")
    nb, gb, signs_raw = (root / "neurons.bin").read_bytes(), graph_path.read_bytes(), np.fromfile(root / "ntsign.bin", dtype=np.float32)
    if len(nb) != 8 + n * 33:
        raise ValueError(f"Unexpected neurons.bin size {len(nb)} for N={n}")
    if len(signs_raw) != n:
        raise ValueError(f"Unexpected ntsign.bin length {len(signs_raw)} != N={n}")
    edge_count = int(np.frombuffer(gb, dtype=np.uint32, count=2, offset=0)[1])
    if len(gb) != 8 + (n + 1) * 4 + edge_count * 6:
        raise ValueError(f"Unexpected {graph_path.name} size {len(gb)} for N={n}, E={edge_count}")
    body_ids = np.frombuffer(nb, dtype=np.int64, count=n, offset=8).copy()
    coords = np.frombuffer(nb, dtype=np.float32, count=n * 3, offset=8 + n * 8).reshape(n, 3).copy()
    sc, side_idx = np.frombuffer(nb, dtype=np.uint8, count=n, offset=8 + n * 31), np.frombuffer(nb, dtype=np.uint8, count=n, offset=8 + n * 32)
    indptr = np.frombuffer(gb, dtype=np.uint32, count=n + 1, offset=8)
    indices = np.frombuffer(gb, dtype=np.uint32, count=edge_count, offset=8 + (n + 1) * 4)
    weights = np.frombuffer(gb, dtype=np.uint16, count=edge_count, offset=8 + (n + 1) * 4 + edge_count * 4)
    keep = weights >= min_synapses
    logger.info("Filtered binary edges (min_synapses=%d): kept %d / %d", min_synapses, int(keep.sum()), edge_count)
    pre_idx = np.repeat(np.arange(n, dtype=np.int32), np.diff(indptr).astype(np.int64))[keep]
    return _finalize(indices[keep].astype(np.int32), pre_idx, weights[keep], body_ids, signs_raw, np.asarray(meta["superclasses"], dtype=str)[sc], np.asarray(meta["types"], dtype=str), _SIDE_MAP[np.where(side_idx < len(_SIDE_MAP), side_idx, 0)], coords, {"source": "binary", "min_synapses": int(min_synapses), "minWeight": min_w}, "load_binary_connectome")


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_json_safe(v) for v in (sorted(obj, key=str) if isinstance(obj, (set, frozenset)) else obj)]
    return obj.tolist() if isinstance(obj, np.ndarray) else (obj.item() if isinstance(obj, np.generic) else obj)


def save_npz(conn: Connectome, path: str | Path) -> Path:
    """Atomically cache a Connectome to a compressed .npz archive."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "W_data": conn.W.data, "W_indices": conn.W.indices, "W_indptr": conn.W.indptr, "W_shape": np.array(conn.W.shape, dtype=np.int64),
        "neuron_ids": conn.neuron_ids, "signs": conn.signs, "regions": conn.regions, "cell_types": conn.cell_types,
        "has_sides": np.array(conn.sides is not None), "has_coords": np.array(conn.coords is not None), "meta_json": np.array(json.dumps(_json_safe(dict(conn.meta)))),
        **({"sides": conn.sides} if conn.sides is not None else {}), **({"coords": conn.coords} if conn.coords is not None else {}),
    }
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=out.parent, prefix=f".{out.stem}_", suffix=".npz", delete=False) as tmp:
            tmp_path = tmp.name
            np.savez_compressed(tmp, **payload)
        os.replace(tmp_path, out)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    logger.info("save_npz(%s): N=%d, nnz=%d", out.name, len(conn.neuron_ids), conn.W.nnz)
    return out


def load_npz(path: str | Path) -> Connectome:
    """Load a cached Connectome from a .npz archive."""
    if not (in_path := Path(path)).is_file():
        raise FileNotFoundError(f"Missing cache file: {in_path}")
    with np.load(in_path, allow_pickle=False) as z:
        W = sp.csr_matrix((z["W_data"], z["W_indices"], z["W_indptr"]), shape=tuple(int(x) for x in z["W_shape"]))
        conn = Connectome(W=W, neuron_ids=z["neuron_ids"], signs=z["signs"], regions=z["regions"], cell_types=z["cell_types"], sides=z["sides"] if bool(z["has_sides"]) else None, coords=z["coords"] if bool(z["has_coords"]) else None, meta=json.loads(str(z["meta_json"].item())))
    logger.info("load_npz(%s): N=%d, nnz=%d", in_path.name, len(conn.neuron_ids), conn.W.nnz)
    return conn


def select_population(conn: Connectome, pattern: str) -> np.ndarray:
    """Return boolean (N,) mask where conn.cell_types matches regex pattern."""
    try:
        rx = re.compile(pattern)
    except (re.error, TypeError) as exc:
        raise ValueError(f"Invalid regex pattern {pattern!r}: {exc}") from exc
    mask = np.fromiter((rx.search(str(ct)) is not None for ct in conn.cell_types), dtype=bool, count=len(conn.cell_types))
    logger.debug("select_population(%r): matched %d / %d", pattern, int(mask.sum()), len(mask))
    return mask


def load_mask(path: str | Path, conn: Connectome) -> np.ndarray:
    """Load a JSON neuron mask (bool list, bodyIds, cell-type regexes, or spec dict)."""
    if not (mask_path := Path(path)).is_file():
        raise FileNotFoundError(f"Missing mask file: {mask_path}")
    try:
        payload = json.loads(mask_path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in mask file {mask_path}: {exc}") from exc
    n, mask = len(conn.neuron_ids), np.zeros(len(conn.neuron_ids), dtype=bool)
    if isinstance(payload, list):
        if payload and all(isinstance(x, bool) for x in payload):
            if len(payload) != n:
                raise ValueError(f"Boolean mask length {len(payload)} != N={n}")
            mask = np.asarray(payload, dtype=bool)
        elif all(isinstance(x, int) and not isinstance(x, bool) for x in payload):
            mask = np.isin(conn.neuron_ids, np.asarray(payload, dtype=np.int64))
        elif all(isinstance(x, str) for x in payload):
            for pat in payload:
                mask |= select_population(conn, pat)
        else:
            raise ValueError(f"Unsupported mask list contents in {mask_path}")
    elif isinstance(payload, dict):
        as_list = lambda v: [v] if isinstance(v, str) else v
        rules = (
            (("bodyIds", "neuron_ids"), lambda v: np.isin(conn.neuron_ids, np.asarray(v, dtype=np.int64))),
            (("cell_types", "types", "thrTyped"), lambda v: np.logical_or.reduce([select_population(conn, str(p)) for p in as_list(v)]) if as_list(v) else np.zeros(n, dtype=bool)),
            (("regions", "superclasses"), lambda v: np.isin(conn.regions, np.asarray(as_list(v), dtype=str))),
        )
        matched = False
        for keys, fn in rules:
            for k in keys:
                if k in payload:
                    matched = True
                    mask |= fn(payload[k])
        if not matched:
            raise ValueError(f"Mask dict has no recognized keys: {sorted(payload)}")
    else:
        raise ValueError(f"Mask JSON must be list or dict, got {type(payload).__name__}")
    logger.debug("load_mask(%s): selected %d / %d neurons", mask_path.name, int(mask.sum()), n)
    return mask


def make_synthetic_connectome(n_neurons: int = 300, seed: int = 0) -> Connectome:
    """Create a deterministic structured toy connectome for tests and calibration."""
    if n_neurons < 1:
        raise ValueError(f"n_neurons must be >= 1, got {n_neurons}")
    rng = np.random.default_rng(seed)
    slots = [_SYNTH_SLOTS[i % len(_SYNTH_SLOTS)] for i in range(n_neurons)]
    regions, cell_types, signs = np.array([s[0] for s in slots], dtype=str), np.array([s[1] for s in slots], dtype=str), np.array([s[2] for s in slots], dtype=np.int8)
    sides = np.array([("M" if r == "CX" else ("L" if i % 2 == 0 else "R")) for i, r in enumerate(regions)], dtype=str)
    coords = (np.array([_CENTERS[r] for r in regions], dtype=np.float32) + rng.normal(0.0, 6.0, size=(n_neurons, 3))).astype(np.float32)
    rows, cols, vals, pool = [], [], [], np.array([5.0, 7.0, 10.0, 14.0, 20.0, 28.0], dtype=np.float32)
    for pre in np.flatnonzero(signs != 0):
        p = np.where(np.isin(regions, _PATHWAYS[regions[pre]]), 0.22, 0.03)
        p[pre] = 0.0
        if (chosen := np.flatnonzero(rng.random(n_neurons) < p)).size:
            rows.append(chosen); cols.append(np.full(chosen.size, pre, dtype=np.int32)); vals.append(rng.choice(pool, size=chosen.size))
    if (self_idx := np.flatnonzero(signs != 0)[:min(4, int((signs != 0).sum()))]).size:
        rows.append(self_idx); cols.append(self_idx); vals.append(rng.choice(pool, size=self_idx.size))
    return _finalize(
        np.concatenate(rows) if rows else np.empty(0, np.int32), np.concatenate(cols) if cols else np.empty(0, np.int32),
        np.concatenate(vals) if vals else np.empty(0, np.float32), np.arange(1000, 1000 + n_neurons, dtype=np.int64),
        signs, regions, cell_types, sides, coords, {"source": "synthetic", "n_neurons": int(n_neurons), "seed": int(seed)}, "make_synthetic_connectome",
    )
