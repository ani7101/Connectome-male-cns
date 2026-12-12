"""Per-weight-bin summaries used in Wiring.meta."""
from __future__ import annotations

import numpy as np

WEIGHT_BINS = (1, 2, 5, 20, 100, 300)   # synapse-count bins: [1,2), [2,5), [5,20), [20,100), [100,300), [300,inf)


def by_weight_bin(count: np.ndarray, flag: np.ndarray) -> dict:
    """Fraction of edges and of synapse mass with `flag` set, per synapse-count bin and overall."""
    count = np.asarray(count, np.int64)
    bins = np.digitize(count, WEIGHT_BINS)
    out = {}
    for b, lo in enumerate(WEIGHT_BINS, start=1):
        m = bins == b
        if m.any():
            label = f"{lo}-{WEIGHT_BINS[b] - 1}" if b < len(WEIGHT_BINS) else f">={lo}"
            out[label] = _fractions(count[m], flag[m])
    out["all"] = _fractions(count, flag)
    return out


def _fractions(count, flag) -> dict:
    total = max(int(count.sum()), 1)
    return dict(edges=int(len(count)), edges_frac=round(float(flag.mean()) if len(flag) else 0.0, 4),
                mass_frac=round(float(count[flag].sum() / total), 4))
