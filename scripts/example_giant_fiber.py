"""Usage example: what one neuron receives under each shuffle.

DNp01 (the giant fiber) triggers the looming escape. For each shuffle this prints, per DNp01
neuron: how many connections it receives, its total excitatory and inhibitory input (synapses),
and the cell types that send it the most synapses.

    PYTHONPATH=src python scripts/example_giant_fiber.py --data-dir data/raw --kinds native degree
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from wiring import load_connectome, shuffle_wiring


def inputs_of(wiring, con, j: int, top: int = 5) -> dict:
    col = wiring.W.getcol(j).tocoo()                  # column j = every connection INTO neuron j
    pre, syn = col.row, col.data                      # senders and their signed synapse counts
    types = con.neurons["type"].astype(object).fillna("untyped").to_numpy()[pre]
    by_type = pd.Series(np.abs(syn), index=types).groupby(level=0).sum().nlargest(top)
    return dict(connections_in=int(len(pre)),
                excitatory_in=int(syn[syn > 0].sum()),
                inhibitory_in=int(-syn[syn < 0].sum()),
                from_LPLC2=int(np.abs(syn[types == "LPLC2"]).sum()),
                from_LC4=int(np.abs(syn[types == "LC4"]).sum()),
                top_sender_types={k: int(v) for k, v in by_type.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--hub-dir", default=None)
    ap.add_argument("--kinds", nargs="+", required=True)
    ap.add_argument("--type", default="DNp01")
    args = ap.parse_args()

    con = load_connectome(args.data_dir, cache_dir=args.cache_dir)          # 1) load once
    targets = np.flatnonzero(con.neurons["type"].eq(args.type).to_numpy())
    for kind in args.kinds:
        extra = {"hub_dir": args.hub_dir} if kind in ("degree", "region") else {}
        w = shuffle_wiring(con, kind, seed=0, draw=0, **extra)              # 2) one shuffled wiring
        report = {int(con.body_ids[j]): inputs_of(w, con, j) for j in targets}  # 3) read W like any matrix
        print(json.dumps({"kind": kind, "checks_passed": w.meta["checks_passed"], args.type: report}), flush=True)


if __name__ == "__main__":
    main()
