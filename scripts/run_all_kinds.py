"""One draw of every shuffle kind on the real MaleCNS graph: time, memory, checks, mobility.

This is an integration check, not inference. Example:
    PYTHONPATH=src python scripts/run_all_kinds.py --data-dir data/raw --out results/all_kinds.json
"""
from __future__ import annotations

import argparse
import inspect
import json
import resource
import sys
import time
from pathlib import Path

from wiring import KINDS, load_connectome, shuffle_wiring


def peak_rss_gb() -> float:
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(kb / (1024**3 if sys.platform == "darwin" else 1024**2), 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--hub-dir", default=None)
    ap.add_argument("--min-synapses", type=int, default=1)
    ap.add_argument("--kinds", nargs="*", default=list(KINDS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--sweeps", type=float, default=10.0)
    ap.add_argument("--save-dir", default=None, help="also save each Wiring as .npz here")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    con = load_connectome(args.data_dir, args.min_synapses, args.cache_dir)
    report = dict(n_neurons=con.n, n_edges=con.n_edges, min_synapses=con.min_synapses,
                  autapses=int((con.pre == con.post).sum()), inhibitory_neurons=int((con.sign < 0).sum()),
                  load_seconds=round(time.perf_counter() - t0, 1), connectome=con.fingerprint, kinds={})
    print(json.dumps({k: v for k, v in report.items() if k != "kinds"}), flush=True)

    for kind in args.kinds:
        accepted = inspect.signature(KINDS[kind].func).parameters
        params = {k: v for k, v in dict(sweeps=args.sweeps, hub_dir=args.hub_dir).items() if k in accepted}
        t1 = time.perf_counter()
        w = shuffle_wiring(con, kind, seed=args.seed, draw=args.draw, **params)
        meta = dict(w.meta, total_seconds=round(time.perf_counter() - t1, 1), peak_rss_gb=peak_rss_gb())
        report["kinds"][kind] = meta
        if args.save_dir:
            Path(args.save_dir).mkdir(parents=True, exist_ok=True)
            w.save(Path(args.save_dir) / f"{kind}_seed{args.seed}_draw{args.draw}.npz")
        print(kind, json.dumps({k: meta.get(k) for k in ("checks_passed", "total_seconds", "peak_rss_gb")}),
              json.dumps(meta.get("changed", {}).get("all")), flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
