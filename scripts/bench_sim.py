"""Benchmark: how fast can one LIF step of the whole MaleCNS connectome run on CPU vs GPU?

The brain simulation, not the RL update, is the cost of a connectome RL agent. One step of a
Shiu et al. 2024 style LIF model (dt = 0.1 ms) has two parts:
  1. update every neuron's v and g                      (elementwise, N neurons x B parallel envs)
  2. add the weights of every neuron that spiked        (event-driven: only spiking rows of W)
Spikes are injected at a fixed fraction f per step so that activity does not depend on the wiring
(f = mean rate x dt: 1e-4 = 1 Hz, 1e-3 = 10 Hz, 1e-2 = 100 Hz average over all neurons).

Modes:
  export  save W (CSR, row = presynaptic, mV) for synapse cutoffs 1 and 5      (env with `wiring`)
  cpu     numba event-driven, 1 process and N concurrent processes; scipy dense SpMV for reference
  gpu     torch: event-driven and dense-spike SpMM, for several batch sizes B
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

DT, TAU_M, TAU_G, V0, VTH, REF_STEPS = 0.1, 20.0, 5.0, -52.0, -45.0, 22   # ms, ms, ms, mV, mV, steps


def export(args):
    from wiring import load_connectome, shuffle_wiring
    os.makedirs(args.out_dir, exist_ok=True)
    for cut in (1, 5):
        con = load_connectome(args.data_dir, min_synapses=cut, cache_dir=args.cache_dir)
        W = shuffle_wiring(con, "native", check=False).W.astype(np.float32) * 0.275
        np.savez(os.path.join(args.out_dir, f"W_min{cut}.npz"), indptr=W.indptr.astype(np.int64),
                 indices=W.indices.astype(np.int32), data=W.data, n=W.shape[0])
        print(f"cutoff {cut}: n={W.shape[0]} nnz={W.nnz}", flush=True)


def _write(out, path):
    """Save the summary when --json was given (every result line is also printed as it finishes)."""
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(out, f, indent=1)


def load(path):
    z = np.load(path)
    return z["indptr"], z["indices"], z["data"], int(z["n"])


# ----------------------------------------------------------------------------- CPU
try:
    import numba as nb
except ImportError:          # the GPU environment does not need numba
    nb = None

if nb is not None:
    @nb.njit(cache=True, fastmath=True)
    def cpu_run(indptr, indices, data, n_steps, f, seed):
        np.random.seed(seed)
        n = indptr.shape[0] - 1
        v = np.full(n, V0, np.float32)
        g = np.zeros(n, np.float32)
        ref = np.zeros(n, np.int16)
        av, ag = DT / TAU_M, DT / TAU_G
        crossed = 0
        for _ in range(n_steps):
            for i in range(n):                                  # 1) elementwise update
                if ref[i] > 0:
                    ref[i] -= 1
                else:
                    v[i] += (V0 - v[i] + g[i]) * av
                g[i] -= g[i] * ag
                if v[i] > VTH:
                    crossed += 1
                    v[i] = V0
            k = np.random.binomial(n, f)                        # 2) event-driven propagation
            for _ in range(k):
                j = np.random.randint(n)
                ref[j] = REF_STEPS
                for e in range(indptr[j], indptr[j + 1]):
                    g[indices[e]] += data[e]
        return crossed


def _cpu_worker(a):
    path, n_steps, f, seed = a
    indptr, indices, data, _ = load(path)
    t = time.perf_counter()
    cpu_run(indptr, indices, data, n_steps, f, seed)
    return (time.perf_counter() - t) / n_steps


def cpu(args):
    import multiprocessing as mp
    import scipy.sparse as sp
    if nb is None:
        raise SystemExit("cpu mode needs numba (pip install numba)")
    out = {"mode": "cpu", "cpus": os.cpu_count(), "results": []}
    for cut in (1, 5):
        path = os.path.join(args.out_dir, f"W_min{cut}.npz")
        indptr, indices, data, n = load(path)
        cpu_run(indptr, indices, data, 10, 1e-3, 0)             # compile (forked workers reuse it)
        M = sp.csr_matrix((data, indices, indptr), shape=(n, n)).T.tocsr()
        x = (np.random.rand(n) < 1e-3).astype(np.float32)
        t = time.perf_counter()
        for _ in range(20):
            M @ x
        spmv = (time.perf_counter() - t) / 20
        for f in (1e-4, 1e-3, 1e-2):
            steps = args.cpu_steps
            t = time.perf_counter()
            cpu_run(indptr, indices, data, steps, f, 1)
            one = (time.perf_counter() - t) / steps
            with mp.get_context("fork").Pool(args.procs) as pool:
                par = pool.map(_cpu_worker, [(path, steps, f, s) for s in range(args.procs)])
            r = dict(cutoff=cut, nnz=int(len(data)), f=f, scipy_dense_spmv_s=spmv, step_s_1proc=one,
                     step_s_parallel_median=float(np.median(par)), procs=args.procs,
                     env_steps_per_s=args.procs / float(np.median(par)))
            print(json.dumps(r), flush=True)
            out["results"].append(r)
    _write(out, args.json)


# ----------------------------------------------------------------------------- GPU
def gpu(args):
    import torch
    dev = torch.device("cuda")
    out = {"mode": "gpu", "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "results": []}
    sync = torch.cuda.synchronize
    for cut in (1, 5):
        ip, ix, dt_, n = load(os.path.join(args.out_dir, f"W_min{cut}.npz"))
        indptr = torch.from_numpy(ip).to(dev)
        indices = torch.from_numpy(ix.astype(np.int64)).to(dev)
        data = torch.from_numpy(dt_).to(dev)
        deg = indptr[1:] - indptr[:-1]
        Wt = torch.sparse_csr_tensor(indptr, indices, data, size=(n, n)).t().to_sparse_csr()  # row = post
        for B in (1, 32, 256, 1024):
            v = torch.full((n, B), V0, device=dev)
            g = torch.zeros((n, B), device=dev)
            ref = torch.zeros((n, B), dtype=torch.int16, device=dev)
            gf = g.view(-1)

            def elementwise():
                nonlocal v, ref
                upd = v + (V0 - v + g) * (DT / TAU_M)
                v = torch.where(ref > 0, v, upd)
                ref = torch.clamp(ref - 1, min=0)
                g.mul_(1 - DT / TAU_G)
                spk = v > VTH
                v = torch.where(spk, torch.full_like(v, V0), v)
                return spk

            def propagate(f):
                k = int(np.random.binomial(n * B, f))
                if k == 0:
                    return
                act = torch.randint(0, n * B, (k,), device=dev)
                pre, env = act // B, act % B
                cnt = deg[pre]
                tot = int(cnt.sum())
                start = torch.repeat_interleave(indptr[pre], cnt, output_size=tot)
                base = torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt, output_size=tot)
                e = start + torch.arange(tot, device=dev) - base
                tgt = indices[e] * B + torch.repeat_interleave(env, cnt, output_size=tot)
                gf.index_add_(0, tgt, data[e])

            def timeit(fn, reps):
                for _ in range(3):
                    fn()
                sync()
                t = time.perf_counter()
                for _ in range(reps):
                    fn()
                sync()
                return (time.perf_counter() - t) / reps

            r = dict(cutoff=cut, nnz=int(len(dt_)), B=B, elementwise_s=timeit(elementwise, 50))
            for f in (1e-4, 1e-3, 1e-2):
                try:
                    tp = timeit(lambda: propagate(f), 20)
                except torch.cuda.OutOfMemoryError:
                    tp = None
                    torch.cuda.empty_cache()
                r[f"event_f{f:g}_s"] = tp
                r[f"env_steps_per_s_f{f:g}"] = None if tp is None else B / (r["elementwise_s"] + tp)
            try:
                S = (torch.rand((n, B), device=dev) < 1e-3).float()
                r["dense_spmm_s"] = timeit(lambda: torch.sparse.mm(Wt, S), 10)
            except torch.cuda.OutOfMemoryError:
                r["dense_spmm_s"] = None
                torch.cuda.empty_cache()
            print(json.dumps(r), flush=True)
            out["results"].append(r)
            del v, g, ref, gf
            torch.cuda.empty_cache()
    _write(out, args.json)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["export", "cpu", "gpu"])
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--cache-dir", default="cache/graph")
    ap.add_argument("--out-dir", default="cache/bench")
    ap.add_argument("--json", default=None)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--cpu-steps", type=int, default=2000)
    a = ap.parse_args()
    {"export": export, "cpu": cpu, "gpu": gpu}[a.mode](a)
