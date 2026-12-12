# wiring — shuffled MaleCNS connectomes for plug-in simulations

One function returns a (possibly shuffled) wiring of the Janelia **MaleCNS v1.0** connectome as a
sparse adjacency matrix. Simulation, averaging, NMF and lesion analysis live in the experiment
pipeline; this package only makes wirings and proves each one keeps what it promises.

It lives in `src/wiring/` as its own top-level package (`import wiring`). It does not import, and is
not imported by, `connectome.*`; `connectome.wiring` (`src/connectome/wiring.py`) is a different module.

```python
from wiring import Wiring, load_connectome, shuffle_wiring

con = load_connectome("data/raw", min_synapses=1, cache_dir="cache/graph")  # 165,122 neurons, 25.6M edges
w = shuffle_wiring(con, "degree", seed=0, draw=7)

w.W          # scipy.sparse CSR (N x N), int32: W[pre, post] = sign(pre) x synapse count
w.body_ids   # row/column i <-> body_ids[i] (ascending Traced bodyIds)
w.meta       # checks passed, what changed per weight bin, input changes, timing, scope, hub info
w.edges()    # DataFrame: pre_body, post_body, weight
w.save("degree_0_7.npz");  Wiring.load("degree_0_7.npz")
```

Feed `w.W` to a Shiu-style LIF model by multiplying by the per-synapse weight (0.275 mV) **once**.
The sign is already in `W`, because `full` deliberately gives one neuron outputs of both signs.

## The six shuffles (a ladder from most random to native)

| kind | what it does | exactly kept | allowed to change |
|---|---|---|---|
| `native` | nothing | everything | nothing |
| `full` | permute signed weights over the fixed set of connections (rung 1) | who connects to whom; global E/I counts and mass | Dale's law, every neuron's E/I allocation and strengths |
| `sign` | permute synapse counts among connections whose sources share a sign (rung 2) | connections, Dale's law, each neuron's E and I input *degree*, count list per sign | neuron in/out strengths |
| `within_neuron` | permute each neuron's outgoing counts among its own targets (the "gentle" shuffle) | all of `sign` + each neuron's outgoing weight list | input strengths (some neurons flooded, some starved) |
| `degree` | swap targets A→B, C→D ⇒ A→D, C→B between same-sign, same-count edges (rung 3) | each neuron's outgoing weight list and incoming weight list per source sign (so in/out degree, strength, E and I input) | specific partners |
| `region` | `degree` restricted to the same (source group, target group); groups = sensory / central / motor / other (rung 4) | all of `degree` + group-pair weight lists + each neuron's weights per partner group | partners inside a group pair |

Primary comparisons: `native` vs `degree`, `native` vs `region`. The others show where along the
ladder results start to match native. The ladder is not strictly nested (`sign` fixes partners,
`degree` frees them). `region` is a cell-group null, not a neuropil null.

Every draw is checked against its promises (`wiring/checks.py`); a broken draw raises
`ShuffleCheckError`. All kinds keep the edge count, the list of synapse counts, no duplicate edges,
and the 101 native autapses (position and value).

### Measured on the full graph (HPC `cpu_short`, 1 CPU, one fresh process per kind, seed 0, draw 0)

| kind | time | peak RAM | connections changed (all / ≥300 synapses) | neurons whose E input changed |
|---|---|---|---|---|
| `native` | 9 s | 3.2 GB | 0% / 0% | 0% |
| `full` | 12 s | 3.3 GB | 88.6% / 100% | 99.1% |
| `sign` | 16 s | 3.2 GB | 78.4% / 100% | 98.7% |
| `within_neuron` | 32 s | 3.2 GB | 76.7% / 99.8% | 98.7% (outputs: 0%) |
| `degree` | 18 min* | 8.1 GB | 99.9% / 75.5% | 0% |
| `region` | 17 min* | 7.2 GB | 99.8% / 65.1% | 0% |

"Changed" = native connection no longer present with the same weight. Equal counts trading places
do not count, which is why permutation kinds stay below 100% in the 1-synapse bin.
\* Includes building the hub (one leg of 255.6M attempted swaps, about 8 minutes). With the hub
cached in `hub_dir`, each further draw is one leg, about 9 minutes. Edges with ≥300 synapses that have
no same-stratum, same-count partner cannot move: 10.1% of them (18.7% of that tail's synapses) for
`degree` and 18.1% (26.7%) for `region`.

## seed, draw, scope

- `seed` fixes a whole family of draws. Keep it constant for a study (re-run with another seed only
  as a robustness check, never to pick a nicer result).
- `draw` = 0, 1, 2, ... is the member of the family. Same arguments ⇒ same wiring on any machine, so
  each SLURM task can build its own wiring from `(kind, seed, draw)` with no file transfer.
- `degree` / `region` use the Besag–Clifford hub: native → hub once, then hub → each draw, with a
  fixed number of attempted swaps per leg (`sweeps` × movable edges). Rank p-values are then exact.
  Use draws from one hub (same seed, scope and settings) per test. Pass `hub_dir=` so parallel jobs
  share the hub instead of recomputing it.
- `scope={"pre": sel, "post": sel}` shuffles only matching connections and keeps the rest native,
  e.g. `scope={"pre": {"class": "ALPN"}, "post": {"type": ["KCg-m", "KCg-d"]}}`.
  `sel` may be a dict of label columns, a list of bodyIds, or a boolean neuron mask. Scope selects
  which *existing* connections may change; `degree`/`region` move a selected connection only to a
  target another selected connection had (with a dict scope, always inside the `post` set). A raw
  boolean edge mask is also accepted. The scope and a digest of the movable edges are kept in `meta`.
- Options: `region(group="superclass")`, `degree/region(sweeps=10)`.

## Adding a shuffle method

```python
import numpy as np
from wiring import register

@register("my_shuffle", preserves=("topology", "dale"))
def my_shuffle(con, ctx, strength: float = 1.0):
    """One line describing the method."""
    rng = ctx.rng()                 # stream for (seed, kind, draw); ctx.movable = edges you may change
    w = con.weight.copy()
    ...                             # change w[ctx.movable] only
    return con.pre, con.post, w     # one row per native edge, weight = signed synapse count
```

That is all: `shuffle_wiring(con, "my_shuffle", draw=3)` works and every draw is checked against
`preserves` (names from `wiring.checks.INVARIANTS`). `list_kinds()` shows the registry.

## Pitfalls this package guards against (and the ones it cannot)

- Comparing native only with the most random shuffle (Ikegaya et al. 2004's mistake) — use the ladder.
- Different synapse cutoffs for native and shuffles — the cutoff is applied once, at load time.
- A few draws — with 10 wirings the smallest possible p is 1/11 = 0.091; use 19 (p ≥ 0.05) to 99 (p ≥ 0.01).
- "Shuffled" networks whose heavy edges never moved — `meta["changed"]` gives, per synapse-count
  bin, the fraction of native connections (and synapse mass) no longer present with the same weight,
  compared by (pre, post), and `meta["frozen_no_partner"]` the edges `degree` / `region` cannot move
  because no other edge shares their stratum and count.
- A shuffle function that edits the native arrays in place: they are read-only, so it fails loudly.
  Output that is not integer, has the wrong length or out-of-range endpoints is rejected.
- **Not guarded here:** a shuffle can keep every structural budget and still silence or ignite the
  network. Measure evoked activity (motor, mushroom body), firing rates and saturation on native
  and on every draw with identical stimuli and trial seeds, and keep silent draws in the analysis.

## Data

From `https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/`
(CC-BY 4.0; Berg et al., Cell 2026):

| file | size |
|---|---|
| connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather | 508 MB |
| body-neurotransmitters-male-cns-v1.0.feather | 43 MB |
| body-annotations-male-cns-v1.0-minconf-0.5.feather | 14.5 MB |

```
9b3beab17bad5f618be3f2c02d3139a8d07b822565919c013f1e5506d93e604b  connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather
95c9289220663abeb3409f3ad9e5a7f8a53f8093f5139d15502cd08da8879621  body-neurotransmitters-male-cns-v1.0.feather
2177e246113e4cfbf1e7772ec37c6da1955ff22e8063d0b1f833101f99a9a3b2  body-annotations-male-cns-v1.0-minconf-0.5.feather
```

Neurons: status == "Traced", ascending bodyId. Sign: consensus NT GABA or glutamate ⇒ −1, else +1
(Shiu et al. 2024). That makes histamine (mostly optic-lobe photoreceptors), modulators and
"unclear" excitatory; `load_connectome(..., inhibitory={"gaba", "glutamate", "histamine"})` is the
sensitivity branch. Conflicting NT rows for one body raise an error. Flow: from `superclass`
(sensory / motor-efferent-endocrine / other / central). The graph cache is keyed by the loader
version, cutoff, sign rule and each source file's name, size and modification time, and is
published atomically so parallel jobs can share it. `python scripts/fetch_data.py data/raw`
downloads the files and verifies their sha256.

## Run

```sh
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e .    # installs numba too
.venv/bin/python -m pytest tests/test_wiring_pkg_*.py      # toy graphs + exactness calibration
.venv/bin/python scripts/fetch_data.py data/raw            # ~570 MB, sha256-verified
PYTHONPATH=src .venv/bin/python scripts/run_all_kinds.py --data-dir data/raw --cache-dir cache/graph \
    --hub-dir cache/hubs --out results/all_kinds.json      # one draw of every kind on the real graph
```

The three `tests/test_wiring_pkg_*.py` files are skipped, not failed, in an environment without
`numba` (the swap kernel for `degree` / `region` is compiled with it).
