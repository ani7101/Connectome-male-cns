---
name: wiring-nulls
description: Implement, test, or run the 5 wiring shuffle rungs, Besag-Clifford exchangeable hub sampling, whole-wiring-first lesions, Step 3 rush-hour firing guards, Step 4 known-null calibration, and Ikegaya raster shuffles.
---

# Wiring Nulls, Lesions & Calibration

Use this skill when working on `src/connectome/wiring.py`, `src/connectome/sim.py` (`rush_hour_check`), `src/connectome/hypothesis.py`, or evaluating connectome null hypotheses.

## 1. The 5-Rung Wiring Ladder (`src/connectome/wiring.py`)

Each rung preserves strictly more biological structure than the previous rung; apply via `rewire(conn, mode, seed=0, **kwargs)`:

| Mode | What it does | Invariants preserved |
|---|---|---|
| `standard` | Return unmodified biological connectome | Full graph & weights |
| `rung1_full_shuffle` | Scramble weights across connections | Global weight multiset & edge count |
| `rung2_sign_shuffle` | Shuffle keeping E/I signs (`+1` ACh, `-1` GABA/Glu, `0` mod/unk) | Global E/I sign balance & per-sign weight multisets |
| `rung3_degree_strength_swap` | Directed edge swaps `A->B, C->D -> A->D, C->B` (no self-loops or multi-edges) | Every neuron's in/out degrees and in/out totals |
| `rung4_region_swap` | Edge swaps restricted to identical `(src_region, dst_region)` pairs | Rung 3 invariants + macro region-to-region map |
| `rung5_spatial_swap` | Edge swaps restricted to physically proximate neuron pairs (`dist <= radius`) | Rung 3 invariants + physical proximity feasibility |

## 2. Besag–Clifford Exchangeable Hub Sampling

- Implement `make_exchangeable_draws(conn, mode, n_draws, seed=0, **kwargs)` using Besag–Clifford hub walks so the observed connectome and the `B = n_draws` surrogates form an exchangeable set under the Markov chain.
- Compute one-sided Monte Carlo p-values as `p = (1 + sum(T_b >= T_native)) / (B + 1)` (with `50–100` draws per rung for sweeps, Holm-corrected across Rungs 1–5).

## 3. Whole-Wiring-First Lesions

- Lesions depend on the whole wiring: **always** apply `apply_lesion(conn, mask, mode="outgoing")` *after* `rewire(...)` (`rewire -> apply_lesion -> run_experiment`), never before.
- Compare targeted lesions (`mask`) against `make_matched_random_mask(conn, target_mask, seed=0)` matched in count/region/degree.

## 4. Step 3 Rush-Hour Guard & Step 4 Known-Null Calibration

- **Step 3 (Rush-hour check)**: run `rush_hour_check(sim_res, baseline_res, min_ratio=0.25, max_ratio=2.5)` on every shuffled network. Flag silent/dead or seizure/blowup surrogates before attributing task failure to fine wiring.
- **Step 4 (Known-null calibration)**: run `calibrate_shuffle(conn, rung, metric_fn, n_draws=20, seed=0)` on a synthetic network with no planted special wiring and verify non-significance (`p > 0.05`).

## 5. Ikegaya Raster Shuffles (`src/connectome/hypothesis.py`)

For binary `(neurons x frames)` spontaneous activity rasters `R`:
- **Mode E (`isi_shuffle`)**: permute each cell's inter-event intervals independently (keeps row sums `r_i` and ISI distribution; destroys population synchrony `p(t)`).
- **Mode F (`identity_shuffle`)**: preserve event frame times `p(t)` and randomly reassign cell identities (destroys `r_i`).
- **Mode G (`margin_swap`)**: checkerboard edge swap on `R` (`2 * n_events` valid swaps keeping `R` binary; preserves both `r_i` and `p(t)`).

## Validation Commands

```bash
python3 -m pytest -v tests/test_wiring.py
python3 -m pytest -v tests/test_hypothesis.py
python3 -c "from connectome.data import make_synthetic_connectome; from connectome.wiring import rewire, wiring_diagnostics; c = make_synthetic_connectome(80, seed=0); r = rewire(c, 'rung3_degree_strength_swap', seed=1); print(wiring_diagnostics(c, r))"
```
