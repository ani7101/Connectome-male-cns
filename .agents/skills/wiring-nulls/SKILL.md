---
name: wiring-nulls
description: Implement, test, or run the 5 wiring shuffle rungs, Besag-Clifford exchangeable hub sampling, whole-wiring-first lesions, Step 3 rush-hour firing guards, Step 4 known-null calibration, and Ikegaya raster shuffles.
---

# Wiring Nulls, Lesions & Calibration

Use this skill when working on `src/connectome/wiring.py`, `src/connectome/sim.py` (`rush_hour_check`), `src/connectome/hypothesis.py`, or evaluating connectome null hypotheses.

## 1. The 5-Rung Wiring Ladder (`src/connectome/wiring.py`)

Rungs 1–5 successively restrict the same space of directed graphs. Use distinct off-diagonal neuron pairs as eligible positions and keep any native self-loops fixed across all rungs. For each non-loop edge, the source class is the presynaptic neuron’s sign in `conn.signs` (+1, −1, or 0). Apply via `rewire(conn, mode, seed=0, **kwargs)`:

| Mode | What it does | Invariants preserved |
|---|---|---|
| `standard` | Return unmodified biological connectome | Full graph & weights |
| `rung1_full_shuffle` | Sample eligible positions uniformly without replacement and randomly assign the native signed weights to them | Global weight multiset & edge count |
| `rung2_sign_shuffle` | Apply the full shuffle within each presynaptic sign class, including unknown/modulatory sources | Rung 1 invariants + signed weight multiset for each source class |
| `rung3_degree_strength_swap` | Equal-weight directed edge swaps `A->B, C->D -> A->D, C->B` requiring `w(A->B) == w(C->D)` into two previously unoccupied eligible positions | Rung 2 invariants + every neuron's in/out degrees and in/out signed strengths (row & column sums) |
| `rung4_region_swap` | Equal-weight / margin-preserving edge swaps restricted to identical `(src_region, dst_region)` pairs | Rung 3 invariants + macro region-to-region map |
| `rung5_spatial_swap` | Equal-weight / margin-preserving edge swaps restricted to identical `(src_region, dst_region)` pairs and physically proximate neuron pairs (`dist <= radius`) | Rung 4 invariants (Rung 3 degree/strength + macro region-to-region map) + physical proximity feasibility |

> On a sparse fixture, test that Rungs 1 and 2 can occupy a previously empty eligible pair and that Rung 2 retains each source class’s signed weight multiset. Unit tests in `tests/test_wiring.py` must verify that Rungs 3–5 preserve both row sums (in-strengths) and column sums (out-strengths) on a weighted graph with unequal weights, and that Rung 5 preserves `(src_region, dst_region)` pairs so Rung 4 vs Rung 5 isolates spatial proximity.

## 2. Besag–Clifford Exchangeable Hub Sampling

- Implement `make_exchangeable_draws(conn, mode, n_draws, seed=0, **kwargs)` using Besag–Clifford hub walks so the observed connectome and the `B = n_draws` surrogates form an exchangeable set under the Markov chain.
- Compute one-sided Monte Carlo p-values as `p = (1 + sum(T_b >= T_native)) / (B + 1)` with Holm correction across Rungs 1–5:
  - **Smoke runs (tests / CI)**: small budgets such as `B = 4–20` are valid only for wiring/pipeline smoke checks.
  - **Inferential 5-rung Holm sweeps (`α = 0.05`)**: require `B >= 99` (recommend `100` draws per rung, giving `p_min = 1 / 101 < 0.05 / 5 = 0.01`; note `B = 50` yields `p_min = 1 / 51 ≈ 0.0196 > 0.01` and can never reject).

## 3. Whole-Wiring-First Lesions

- Lesions depend on the whole wiring: **always** apply `apply_lesion(conn, mask, mode="outgoing")` *after* `rewire(...)` (`rewire -> apply_lesion -> run_experiment`), never before.
- Compare targeted lesions (`mask`) against `make_matched_random_mask(conn, target_mask, seed=0)` matched in count/region/degree.

## 4. Step 3 Rush-Hour Guard & Step 4 Known-Null Calibration

- **Step 3 (Rush-hour check)**: run `rush_hour_check(sim_res, baseline_res, min_ratio=0.25, max_ratio=2.5)` on every shuffled network. Flag silent/dead or seizure/blowup surrogates before attributing task failure to fine wiring.
- **Step 4 (Known-null calibration)**:
  - **Smoke check**: a single fixed-seed `calibrate_shuffle(conn, rung, metric_fn, n_draws=20, seed=0)` returning `p > 0.05` on a structureless synthetic network is only a sanity check.
  - **True calibration**: assess the empirical rank distribution and rejection frequency across `M` independently generated structureless null graphs, verifying that an exchangeable null yields uniform ranks / nominal `α` rejection rate (and that a degenerate no-op shuffle fails calibration).

## 5. Ikegaya Raster Shuffles (`src/connectome/hypothesis.py`)

For binary `(neurons x frames)` spontaneous activity rasters `R`:
- **Mode E (`isi_shuffle`)**: permute each cell's inter-event intervals independently (keeps row sums `r_i` and ISI distribution; destroys population synchrony `p(t)`).
- **Mode F (`identity_shuffle`)**: preserve event frame times `p(t)` and randomly reassign cell identities (destroys `r_i`).
- **Mode G (`margin_swap`)**: checkerboard edge swap on `R` keeping `R` binary (preserves both `r_i` and `p(t)`). Use a bounded proposal budget (e.g., `max_attempts` proportional to `n_events`, counting rejected proposals as no-ops) so unswappable rasters (such as identical rows) always terminate, and return/report `accepted_swaps` alongside the shuffled raster so callers can distinguish a frozen raster from a randomized one.

## Validation Commands

```bash
python3 -m pytest -v tests/test_wiring.py
python3 -m pytest -v tests/test_hypothesis.py
python3 -c "from connectome.data import make_synthetic_connectome; from connectome.wiring import rewire, wiring_diagnostics; c = make_synthetic_connectome(80, seed=0); r = rewire(c, 'rung3_degree_strength_swap', seed=1); print(wiring_diagnostics(c, r))"
```
