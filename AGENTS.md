# Connectome Modular Framework — Project Rules

Always-on engineering and scientific rules for `/Users/anirudhraghav/Desktop/Personal-projects/connectome`.

## 1. Architecture & Modularity (1-to-1 Proposal Mapping)
- **Strict 1-module-per-proposal-line separation**: keep every core module under `src/connectome/` single-purpose and minimal (~60–150 LOC).
- **12-line proposal map** (lines 11–12 come from the NeurIPS proposal draft: lesions/double dissociation and latent space):
  1. `Connectome` -> `src/connectome/data.py` (Layer 1A)
  2. `Wiring (standard/random/lesion)` + `lesions depend on the whole wiring` -> `src/connectome/wiring.py` (Layer 1B)
  3. `3 expts (looming threat, vinegar, female fly γ KC) - CPU` -> `src/connectome/sim.py` (Layer 2A) + `src/connectome/experiments.py` (Layer 2B)
  4. `10^x times` -> `src/connectome/runner.py` (Layer 3A)
  5. `How to average or find variations across different expts` -> `src/connectome/aggregate.py` (Layer 4A)
  6. `activations (ER graph, random graphs & spectral theory)` -> `src/connectome/spectral.py` (Layer 3B)
  7. `Results: 100 -> 1 times - γ KC & whole brain activations` -> `src/connectome/results.py` (Layer 4B)
  8. `Appendix study - γ KC connectome vs action potentials (sim vs real)` -> `src/connectome/appendix.py` (Layer 4C)
  9. `Null hypothesis: Random == non-random` + `Appendix null: real vs sim` -> `src/connectome/hypothesis.py` (Layer 5A)
  10. `random shuffling != generic wiring -> RL - efficient model` -> `src/connectome/rl.py` (Layer 5B)
  11. `Lesion experiments & double dissociation (2x2, 2x2x2 with shuffling)` -> `src/connectome/dissociation.py` (Layer 4D)
  12. `Latent space & intrinsic dimensionality (NMF before tests)` -> `src/connectome/latent.py` (Layer 4E)

## 2. Frozen Data Contracts & Layer Boundaries
- **Frozen contracts only**: import shared datatypes solely from `src/connectome/types.py` (`Connectome`, `SimResult`, `PairedSimResult`). Never mutate dataclasses in place; construct new instances when transforming.
- **No upward cross-layer imports**:
  - Layer 0 (`types.py`) imports nothing from `connectome`.
  - Layer 1 (`data.py`, `wiring.py`) imports only Layer 0.
  - Layer 2 (`sim.py`, `experiments.py`) imports Layers 0–1 (`experiments.py` may import `sim.py`).
  - Layer 3 (`runner.py`, `spectral.py`) imports Layers 0–2.
  - Layer 4 (`aggregate.py`, `results.py`, `appendix.py`, `dissociation.py`, `latent.py`) imports Layers 0–3 (`results.py` may import `aggregate.py`; `dissociation.py` may import `aggregate.py`; `latent.py` may import `results.py`).
  - Layer 5 (`hypothesis.py`, `rl.py`) imports Layers 0–4.

## 3. Reference Boundary & Scope Exclusions
- **Never modify or import `reference/`**: `reference/connectome-exploration` is strictly read-only background/data reference (e.g., MaleCNS binary files in `reference/connectome-exploration/site/public/data/`, lesion JSON format, or `aragon.csv` schema). Never import Python/JS modules from `reference/`.
- **Explicitly out of scope**: no browser UI, Vite, Three.js, WebAssembly, MuJoCo, Node.js, JAX/OGBench, pose replays, or monolithic batch scripts. The standalone `presentation/` replay is the user-approved exception for UI. The proposal draft asks for an embodied MuJoCo fly; that remains an **open decision** (see `IMPLEMENTATION_PLAN.md`) and stays excluded until the user changes this rule.

## 4. Scientific & Statistical Invariants
- **5-rung wiring ladder**: `standard`, Rung 1 (shuffle signed weights and occupied positions over distinct off-diagonal pairs, retaining native self-loops throughout), Rung 2 (the same shuffle within each presynaptic sign class), Rung 3 (equal-weight `w(A->B) == w(C->D)` edge swap fixing every neuron's in/out degrees and signed row/column strengths), Rung 4 (region-pair-preserving swap inheriting Rung 3), Rung 5 (spatially proximate swap inheriting Rung 4 `(src_region, dst_region)` pairs and Rung 3 invariants plus `dist <= radius`), using Besag–Clifford exchangeable hub sampling for Monte Carlo p-values.
- **Whole-wiring-first lesions**: always apply lesions after rewiring (`rewire -> apply_lesion -> run_experiment`) and compare against degree/size-matched random masks.
- **Step 3 rush-hour guard**: run `rush_hour_check` on every shuffled simulation to catch silent or runaway networks before interpreting behavioral/task failure.
- **Step 4 known-null calibration & Holm draw budget**: use a single-graph `calibrate_shuffle` (`p > 0.05`) only as a smoke check; true calibration evaluates empirical rank distribution / rejection rate across `M` independent structureless synthetic networks (verifying uniform ranks / nominal `α` rejection and non-degeneracy against a no-op shuffle). Distinguish smoke runs (`B = 4–20` for CI/tests) from inferential 5-rung Holm sweeps at `α = 0.05`, which require `B >= 99` (`100` draws per rung recommended, since `1/101 < 0.05/5 = 0.01`).
- **Paired CPU experiments**: every experiment returns a deterministic `PairedSimResult` (`stimulus` minus `blank` baseline).
- **Drive calibration**: set stimulus intensity on the intact graph from the driven *input* population's firing rate (`calibrate_drive`), never from the downstream readout, so calibration cannot favour intact wiring over surrogates. Apply the same calibrated specs to every wiring and lesion.
- **Lesion designs**: use `common_lesion_seeds=True` so each deficit is paired with its intact job; subtract matched random-mask controls; one DDI per whole graph enters the same Besag–Clifford/Holm test as the wiring null.
- **NMF before tests**: exclude directly driven input/modulator cells, fit one basis on all valid jobs of a design (symmetric across original and surrogates), then test latent statistics. Never fit the basis on the original graph alone.

## 5. Testing & Atomic Git Commits
- Every module `src/connectome/<name>.py` must have a matching `tests/test_<name>.py` using small synthetic fixtures (`make_synthetic_connectome`).
- Make **one atomic git commit per module/rung** (or wave deliverable) only after `python3 -m pytest -v` passes completely.
- Workspace skills live under `.agents/skills/` (`connectome-module`, `wiring-nulls`, `swarm-layer`, `hpc-sweep`).

## 6. Detailed Logging
- **Runtime code logging**: every module under `src/connectome/` uses `logging.getLogger(__name__)` to emit detailed `INFO`/`DEBUG` logs (shapes, counts, filter stats, swap acceptance rates, fingerprints, timings/diagnostics).
- **Persistent project logs**: maintain `LOGS.md` with chronological, detailed entries per wave/stage (design choices, invariants checked, diagnostics, exact test commands/outputs, and commit hashes).
