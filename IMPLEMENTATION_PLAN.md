# Connectome Modular Framework — Final Implementation Plan

## Goal Description

Build a **strictly modular, minimal, plug-and-play** Python codebase (`connectome`) that implements your 12-line proposal **line by line** and all five shuffling rungs from [response.txt](response.txt).

The core problem with `reference/connectome-exploration` (including `three-cue-lab`) is **monolithic coupling**: 19 tightly coupled scripts wired to Node.js, WASM, MuJoCo, and browser JSONs, with only a single pre-baked global weight shuffle and `N = 1–2` seeds.

This plan fixes that permanently by enforcing **one minimal, swappable module per line of your proposal** (~60–150 LOC each), frozen data contracts at Layer 0, zero hidden shared state, atomic git commits per module/rung, and dedicated **workspace skills** under `.agents/skills/` to govern modular coding, wiring nulls, layer-by-layer swarms, and NYU HPC sweeps.

---

## Priority & Scope Boundary

> [!IMPORTANT]
> **Strict Priority Rule**: Your initial 12-line proposal is **P0 (the only primary path)**. Everything else from `reference/connectome-exploration` is either **ignored** or strictly optional **P2**.

- **P0 (In Scope — Built First, Strictly Modular)**: Every line of your proposal mapped 1-to-1 to a clean Python module (Layers 0–5 below) + 4 workspace skills + unit tests.
- **Reused Read-Only from `reference` (Zero Coupling)**: Only optional local data adapters (MaleCNS binary/Parquet schema, lesion mask JSON format, and `aragon.csv` real γ KC vinegar data). Nothing inside `reference/` is ever imported or modified.
- **Out of Scope (Explicitly Excluded)**: No browser UI, Vite, Three.js, WebAssembly, MuJoCo, Node.js, JAX/OGBench, pose replays, or monolithic batch scripts.

---

## 1-to-1 Proposal-to-Module Map

| # | Your Proposal Line | Module (Single Responsibility) | Input → Output Contract |
|---|---|---|---|
| 1 | `Connectome` | `src/connectome/data.py` | Local files / synthetic → `Connectome` |
| 2 | `Wiring (standard/random/lesion/etc) —> expt` + `lesions depend on the whole wiring` | `src/connectome/wiring.py` | `(Connectome, mode/rung, lesion)` → `Connectome` |
| 3 | `3 expts - looming threat, vinegar molecule, female fly (γ KC) - CPU` | `src/connectome/sim.py` + `src/connectome/experiments.py` | `(Connectome, exp_name, seed)` → `PairedSimResult` |
| 4 | `1^x times` | `src/connectome/runner.py` | `(Connectome, SweepConfig)` → sharded `.npz` runs |
| 5 | `How to average or find variations across different expts` | `src/connectome/aggregate.py` | Trial arrays / run table → `AggregateStats` + variance split |
| 6 | `activations (ER graph ... random graphs & spectral theory)` | `src/connectome/spectral.py` | `Connectome` / activations → ER baseline, eigenspectrum, MP edge, PR |
| 7 | `Results: 100 -> 1 times - γ Kenyon cells & whole brain activations` | `src/connectome/results.py` | Run dir → `N -> 1` γ KC, whole-brain & lesion-on-wiring tables |
| 8 | `Appendix study - γ KC connectome vs action potentials (sim vs real)` | `src/connectome/appendix.py` | `(sim γ KC, real γ KC)` → aligned traces & comparison metrics |
| 9 | `Null hypothesis: Random == non-random` + `Appendix null: real vs sim` | `src/connectome/hypothesis.py` | Scores / traces → 5-rung Holm p-values, calibration, sim-vs-real KS/MWU/perm |
| 10 | `random shuffling != generic wiring -> RL - efficient model` | `src/connectome/rl.py` | `(Connectome, 3 expts)` → learned sparse/reweighted efficient wiring |
| 11 | Proposal draft: *Lesion experiments and double dissociation* (2×2, extended 2×2×2 with shuffling) | `src/connectome/dissociation.py` | `(trials, lesion masks)` → paired deficits, control-subtracted DDI, crossover, factorial table |
| 12 | Proposal draft: *Latent space and intrinsic dimensionality* | `src/connectome/latent.py` | sweep archives → pooled sign-split matrix → NMF basis → task separability, latent deficits |

---

## Dependency & Swarm Layer Architecture

```mermaid
flowchart TD
    L0["Layer 0: Contracts, Scaffolding & Skills\n(types.py, pyproject.toml, AGENTS.md, .agents/skills/*)"]
    L1A["Layer 1A: Connectome\n(data.py)"]
    L1B["Layer 1B: Wiring Rungs 1-5 + Lesions\n(wiring.py)"]
    L2A["Layer 2A: CPU Sparse LIF Engine\n(sim.py)"]
    L2B["Layer 2B: 3 Experiments\n(experiments.py)"]
    L3A["Layer 3A: 10^x Sweep Runner\n(runner.py)"]
    L3B["Layer 3B: ER Graph & Spectral Theory\n(spectral.py)"]
    L4A["Layer 4A: Averaging & Variation\n(aggregate.py)"]
    L4B["Layer 4B: 100->1 γ-KC & Whole-Brain Results\n(results.py)"]
    L4C["Layer 4C: Appendix Sim vs Real γ-KC\n(appendix.py)"]
    L5A["Layer 5A: Null Hypotheses & Calibration\n(hypothesis.py)"]
    L5B["Layer 5B: Efficient-Wiring RL\n(rl.py)"]

    L0 --> L1A
    L0 --> L1B
    L1A --> L2A
    L1B --> L2A
    L2A --> L2B
    L2B --> L3A
    L1B --> L3B
    L2B --> L3B
    L3A --> L4A
    L4A --> L4B
    L4B --> L4C
    L4B --> L5A
    L4C --> L5A
    L3B --> L5A
    L2B --> L5B
    L1B --> L5B
```

---

## Workspace Skills & Rules Required to Run This

Created in **Layer 0** so every future session and every `/swarm` worker follows the exact same modular architecture, scientific checks, and HPC workflow automatically:

#### [NEW] `AGENTS.md`
Always-on project rules:
- Strict 1-module-per-proposal-line separation; keep core modules minimal (~60–150 LOC).
- Never modify anything inside `reference/`; only read frozen data contracts from `src/connectome/types.py`.
- Atomic git commit after every module/rung + passing `pytest`.

#### [NEW] `.agents/skills/connectome-module/SKILL.md`
- **When triggered**: Creating, modifying, or reviewing any module under `src/connectome/`.
- **Procedure**: Enforces frozen `types.py` contract adherence, plug-and-play function/registry signature, zero cross-layer imports upward, minimal LOC, matching `tests/test_<module>.py`, and atomic commit format.

#### [NEW] `.agents/skills/wiring-nulls/SKILL.md`
- **When triggered**: Implementing, testing, or running wiring shuffles, lesions, or null-hypothesis checks.
- **Procedure**: Codifies all 5 rungs from [response.txt](response.txt), exact per-rung mathematical invariants, Besag–Clifford exchangeable hub sampling, whole-wiring-first lesion ordering (`rewire -> lesion -> expt`), Step 3 rush-hour firing-rate guard, and Step 4 known-null calibration check.

#### [NEW] `.agents/skills/swarm-layer/SKILL.md`
- **When triggered**: Executing a dependency layer with `/swarm`.
- **Procedure**: Lists exact wave boundaries (`Wave 1` → `Wave 5`), strict non-overlapping file ownership per worker, `workspace="share"` merge protocol, per-wave `pytest -v` gate, and atomic commit checklist before advancing to the next layer.

#### [NEW] `.agents/skills/hpc-sweep/SKILL.md`
- **When triggered**: Running `10^x` sweeps locally on CPU or on NYU HPC (Slurm), or reducing `100 -> 1` results.
- **Procedure**: Local MaleCNS data paths, deterministic `n_draws × n_seeds` Slurm array sharding (`--shard-id` / `--num-shards`), SHA-256 wiring verification, `100 -> 1` γ KC & whole-brain reduction, and Appendix real-vs-simulated scoring commands.

---

## Proposed Module Changes (Layer by Layer)

### Layer 0 — Contracts, Scaffolding & Workspace Skills

#### [NEW] `.gitignore`, `pyproject.toml`, `AGENTS.md`
- `.gitignore`: ignore `.DS_Store`, `__pycache__/`, `.pytest_cache/`, `outputs/`, `data/raw/`, and `reference/`.
- `pyproject.toml`: minimal `src`-layout package using already-installed packages (`numpy`, `scipy`, `pandas`, `networkx`, `gymnasium`, `scikit-learn`, `pytest`).

#### [NEW] `.agents/skills/{connectome-module,wiring-nulls,swarm-layer,hpc-sweep}/SKILL.md`
- Four concise, progressive-disclosure workspace skills with valid YAML frontmatter (`name`, `description`) and validation commands.

#### [NEW] `src/connectome/types.py` & `src/connectome/__init__.py`
Frozen shared contracts so every module is independently swappable:
```python
@dataclass(frozen=True)
class Connectome:
    W: scipy.sparse.csr_matrix        # (N, N) signed weights (post x pre)
    neuron_ids: np.ndarray            # (N,) int64 bodyIds
    signs: np.ndarray                 # (N,) int8 (+1 exc, -1 inh, 0 mod/unk)
    regions: np.ndarray               # (N,) str region / superclass
    cell_types: np.ndarray            # (N,) str (e.g. 'KCg-d', 'LPLC2', 'LC10a', 'pC1_a')
    sides: np.ndarray | None = None   # (N,) str ('L', 'R', 'M')
    coords: np.ndarray | None = None  # (N, 3) float32 for Rung 5 proximity
    meta: dict = field(default_factory=dict)

@dataclass(frozen=True)
class SimResult:
    counts: scipy.sparse.csr_matrix   # (T_bins, N) uint8/int32 binned spike counts
    rates_hz: np.ndarray              # (N,) float32 mean firing rate in stimulus window
    dt_ms: float
    bin_ms: float
    duration_ms: float
    onset_ms: float
    meta: dict = field(default_factory=dict)

@dataclass(frozen=True)
class PairedSimResult:
    stimulus: SimResult
    blank: SimResult
    delta_rates_hz: np.ndarray        # stimulus.rates_hz - blank.rates_hz
    experiment: str
    seed: int
```

---

### Layer 1 — Connectome & Wiring (All 5 Rungs + Lesions)

#### [NEW] `src/connectome/data.py` & `tests/test_data.py`
- `load_connectome(edges_path, neurons_path, min_synapses=5, col_map=None) -> Connectome`: loads local CSV/Parquet/Feather MaleCNS tables.
- `load_binary_connectome(data_dir) -> Connectome`: optional fast reader for `graph_w3.bin` + `neurons.bin` + `ntsign.bin` + `meta.json`.
- `save_npz(conn, path)` / `load_npz(path)`: fast HPC cache.
- `select_population(conn, pattern)` & `load_mask(path, conn)` (supports `^KCg(?:-|$)`, `^LPLC2$`, `^LC10a$`, `^pC1_`, and JSON masks).
- `make_synthetic_connectome(n_neurons=300, seed=0) -> Connectome`: structured toy connectome for fast unit tests & calibration.

#### [NEW] `src/connectome/wiring.py` & `tests/test_wiring.py`
**One single, self-contained module** implementing all wiring transformations via `rewire(conn, mode, seed=0, **kwargs)`:
1. `standard(conn)`: unmodified biological connectome.
2. `rung1_full_shuffle(conn, rng)`: place signed weights at uniformly sampled distinct off-diagonal positions, holding native self-loops fixed across the ladder.
3. `rung2_sign_shuffle(conn, rng)`: repeat the position and weight shuffle within each presynaptic sign class (+1, −1, 0), preserving its signed weight multiset.
4. `rung3_degree_strength_swap(conn, rng, n_swaps=None)`: equal-weight edge swap (`A->B, C->D` → `A->D, C->B` with `w(A->B) == w(C->D)`, into previously empty off-diagonal positions) preserving every neuron's in/out degrees and signed row/column strengths (verified by unit tests on unequal-weight graphs).
5. `rung4_region_swap(conn, rng, n_swaps=None)`: equal-weight / margin-preserving swaps inheriting Rung 3 invariants and restricted to identical `(src_region, dst_region)` pairs.
6. `rung5_spatial_swap(conn, rng, radius=None, n_swaps=None)`: equal-weight / margin-preserving swaps inheriting Rung 4 invariants (identical `(src_region, dst_region)` pairs + Rung 3 degree/strength invariants) in addition to physically proximate neuron pairs (`dist <= radius`), keeping the ladder strictly nested so Rung 4 vs Rung 5 isolates spatial proximity.
7. `make_exchangeable_draws(conn, mode, n_draws, seed=0, **kwargs)`: Besag–Clifford hub sampling for exact Monte Carlo exchangeability.
8. `apply_lesion(conn, mask, mode="outgoing") -> Connectome` + `make_matched_random_mask(conn, target_mask, seed=0)`: applied **on top of the whole wiring** (`rewire -> apply_lesion -> expt`).
9. `wiring_diagnostics(orig, rewired)` & `wiring_fingerprint(conn)`.

---

### Layer 2 — CPU Sparse LIF Engine & 3 Experiments

#### [NEW] `src/connectome/sim.py` & `tests/test_sim.py`
- Minimal vectorized NumPy/SciPy sparse LIF engine (`simulate(conn, drive_fn, cfg)`): pure CPU, deterministic, 50 ms binned spike counts, optional `rhythm_drive(t)` hook.
- `rush_hour_check(sim_res, baseline_res, min_ratio=0.25, max_ratio=2.5) -> dict`: catches dead/silent or seizure/blowup shuffled networks (Step 3 of `response.txt`).

#### [NEW] `src/connectome/experiments.py` & `tests/test_experiments.py`
Pluggable `EXPERIMENTS` registry with **paired stimulus-vs-blank execution** (`run_experiment(conn, name, seed=0, sim_cfg=None) -> PairedSimResult`):
- `looming_threat`: expanding visual threat drive (`LPLC2` / looming pathway → `DN_escape`).
- `vinegar`: bilateral vinegar olfactory drive (`ORN_vinegar` → **γ Kenyon cells `^KCg(?:-|$)`** → `MBON`).
- `female_fly`: courtship target + optional `pC1_` drive (`LC10a` → `DN_approach`).
- `check_calibration_gate(paired_results, min_delta_hz=1.0)`: confirms intact response exceeds floor before lesion dissociation scoring.

---

### Layer 3 — `10^x` Sweep Runner & ER Graph / Spectral Theory

#### [NEW] `src/connectome/runner.py` & `tests/test_runner.py`
- `SweepConfig(rungs, n_draws, experiments, lesions, n_seeds, base_seed, out_dir, n_jobs)` supporting `10^x` sweeps (`1, 10, 100, ...`).
- `iter_jobs(cfg, shard_id=0, num_shards=1)`: deterministic Slurm array sharding with atomic writes and fingerprint-verified resume.
- `run_sweep(conn, cfg)` using `ProcessPoolExecutor` on CPU.

#### [NEW] `src/connectome/spectral.py` & `tests/test_spectral.py`
- `erdos_renyi_baseline(conn, seed=0)`: matched `N`, edge density `p`, weight distribution.
- `graph_spectrum(W, k=50)`: top-`k` eigenvalues/singular values, spectral radius `ρ(W)`, Laplacian algebraic connectivity, ER/Wigner/Girko baseline comparison.
- `activation_spectrum(X, held_out_X=None)`: PCA eigenspectrum, participation ratio (intrinsic dimensionality) `PR = (Σ λ_i)^2 / Σ λ_i^2`, and Marchenko–Pastur bulk upper edge `λ_+`.

---

### Layer 4 — Averaging/Variation, `100 -> 1` Results & Appendix Study

#### [NEW] `src/connectome/aggregate.py` & `tests/test_aggregate.py`
- `aggregate_trials(values)`: mean, SD, SEM, median, IQR, 95% bootstrap CI, CV.
- `variation_across_experiments(df, value_col)`: decomposes **within-draw seed variance**, **between-draw wiring variance**, and **between-experiment variance**.

#### [NEW] `src/connectome/results.py` & `tests/test_results.py`
- `summarize_results(run_dir, conn, roi_map)`: `100 -> 1` (or `N -> 1`) reductions for **γ Kenyon cells** and **whole-brain** activations, plus **lesion-on-wiring** (`intact - lesion` deficit & `AB - (A + B)` interaction) summary tables.

#### [NEW] `src/connectome/appendix.py` & `tests/test_appendix.py`
- `load_empirical_kc(path=None)`: loads real γ Kenyon cell vinegar action-potential / fluorescence data (`aragon.csv` schema if available, plus minimal built-in literature fallback for tests).
- `calcium_filter(rates_hz, bin_ms=50.0, tau_rise=0.15, tau_decay=1.0)` & `compare_sim_vs_real(sim_kc, real_kc)` (shape `r`, 1 s response delta, rate & sparseness alignment).

---

### Layer 5 — Null Hypotheses & Efficient-Wiring RL

#### [NEW] `src/connectome/hypothesis.py` & `tests/test_hypothesis.py`
- `test_wiring_null(real_score, rung_scores, rush_hour_flags=None)`: empirical p-values across Rungs 1–5 with Holm correction (use `B >= 99`, e.g. `100` draws per rung, for inferential 5-rung Holm tests at `α = 0.05` so `p_min = 1/101 < 0.01`; reserve `B = 4–20` for smoke runs), rank percentile, z-score, and rush-hour filtering.
- `calibrate_shuffle(conn, rung, metric_fn, n_draws=20, seed=0)`: single-graph smoke check (`p > 0.05`) plus multi-graph Step 4 calibration across `M` independent structureless synthetic graphs (checking uniform ranks / nominal `α` rejection rate and failing degenerate no-op shuffles).
- `isi_shuffle`, `identity_shuffle`, `margin_swap`: Ikegaya raster shuffles (Modes E, F, G from `response.txt`; `margin_swap` uses a bounded proposal budget `max_attempts` proportional to `n_events` so unswappable rasters terminate, and returns/reports `accepted_swaps`).
- `test_sim_vs_real_null(sim_vals, real_vals, n_perm=1000, seed=0)`: Appendix null hypothesis (two-sample KS, Mann–Whitney U, 1D Wasserstein, permutation p-value).

#### [NEW] `src/connectome/rl.py` & `tests/test_rl.py`
- `WiringOptEnv(gymnasium.Env)`: sign-preserving cell-type/block gain & sparsity-mask optimization across the 3 experiments (`reward = task_score - λ * active_fraction`).
- `train_efficient_wiring(env, steps=40, pop_size=12, seed=0)`: minimal pure-NumPy Evolution Strategies trainer (~60 LOC) comparing learned efficiency vs. `standard` and Rungs 1–5.

---

## Swarm Execution & Atomic Commit Plan

| Wave | Swarm Workers | Files Owned | Atomic Git Commits |
|---|---|---|---|
| **Wave 0** | Coordinator | `.gitignore`, `pyproject.toml`, `AGENTS.md`, `.agents/skills/*/SKILL.md`, `src/connectome/__init__.py`, `src/connectome/types.py` | 1. `chore: scaffold connectome package and frozen types`<br>2. `chore(skills): add AGENTS.md and 4 workspace skills` |
| **Wave 1** | `worker-data`, `worker-wiring` | `data.py` + `test_data.py`; `wiring.py` + `test_wiring.py` | 3. `feat(data): local connectome loader, mask loader, synthetic fixture`<br>4. `feat(wiring): implement rungs 1-5, Besag-Clifford draws, and lesions`<br>5. `test(wiring): verify 5-rung invariants and whole-wiring lesions` |
| **Wave 2** | `worker-sim` → `worker-expts` | `sim.py` + `test_sim.py`; `experiments.py` + `test_experiments.py` | 6. `feat(sim): minimal CPU sparse LIF engine and rush-hour guard`<br>7. `feat(experiments): paired looming, vinegar (gamma KC), female fly` |
| **Wave 3** | `worker-runner`, `worker-spectral` | `runner.py` + `test_runner.py`; `spectral.py` + `test_spectral.py` | 8. `feat(runner): 10^x CPU and NYU HPC Slurm-shardable sweep runner`<br>9. `feat(spectral): ER baseline, eigenspectrum, PR, and MP edge` |
| **Wave 4** | `worker-agg`, `worker-appendix` → `worker-results` | `aggregate.py`, `appendix.py`, `results.py` + tests | 10. `feat(aggregate): trial averaging and draw/seed/exp variance split`<br>11. `feat(appendix): gamma KC sim-vs-real comparator`<br>12. `feat(results): N-to-1 gamma KC, whole-brain, and lesion tables` |
| **Wave 5** | `worker-hyp`, `worker-rl` | `hypothesis.py` + `test_hypothesis.py`; `rl.py` + `test_rl.py` | 13. `feat(hypothesis): 5-rung nulls, calibration, raster shuffles, sim-vs-real tests`<br>14. `feat(rl): minimal sign-preserving efficient-wiring RL module` |
| **Wave 6** | Coordinator | `scripts/run_pipeline.py` | 15. `feat(cli): minimal end-to-end plug-and-play pipeline entrypoint` |

---

## Verification Plan

### Automated Tests
After each wave and after Wave 6:
```bash
pytest -v
```
And a full synthetic smoke run (`python scripts/run_pipeline.py --synthetic --n-draws 4 --n-seeds 2`) verifying:
1. All 5 wiring rungs satisfy their exact strictly nested mathematical invariants (including row/column strength preservation on unequal-weight graphs in Rungs 3–5 and Rung 4 region-pair preservation inside Rung 5) and Besag–Clifford exchangeability.
2. Lesions compose cleanly on top of any wiring rung.
3. All 3 paired CPU experiments run deterministically and pass `rush_hour_check`.
4. `runner.py` Slurm shards partition 100% of jobs with zero overlap.
5. `spectral.py` computes ER baseline, spectral radius, participation ratio, and Marchenko–Pastur bulk edge.
6. `results.py` reduces `N -> 1` for γ Kenyon cells and whole brain.
7. `hypothesis.py` passes both single-graph smoke checks (`p > 0.05`) and multi-graph empirical rank / nominal-`α` null calibration (failing degenerate no-op shuffles), uses bounded `margin_swap` proposals returning `accepted_swaps`, and computes valid KS / Mann–Whitney / Wasserstein / permutation p-values for Appendix real-vs-simulated γ KC.
8. `rl.py` improves task efficiency over randomized initial weights.

### Manual Verification
- `git log --stat` confirms minimal, clean, reviewable commits per module/rung.
- `.agents/skills/` skills load cleanly and guide local/HPC execution.


---

## Phase 2 — Alignment with the NeurIPS proposal draft (`feat/lesion-nmf-dissociation`)

The proposal draft ("Connectomes: Reliability and Rehabilitation") adds lesion double dissociation, a latent-space question, 10–20 candidate behaviours, embodiment and rhythms to the original 10-line plan. A review against it found five gaps. This phase closes or scopes each one.

| # | Gap | Status | Deliverable |
|---|---|---|---|
| G1 | MaleCNS intact responses below the 1 Hz gate (0 / 0.08 / 0 Hz) | **2 of 3 fixed** (calibrated: looming 15.7 Hz, vinegar 2.35 Hz; courtship 0.17 Hz with LC10a at 60–96 Hz, a readout/pathway problem) | Driven LPLC2 fired only 3.6 Hz under the default ramp, too weak to recruit DNp01 (the giant fiber). Selectors match real cells (LPLC2 185, DNp01 2, γ KC + MBON 1,654), so the floor comes from stimulus intensity, not missing labels. `calibrate_drive` and `scripts/calibrate_drive.py` set each task's gain from the driven *input* rate (default 40 Hz), never from the readout. `--drive-calibration` applies the result to every wiring and lesion. |
| G2 | No lesion experiment run | **Done (code + synthetic)** | `dissociation.py`: lesion A (γ KC) and B (LPLC2 + LC4), matched random controls that avoid readout cells, lesion-free readouts (vinegar scored on MBONs), paired seeds, DDI, classical crossover (each lesion must impair its own task), exact sign-flip test, 2×2×2 table, and a rank test of the original DDI against shuffled DDIs. CLI `scripts/run_dissociation.py`. |
| G3 | Embodiment (MuJoCo) and rhythm | **Rhythm done, MuJoCo open** | `RhythmDrive` (picklable sinusoidal field, optional region restriction) is wired through `SweepConfig.rhythm` and `--rhythm-hz/--rhythm-amp`. MuJoCo stays excluded by AGENTS.md. **Decision needed from the authors:** either amend the proposal to firing-rate readouts or lift the exclusion and add an embodiment layer (P2). |
| G4 | Dimensionality analysis thin (PCA PR only) | **Done** | `latent.py`: NMF on cell-type-pooled, sign-split responses with driven inputs excluded and one basis fitted symmetrically across graphs. Tests run on the reduced loadings: latent DDI, and task separability (mean pairwise cosine distance between task centroids) with a five-rung rank test. `run_pipeline.py --nmf` adds the separability test to the intact wiring analysis. |
| G5 | Three tasks against 10–20 proposed | **Partly done (9 tasks)** | Six MaleCNS-verified tasks added: `lc4_escape`, `co2_avoidance`, `reward_dan`, `punishment_dan`, `courtship_song`, `backward_walk`, each tagged in `TASK_CATEGORIES` (reward, threat, social, locomotion). Core defaults stay at three, so published synthetic numbers reproduce unchanged. Select with `--experiments`. |

### Infrastructure

- **Runner:** `common_lesion_seeds` (paired deficits), `rhythm`, and `shard_strategy="block"` (contiguous shards that touch few wiring draws). New options enter sweep digests only when set, so existing caches and outputs stay valid.
- **NYU Torch multi-CPU:** `scripts/torch_sweep.sbatch` runs each array shard across `--cpus-per-task` worker processes. `scripts/submit_sweep.sh ACCOUNT {full|rehearse|appendix|calibrate|wiring|dissociation|all} [SHARDS] ...` submits shards plus a dependent reducer. `full` (alias `fast`) runs the whole design in one sweep, and `all` chains calibration first. The simulator adds only the synapses of cells that fired each step (2.8× faster on MaleCNS). Workers rewire draws ahead of their simulations. `setup_torch.sh` installs scikit-learn 1.6.1. Guide: `docs/torch-pilot.md#multi-cpu-sweeps`.
- **Results:** `results.iter_archives` is the single verified archive reader, shared by readout tables and the NMF loader.

### Wave plan

| Wave | Scope | Files | Gate |
|---|---|---|---|
| 7 | Calibration, extended tasks, rhythm, runner options | `experiments.py`, `sim.py`, `runner.py`, `results.py`, tests, `scripts/calibrate_drive.py` | `pytest` |
| 8 | Dissociation and NMF latent modules plus CLIs | `dissociation.py`, `latent.py`, `scripts/run_dissociation.py`, `scripts/run_pipeline.py`, tests | `pytest` and synthetic 2×2×2 smoke |
| 9 | Torch multi-CPU and docs | `scripts/torch_sweep.sbatch`, `scripts/submit_sweep.sh`, packaging, `docs/dissociation.md`, README, PROGRESS, LOGS | `pytest`, stubbed `sbatch` routing |
| 10 (in progress) | MaleCNS runs | calibrated native gate → native 2×2 (8 seeds, done) → Torch full design: `rehearse`, then `full` (one 2×2×2 lesion sweep over three tasks, 100 draws/rung, 2 seeds, intact jobs reused for the complete wiring report, single γ KC appendix in reduction, 15,030 design pairs) → rhythm vs no rhythm (a second `full` run with `--rhythm-hz`, doubles the cost) | report JSONs, LOGS entry |

### Open decisions for the authors

1. **Embodiment:** amend the proposal or lift the MuJoCo exclusion (G3).
2. **Lesion A definition:** γ KC outgoing scored on MBONs (default) versus MBON-only with a readout downstream of MBONs (closer to the proposal text, which needs a downstream reward readout).
6. **Activity guard on shuffled graphs (decide before the Torch run):** every MaleCNS rung 3 draw failed `rush_hour_check` only on two tiny regions, `vnc_efferent` (94 cells, 3.7× native) and `efferent_descending` (4 cells, 3.4×), while global activity was 0.93× native. Invalid draws count as exceedances, so a rung where most draws fail cannot reject. Options: keep the guard (conservative), check only global activity for rewired graphs (rungs 1–3 do not preserve regions), or check regions above a size fixed a priori.
5. **Courtship readout:** DNa02 and pIP10 stay silent under LC10a and pC1 drive. Choose a literature-backed readout reachable from LC10a, or keep courtship out of the gate.
3. **Rung 5 radius** for MaleCNS, fixed from anatomy before inference.
4. **Task battery size:** 9 verified tasks today. Reaching 10–20 needs more literature-backed input → readout pairs (e.g. grooming, sugar feeding) that exist under MaleCNS labels.

### Pre-registered analysis rules for the MaleCNS re-analysis (2026-12-13)

Fixed before any re-analysed p-value is computed. The Torch `full` run (R = 20,000, 15,030 pairs) has finished. Its report has been read: every H1 draw was invalid, so it gave p = 1 for every rung and no decision. No p-value under the rules below has been computed. The rehearsal's guard pass rates (not its outcomes) informed rule 1.

1. **Activity guard (closes open decision 6).** `rush_hour_check` keeps every whole-brain check and the 0.25–2.5× region bounds. It skips regions with fewer than **200 cells**. The rule is the same for the original graph, every rung and every lesion condition. It is applied after the fact to the archived stimulus and blank rates of the existing run, against the native intact run of the same task and seed. Before applying it, recomputing with no size limit must reproduce the archived guard flags exactly.
2. **H1 task set (closes open decision 5 for H1).** The intact original-versus-shuffled test and its response gate use **looming and vinegar**. Courtship stays in the sweep, NMF and report as a descriptive task. Its 0.17 Hz native response is below the 1 Hz gate, and the gate is set by native responses alone.
3. **Null calibration.** `known_null_calibration` is diagnosed before use:
   - (a) over 50 seeds at the current 100-attempt budget, where a correct method fails about 1–2 times per rung;
   - (b) at the production budget (10 × edges);
   - (c) with a detailed-balance test of the swap kernel.

   If (c) passes and (a) shows only chance-level failures, calibration moves to the production budget with 500 graphs and the swap code stays. If (c) finds an asymmetry, the swap kernel is fixed, its sampler version changes, and rungs 3–5 are re-simulated. Rungs that still fail calibration stay withheld.
4. **Native lesion seeds.** A native-only run with **12 seeds** under rule 1. The sign-flip test uses the seeds that pass the guard. With 8 or more valid seeds the smallest p is 1/256.
5. **Rung 5 radius.** R = 20,000 source units (160 µm), from the median same-superclass, same-hemisphere soma distance, as used in the run.

### Pre-registered confirmatory rerun (2026-12-13)

Fixed before the rerun is launched. A power study of every earlier run (`scripts/power_study.py`) motivated it. That study found that more draws or seeds raise power only where the original wiring truly beats the shuffles. Where the true exceedance rate is above the Holm cut-off, a rerun can only narrow the confidence intervals. The rerun uses fresh, independent draws, so the earlier runs (which informed these rules) are not reused for the decisions below.

1. **Seeds and fixed settings.**
   - Fresh run seed **20261213**: new shuffled draws, new simulation noise and new matched lesion controls.
   - Calibration seed **0** (`--calibration-seed 0`). The 500-graph, production-budget calibration at seed 0 has already passed and uses no MaleCNS data. Redrawing it would fail by chance about 10% of the time (10 checks at 0.01).
   - Unchanged from the re-analysis rules above: R = 20,000; guard floor 200 cells; H1 on looming and vinegar; five-rung Holm per family at α = 0.05, with invalid draws counted as exceedances.
2. **Design.**
   - **Run A, H1 and separability.** `run_pipeline.py --nmf`, intact only. Tasks looming, vinegar and courtship, with `--h1-tasks looming_threat vinegar`. 5 rungs × 5,000 draws × 2 seeds (150,030 pairs).
   - **Run B, lesion DDI.** `run_dissociation.py` on looming and vinegar, intact + lesions A and B + matched controls. 5 rungs × 1,000 draws × 4 seeds (200,040 pairs).
   - **Run C, native lesion test.** `run_dissociation.py` native only, three tasks, 32 seeds (480 pairs).
3. **Confirmatory families.**
   - H1 (run A).
   - NMF task separability (run A, three tasks).
   - Lesion DDI against the shuffles (run B).
   - Native DDI sign-flip test (run C), with per-cell deficits and 95% intervals and the classical crossover criterion.
4. **Descriptive only.** Latent (NMF) DDI, because its value depends on the NMF fit (1.03 and 0.05 in two fits of overlapping data). Also courtship, the γ KC appendix, and run B's own H1 and separability.
5. **Relevance rule.** An effect is **relevant** iff it is Holm-significant AND the upper 95% Clopper–Pearson bound of π (the share of shuffled draws scoring at least the original) is at most **1%**, i.e. the original beats at least 99% of shuffles. Glass's Δ (bootstrap 95% CI) and the raw difference (bootstrap 95% CI) are reported alongside.
6. **Expected power**, from the earlier exceedance estimates:

   | Test | Rung 3 | Rung 4 | Rung 5 |
   |---|---|---|---|
   | H1 | ≈ 0 | ≈ 0.99 (assurance 0.83) | ≈ 1.0 |
   | Lesion DDI | ≈ 0 | ≈ 0 | ≈ 1.0 |
   | Separability | ≈ 1.0 | ≈ 0 | ≈ 0 |

   Native sign-flip: ≈ 1.0. H1 rung 4 may be significant but fail the 1% relevance rule (π̂ ≈ 0.9%).
7. **No changes after results.** The γ KC appendix is not rerun: its power is set by the three recorded flies, and about 15 flies would be needed for 80% power on the mean. No rule above changes after any rerun result is seen.
