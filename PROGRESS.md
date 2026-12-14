# Connectome Modular Framework — Wave Progress & Handoff Tracker

Track implementation progress across dependency waves, verify environment setup, and launch new threads cleanly using `/swarm` and the workspace skills.

See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for full module contracts, data flow, and scientific specifications.

---

## Current Wave Status

| Wave | Layer / Scope | Status | Target Modules & Tests | Commits & Gate Results |
|---|---|---|---|---|
| **Wave 0** | Layer 0: Contracts, Scaffolding & Workspace Skills | **DONE** | `.gitignore`, `pyproject.toml`, `src/connectome/__init__.py`, `src/connectome/types.py`, `tests/test_types.py`, `AGENTS.md`, `IMPLEMENTATION_PLAN.md`, `PROGRESS.md`, `.agents/skills/connectome-module/SKILL.md`, `.agents/skills/wiring-nulls/SKILL.md`, `.agents/skills/swarm-layer/SKILL.md`, `.agents/skills/hpc-sweep/SKILL.md` | `190f89f`..`f0d0135` (8 commits: `190f89f`, `b994469`, `8c23f4f`, `baf702d`, `f173a7b`, `cc6ecae`, `40fb7b0`, `f0d0135`)<br>`python3 -m pytest -v`: **14/14 passing** (`tests/test_types.py`) |
| **Wave 1** | Layer 1: Connectome Data & 5-Rung Wiring / Lesions | **DONE** | `src/connectome/data.py`, `tests/test_data.py`<br>`src/connectome/wiring.py`, `tests/test_wiring.py` | `cbd934d` (`feat(data): local connectome loader, mask loader, synthetic fixture`)<br>`a6f2b37` (`feat(wiring): implement rungs 1-5, Besag-Clifford draws, and lesions`)<br>`5b97e43` (`test(wiring): verify 5-rung invariants and whole-wiring lesions`)<br>`f281013` (`docs(logs): record Wave 1 detailed log and progress`)<br>`fbca797` (`fix(types): eliminate stored zeros and declare pyarrow dependency`)<br>`44ae27d` (`fix(data): match thrTyped full strings and preserve meta types in npz`)<br>`076e744` (`fix(wiring): handle NaN coords, exchangeable Rung 5 radius, chunked swaps, and control diagnostics`)<br>`a55483b` (`docs(logs): log Wave 1 review fixes and MaleCNS verification`)<br>`785f430` (`fix(data): version npz metadata, fix thrTyped regex/validation, preserve np.bytes_`)<br>`918bc71` (`docs(logs): record data.py v2 metadata and thrTyped fixes`)<br>`a40778d` (`fix(data): detect intermediate unversioned typed-metadata npz caches`)<br>`81ef220` (`fix(wiring): preserve hub tail bin and disjoint control guard in matched masks`)<br>`90c77bc` (`fix(data): honor explicit v1 JSON and add meta_format override for inline legacy caches`)<br>`python3 -m pytest -v`: **66/66 passing** (14 `test_data.py`, 9 `test_experiments.py`, 11 `test_sim.py`, 15 `test_types.py`, 17 `test_wiring.py`) |
| **Wave 2** | Layer 2: CPU Sparse LIF Engine & 3 Paired Experiments | **DONE** | `src/connectome/sim.py`, `tests/test_sim.py`<br>`src/connectome/experiments.py`, `tests/test_experiments.py` | `1d7fa7b` (`feat(sim): minimal CPU sparse LIF engine and rush-hour guard`)<br>`a0dbfe3` (`feat(experiments): paired looming, vinegar (gamma KC), female fly`)<br>`f090398` (`docs(logs): record Wave 2 detailed log and progress`)<br>`4d65dd6` (`fix(sim): reject time grids without sampled stimulus steps`)<br>`0d39ed0` (`fix(experiments): enforce readout calibration and run rush-hour guard`)<br>`61bf3bc` (`fix(sim): align onset step validation and counting with drive predicate`)<br>`4107a73` (`fix(experiments): require intact baseline for shuffled rush-hour pass`)<br>`python3 -m pytest -v`: **66/66 passing** (14 `test_data.py`, 9 `test_experiments.py`, 11 `test_sim.py`, 15 `test_types.py`, 17 `test_wiring.py`) |
| **Wave 3** | Layer 3: `10^x` Sweep Runner & ER / Spectral Theory | **DONE** | `src/connectome/runner.py`, `tests/test_runner.py`<br>`src/connectome/spectral.py`, `tests/test_spectral.py` | Branch `feat/wave3-runner-spectral` (`master` untouched at `43ba741`; `2b22af0`..`f42f663`):<br>`2b22af0` (`feat(runner): 10^x CPU and NYU HPC Slurm-shardable sweep runner`)<br>`16cf9c4` (`feat(spectral): ER baseline, eigenspectrum, PR, and MP edge`)<br>`d35c470` (`docs(logs): record Wave 3 detailed log and progress`)<br>`ba06f51` (`fix(runner): verify full job digest, lazy shard draws, worker specs, and safe labels`)<br>`f42f663` (`fix(spectral): normalize wide MP variance and bound dense ARPACK fallbacks`)<br>`python3 -m pytest -v`: **84/84 passing** (14 `test_data.py`, 9 `test_experiments.py`, 9 `test_runner.py`, 11 `test_sim.py`, 9 `test_spectral.py`, 15 `test_types.py`, 17 `test_wiring.py`) |
| **Wave 4** | Layer 4: Averaging/Variation, Appendix γ KC & `100 -> 1` Results | **DONE** | `src/connectome/aggregate.py`, `tests/test_aggregate.py`<br>`src/connectome/appendix.py`, `tests/test_appendix.py`<br>`src/connectome/results.py`, `tests/test_results.py` | Branch `feat/wave4-analysis` from `37345d4` · `48f066a` aggregate · `245967e` appendix · `2b2f184` results · **102/102 passing** (18 new tests) · 100-draw synthetic smoke passed |
| **Wave 5** | Layer 5: Null Hypotheses & Efficient-Wiring RL | **DONE** | `src/connectome/hypothesis.py`, `tests/test_hypothesis.py`<br>`src/connectome/rl.py`, `tests/test_rl.py` | Branch `feat/wave5-hypotheses` · `b683d94` recorded units · `6ff26b4` balanced draws · `a696031` null tests · `41fe00d` optimization · `c8b3cc4` joint sensitivity · [Methods and results](docs/hypotheses.md) |
| **Wave 6** | CLI and end-to-end verification | **DONE** | `scripts/run_pipeline.py`, `tests/test_pipeline.py` | `aa92682` pipeline · `074cdbd` report · 126 tests passed · 3,006 synthetic jobs · MaleCNS native response gate failed |
| **Wave 7** | Proposal alignment I: drive calibration, extended tasks, rhythm, runner options | **DONE** | `experiments.py`, `sim.py`, `runner.py`, `results.py`, `scripts/calibrate_drive.py` + tests | Branch `feat/lesion-nmf-dissociation` · `9d23457` experiments · `d6a82dc` rhythm · `95feac8` runner · `53b9460` results · `d079aff` presentation nit |
| **Wave 8** | Proposal alignment II: lesion double dissociation (2×2, 2×2×2) and NMF latent tests | **DONE** | `dissociation.py` (Layer 4D), `latent.py` (Layer 4E), `scripts/run_dissociation.py`, `run_pipeline.py --nmf` + tests | `0eee207` dissociation · `02acc57` latent · `074ddcd` CLI · review fixes `0102129` (disjoint readouts, classical crossover), `cfc1a24` (separability floor) · synthetic 2×2×2 smoke: 630 jobs, native DDI 0.00 Hz, no crossover, NMF k = 4 (91.1%) |
| **Wave 9** | NYU Torch multi-CPU sweeps and documentation | **DONE** | `scripts/torch_sweep.sbatch`, `scripts/submit_sweep.sh`, `setup_torch.sh`, `package_torch.py`, `docs/dissociation.md`, README, plan, logs | `b679a01` hpc · `87bd149` parallel baselines · **155/155 passing** (29 new tests) |
| **Wave 10** | MaleCNS runs: calibrated native gate → native 2×2 → Torch 2×2×2 → rhythm comparison | **IN PROGRESS** (calibration done: looming 15.7 Hz, vinegar 2.35 Hz, courtship 0.17 Hz, so the three-task gate fails on courtship · native 2×2 with 8 seeds: single dissociation (B abolishes looming, A raises the MBON vinegar response), no crossover · Torch full design ready (Wave 11) · next: decide the shuffled-graph activity guard and the rung 5 radius, rehearse, run `full`) | `outputs/malecns/`, `outputs/torch/` | See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md#phase-2--alignment-with-the-neurips-proposal-draft-feat-lesion-nmf-dissociation) open decisions |
| **Wave 11** | Torch speed and the full design in one sweep (nothing removed) | **DONE** (PR #6 merged as `d433163`) | `sim.py` (event-driven input), `runner.py` (rewire lookahead, kernel provenance), `wiring.py` (vectorized swaps), `run_dissociation.py` (`intact_wiring`, `wiring_report`), `run_pipeline.py` (`analyze(tables=)`, `--appendix-only`), `submit_sweep.sh` / `torch_sweep.sbatch` (`full`, `rehearse`, `appendix`, 32 CPUs), presentation playback, `spectral.py` (`spectral_radii`), `latent.py`, `results.py` | See [Wave 11 detail](#wave-11-torch-speed-and-the-full-design) · **166 passed, 3 skipped** |
| **Wave 12** | Pre-registered guard, two-task H1, calibration, 12 native seeds | **DONE** (branch `feat/guard-h1-calibration`) | `sim.py` (`rush_hour_check_rates`, region floor), `results.py` (guard re-evaluation from archives), `run_dissociation.py` (`--guard-min-region-cells`, `--h1-tasks`), `hypothesis.py` (500-graph production-budget calibration) | `8090cb1` · `05ce9ec` · `3945ebe` · `b940aa2` · rungs 3–5 0% guard failures, all calibrations pass, with 1,000 draws H1 rejects rungs 4–5 and lesion DDI rejects rung 5, native 12 seeds DDI 11.79 Hz p = 0.000244 · **244 passed** |
| **Wave 13** | Pre-registered confirmatory rerun (seed 20261213) and power study | **DONE** (branch `feat/guard-h1-calibration`) | `power_study.py`, `run_pipeline.py` (`--h1-tasks`, `--calibration-seed`), `run_dissociation.py` (`--calibration-seed`) | `01ff9b8` · `0bcbff8` · `29237ac` · H1 rejects rung 5 only (0/5000, relevant), separability rejects rung 3 (0.10%, relevant), lesion DDI rejects no rung (rung 5 π̂ 5.8%: Besag–Clifford hub dependence), native 32 seeds DDI 14.12 Hz [11.96, 16.27] p = 0.0001, no crossover · **250 passed** |

> [!NOTE]
> `Project-proposal.pdf` and `response.txt` are intentionally left untracked in the repository root. Never modify or commit files inside `reference/`.

---

## Wave 11: Torch speed and the full design

Work from the 2026-12-12 session on `feat/lesion-nmf-dissociation`, by Claude Code, a reviewer (gswon) and Codex. Everything is on `master`.

| PR | Content | State |
|---|---|---|
| #1, #2 | FlyScope paired views; the three experiments and their papers | merged |
| #3 | Standalone wiring shuffle package (`src/wiring/`, six checked shuffle kinds) | merged |
| #4 | Lesion double dissociation, NMF latent tests, drive calibration, multi-CPU Torch sweeps, code-review fixes | merged |
| #5 | Plan for closed-loop arena RL (vinegar, female, looming) | open |
| #6 | Everything below from `d589724` on | merged (`d433163`) |

**Design kept whole.** The Torch run covers every part of the experiment design: 5 rungs × 100 draws, 3 tasks (vinegar, looming, courtship), 2 seeds, intact + lesions A (γ KC) and B (LPLC2/LC4) + matched controls, readout and latent DDI, the sign-flip 2×2 test, NMF separability, the wiring test with known-null calibration and Holm, task integration and variation, spectra, the γ KC appendix, the joint Holm family and the efficient-wiring search. Nothing was dropped to save time; the speed comes from the optimizations below.

| Change | Commit(s) | Effect |
|---|---|---|
| Code-review fixes of PR #4 | `0102129`, `cfc1a24` | Lesion readouts disjoint from lesions, classical crossover, separability floor |
| FlyScope playback | `d589724` | Play keeps running in the vinegar, looming and courtship tabs |
| Vectorized rung 3–5 swaps, rewiring on workers ahead of simulation | `4e10120` | One MaleCNS rewire 84–160 s instead of 5–8 min; sampler version in the sweep digest |
| `intact_wiring` from the lesion sweep; `--appendix-only` in parallel | `7a7db48` | No separate wiring sweep; appendix over `--n-jobs` (identical to serial) |
| Torch designs `rehearse`, `appendix`, committed drive calibration | `eaacbad`, `ced5be4` | One submit command; calibration reused from `config/malecns_drive_calibration.json` |
| 32-CPU sizing | `85a3224` | Every job ≤ 32 CPUs; `MAX_CONCURRENT=1` for a 32-CPU total allowance |
| Review fixes on PR #6 (gswon) | `d77756a`, `5d13e84` | `intact_wiring` scores registered readouts (γ KC + MBON for vinegar); rewiring stages get 112G |
| Courtship kept as a third task | `1813cb1` | Three-task wiring statistic and NMF separability |
| **Event-driven simulator** | `1d0ce86` | Each step adds only the synapses of cells that fired (in-place resets and adaptation). A MaleCNS stimulus/blank pair takes about 10 s instead of 29–31 s alone. Spikes are identical to the old kernel on all three MaleCNS tasks and on synthetic shuffled graphs; with the inhibitory gain the input can differ by about 1e-14 (fused multiply-add), so the kernel tag `event-csc-1` enters the sweep digest and old archives are refused, not mixed |
| **Full design restored** (`full`, alias `fast`) | `1d0ce86`, `0bc1d60`, `99cf779` | 100 draws, 2 seeds, 3 tasks, `--optimize`. `wiring_report` is the complete `run_pipeline.py` report built from the lesion sweep's intact jobs (no duplicate simulations); intact and lesion tables come from one archive pass. The reducer computes the γ KC appendix once (`--appendix-out`), even if the response gate fails |
| Rewire lookahead | `1d0ce86` | About a quarter of the workers rewire ahead, so faster simulations do not wait on rewiring |
| Report spectra without Laplacian factorization | `160e5fb` | `spectral_radii` computes only the two reported radii on MaleCNS-sized graphs |
| Responsiveness floor ignores failed graphs | `18a4a44` | An invalid graph can no longer move the NMF separability cutoff for the others |
| Inference guards | `0bc1d60`, `1950d96` | `intact_wiring` decisions are withheld when the three-task response gate fails; lesion and NMF rank decisions are withheld when null calibration fails or a rung has fewer than two distinct wirings; the sign-flip test is withheld if native seeds are missing; lesion inference is withheld if a matched control misses its region or degree strata (`control_matching` in `report.json`; MaleCNS controls match exactly) |
| Shared Slurm deadline, Torch setup | `99cf779` | `SWEEP_DEADLINE` passes one absolute `--deadline` to every job; `setup_torch.sh` installs `gymnasium` for `--optimize` and checks imports |

**Measured locally on MaleCNS (merged code).** A rung 3 sweep with 3 tasks, 5 lesion conditions, 4 draws, 1 seed and 4 workers took 720 s wall and 2,455 CPU-s for 78 pairs, about 31 CPU-s per pair including rewiring, archiving and analysis (about 73 before). Peak memory 2.9 GB. All 12 rung 3 draws again failed the activity guard; native readouts were looming 12.7 Hz, vinegar 6.65 Hz (97 MBONs) and courtship 0.0 Hz (4 cells).

**Torch plan.** The 15,030 pairs are divided across 12 shards × 32 CPUs with a single reducer, which runs the appendix once. Estimate from local timings: about 120 CPU-hours; after jobs start, about 1–1.5 hours with all shards at once, or about 5 hours with `MAX_CONCURRENT=1` on a 32-CPU total allowance. The job time limits allow at most 36 hours for rehearsal plus full run at one shard at a time, before queue delays. Use the shared cutoff in the [Torch guide](docs/torch-pilot.md). Actual Torch performance is unmeasured until the rehearsal.

**Decisions still open before the run.** (1) Activity guard for shuffled graphs: every local MaleCNS rung 3 draw failed only on `vnc_efferent` (94 cells) and `efferent_descending` (4 cells) at 0.93× global activity ([open decision 6](IMPLEMENTATION_PLAN.md)). (2) Rung 5 radius from anatomy. (3) Courtship readout: 0.17 Hz (0.0 Hz on its lesion-free readout), below the 1 Hz gate. With courtship in the design, `wiring_report` stops at the gate and `intact_wiring` reports descriptive ranks only, so the wiring test makes no decision until courtship responds. The lesion tests (vinegar versus looming) are unaffected.

---

## Quick Environment Note

- **Running tests**: `python3 -m pytest -v` works directly in the repository without an editable install because `[tool.pytest.ini_options]` in [pyproject.toml](pyproject.toml) sets `pythonpath = ["src"]` and `testpaths = ["tests"]`.
- **Running standalone scripts / one-liners**: prefix with `PYTHONPATH=src python3 ...`, or optionally run `pip install -e . --no-build-isolation --no-deps` outside the sandbox if you want `import connectome` available globally in your Python environment.

---

## How to Progress in a New Thread & Use Skills Effectively

### 1. Always-On Rules (`AGENTS.md`)
[AGENTS.md](AGENTS.md) is automatically loaded in every new thread in this workspace. It enforces:
- **1-module-per-proposal-line separation**: keep core modules under `src/connectome/` minimal (~60–150 LOC).
- **Frozen contracts & layer boundaries**: import `Connectome`, `SimResult`, `PairedSimResult` solely from `src/connectome/types.py`, never mutate dataclasses in place, and never import upward across layers (Layer 0 -> Layer 5).
- **Read-only `reference/` & scope exclusions**: never modify or import code from `reference/`; no browser UI, Vite, Three.js, WebAssembly, MuJoCo, Node.js, JAX/OGBench, or monolithic batch scripts.
- **Scientific & testing invariants**: strictly nested 5-rung wiring ladder (equal-weight `w(A->B) == w(C->D)` or margin-preserving Rungs 3–5 fixing row/col sums; Rung 5 inheriting Rung 4 region pairs + proximity) with Besag–Clifford draws (`B >= 99`, `100` recommended for inferential 5-rung Holm sweeps; `B = 4–20` for smoke runs), whole-wiring-first lesions (`rewire -> apply_lesion -> run_experiment`), Step 3 `rush_hour_check`, Step 4 multi-graph `calibrate_shuffle` (beyond single-seed smoke checks), paired `PairedSimResult` experiments, matching `tests/test_<module>.py`, and one atomic git commit per module/rung after `python3 -m pytest -v` passes.

### 2. When and How Each Workspace Skill Applies

| Skill | Path | When to Use | What It Enforces & Key Commands |
|---|---|---|---|
| `connectome-module` | [.agents/skills/connectome-module/SKILL.md](.agents/skills/connectome-module/SKILL.md) | Creating, editing, or reviewing any module in `src/connectome/` and its `tests/test_<module>.py`. | Enforces layer boundaries, frozen `types.py` contracts, ~60–150 LOC, `np.random.default_rng(seed)`, registry/dispatch patterns, fast synthetic tests (`make_synthetic_connectome`), and atomic `feat(<module>): ...` commits.<br>Checks: `python3 -m pytest -v tests/test_<module>.py`, `python3 -m pytest -v`, `wc -l src/connectome/<module>.py`, `grep -rn "reference" src/ tests/ \|\| true` |
| `wiring-nulls` | [.agents/skills/wiring-nulls/SKILL.md](.agents/skills/wiring-nulls/SKILL.md) | Working on `wiring.py`, `sim.py` (`rush_hour_check`), `hypothesis.py`, lesions, or null calibration. | Codifies `rewire(conn, mode, seed=0, **kwargs)` for `standard` and strictly nested Rungs 1–5 (equal-weight/margin-preserving `rung3_degree_strength_swap`, `rung4_region_swap`, and `rung5_spatial_swap` preserving Rung 4 region pairs + proximity), `make_exchangeable_draws` (Besag–Clifford; `B >= 99` / `100` recommended for inferential 5-rung Holm sweeps vs `B = 4–20` smoke runs), `apply_lesion` + `make_matched_random_mask`, `rush_hour_check`, multi-graph `calibrate_shuffle`, and Ikegaya raster shuffles (`isi_shuffle`, `identity_shuffle`, bounded `margin_swap` reporting `accepted_swaps`).<br>Checks: `python3 -m pytest -v tests/test_wiring.py`, `python3 -m pytest -v tests/test_hypothesis.py`, and `wiring_diagnostics` check. |
| `swarm-layer` | [.agents/skills/swarm-layer/SKILL.md](.agents/skills/swarm-layer/SKILL.md) | Coordinating `/swarm` workers for any dependency wave (Waves 1–6). | Advances strictly one wave at a time with disjoint file ownership, `workspace="share"` for parallel authors (land/merge changes before `swarm(action="kill")`), `workspace="inherit"` for read-only verifiers, peer-to-peer handoffs (`@verifier [ready] ...`), and wave gates (`python3 -m pytest -v`, `git status -s`, `git log --oneline -n 5`, clean `reference/`). |
| `hpc-sweep` | [.agents/skills/hpc-sweep/SKILL.md](.agents/skills/hpc-sweep/SKILL.md) | Loading MaleCNS / `aragon.csv` data, running `10^x` CPU/Slurm sweeps, reducing `100 -> 1` results, or scoring Appendix γ KC alignment. | Specifies local MaleCNS paths (`reference/connectome-exploration/site/public/data/` for `graph_w3.bin`, `neurons.bin`, `ntsign.bin`, `meta.json`), `.npz` caching, `SweepConfig` + `iter_jobs(cfg, shard_id, num_shards)` Slurm sharding, SHA-256 `wiring_fingerprint`, `.tmp.npz` -> `.npz` atomic writes under `outputs/`, `aggregate.py`/`results.py` reductions, and `appendix.py`/`hypothesis.py` checks.<br>Smoke command: `python3 scripts/run_pipeline.py --synthetic --n-draws 4 --n-seeds 2` |

### 3. Phase 2 quick commands

```bash
python3 scripts/calibrate_drive.py --data-dir reference/connectome-exploration/site/public/data --n-jobs 9 --out outputs/malecns/drive_calibration.json
python3 scripts/run_dissociation.py --synthetic --n-draws 4 --n-seeds 2 --n-jobs 4 --extra-tasks female_fly   # 2x2x2 smoke
python3 scripts/run_pipeline.py --synthetic --n-draws 4 --n-seeds 2 --nmf                                       # wiring null + NMF separability
bash scripts/submit_sweep.sh ACCOUNT rehearse --radius R                                                     # Torch rehearsal: full design at 4 draws, 2 shards
bash scripts/submit_sweep.sh ACCOUNT full --radius R                                                         # Torch full design: 15,030 pairs, 12 x 32 CPUs (fast = alias)
MAX_CONCURRENT=1 bash scripts/submit_sweep.sh ACCOUNT full --radius R                                        # same, when 32 CPUs is the total allowance
```

### 4. Copy-Pasteable Starter Prompts for `/swarm`

#### Start Wave 1 (`data.py` + `wiring.py`)
```text
/swarm Execute Wave 1 of IMPLEMENTATION_PLAN.md and PROGRESS.md.

First read:
- IMPLEMENTATION_PLAN.md
- PROGRESS.md
- response.txt
- .agents/skills/swarm-layer/SKILL.md
- .agents/skills/connectome-module/SKILL.md
- .agents/skills/wiring-nulls/SKILL.md

Spawn 3 workers with strict disjoint file ownership (use workspace="share" for parallel authors and workspace="inherit" for verifier, landing author shares before killing):
1. `worker-data`: owns `src/connectome/data.py` and `tests/test_data.py`. Implement `load_connectome`, `load_binary_connectome` (matching read-only `reference/connectome-exploration/site/public/data/`), `save_npz`, `load_npz`, `select_population`, `load_mask`, and `make_synthetic_connectome`.
2. `worker-wiring`: owns `src/connectome/wiring.py` and `tests/test_wiring.py`. Implement `rewire` (`standard` + strictly nested Rungs 1–5: equal-weight/margin-preserving Rungs 3–5 tested on unequal-weight graphs for both row and column sums, with Rung 5 inheriting Rung 4 region pairs), `make_exchangeable_draws` (Besag–Clifford), `apply_lesion`, `make_matched_random_mask`, `wiring_diagnostics`, and `wiring_fingerprint`.
3. `verifier`: verifies layer boundaries (Layer 1 imports only `connectome.types`), LOC (~60–150 per core module where practical, zero `reference/` edits or imports), runs `python3 -m pytest -v`, creates the 3 atomic commits in order (`feat(data): ...`, `feat(wiring): ...`, `test(wiring): ...`), and updates `PROGRESS.md` to mark Wave 1 DONE with commit hashes and test counts (in a `docs: update PROGRESS.md for Wave 1` commit or included per swarm gate).
```

#### Template for Waves 2–6
```text
/swarm Execute Wave <N> of IMPLEMENTATION_PLAN.md and PROGRESS.md.

First read IMPLEMENTATION_PLAN.md, PROGRESS.md, .agents/skills/swarm-layer/SKILL.md, .agents/skills/connectome-module/SKILL.md, and any wave-relevant skill (wiring-nulls for Wave 2/5, hpc-sweep for Wave 3/4/6).

Enforce strict disjoint file ownership matching the Wave <N> row in PROGRESS.md, respect dependency order inside the wave (e.g., sim -> experiments in Wave 2; aggregate & appendix -> results in Wave 4), use workspace="share" for parallel writers and land all work before killing workers, pass `python3 -m pytest -v` and layer/LOC/reference checks, create the planned atomic git commits in order, and update PROGRESS.md with the completed Wave <N> commit hashes and pytest results before finishing.
```
