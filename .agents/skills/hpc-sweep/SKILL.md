---
name: hpc-sweep
description: Run 10^x connectome wiring sweeps locally on CPU or on NYU HPC (Slurm array shards), verify wiring fingerprints, reduce 100->1 gamma KC and whole-brain results, and score Appendix sim-vs-real traces.
---

# CPU & NYU HPC Sweep Workflow

Use this skill when loading local MaleCNS data, running `10^x` sweeps (`1, 10, 100, ...`) via `runner.py`, reducing `100 -> 1` outputs (`results.py`, `aggregate.py`), or scoring Appendix γ KC alignment (`appendix.py`, `hypothesis.py`).

## 1. Local MaleCNS & Empirical Data Paths

- **Read-only binary MaleCNS files** (already present locally):
  `reference/connectome-exploration/site/public/data/` contains `graph_w3.bin`, `neurons.bin`, `ntsign.bin`, and `meta.json` (load via `load_binary_connectome(data_dir)`).
- **Tabular MaleCNS exports** (`male-cns:v1.0`, `min_synapses=5`):
  Load CSV/Parquet/Feather edge + neuron tables via `load_connectome(edges_path, neurons_path, min_synapses=5)` and cache once to `.npz` with `save_npz` / `load_npz` for fast Slurm worker startup.
- **Empirical γ Kenyon cell data**:
  Load `aragon.csv` (when available locally) via `load_empirical_kc(path)`; omit `path` to use the built-in literature fallback for tests/smoke runs.
- Never write outputs or caches into `reference/`; write runs under `outputs/` (gitignored).

## 2. Deterministic `10^x` Sharding & Fingerprint Verification

- `SweepConfig(rungs, n_draws, experiments, lesions, n_seeds, base_seed, out_dir, n_jobs)` defines the full `(rung, draw, experiment, lesion, seed)` Cartesian job grid.
- Partition cleanly across Slurm array tasks via `iter_jobs(cfg, shard_id, num_shards)` (`shard_id = SLURM_ARRAY_TASK_ID`, `0 <= shard_id < num_shards`) so shards cover 100% of jobs with zero overlap.
- Each job writes atomically (`.tmp.npz` -> `.npz`) with `wiring_fingerprint(conn)` (SHA-256) stored in metadata so resumed sweeps verify wiring identity and skip completed shards.
- Enforce `rush_hour_check` on every run and record its pass/fail flag alongside `delta_rates_hz`.

## 3. `100 -> 1` Reduction & Appendix Scoring

- **Population selectors**: `^KCg(?:-|$)` (γ Kenyon cells for vinegar), `^LPLC2$` (looming threat), `^LC10a$` and `^pC1_` (female fly courtship), or JSON lesion masks via `load_mask`.
- **`aggregate.py`**: compute trial summaries (`mean`, `SD`, `SEM`, `median`, `IQR`, `95% bootstrap CI`, `CV`) and decompose variance into **within-draw seed variance**, **between-draw wiring variance**, and **between-experiment variance**.
- **`results.py`**: reduce `N -> 1` tables for γ Kenyon cells, whole-brain activations, and whole-wiring-first lesion deficits (`intact - lesion`, `AB - (A + B)` interaction).
- **`appendix.py` & `hypothesis.py`**: convolve simulated γ KC rates with `calcium_filter(rates_hz, bin_ms=50.0, tau_rise=0.15, tau_decay=1.0)`, run `compare_sim_vs_real`, and test significance with `test_sim_vs_real_null` (KS, Mann–Whitney U, 1D Wasserstein, permutation p-value) and 5-rung Holm-corrected `test_wiring_null`.

## Validation & Sweep Commands

```bash
# Unit tests for sweep, reduction, and appendix modules
python3 -m pytest -v tests/test_runner.py tests/test_aggregate.py tests/test_results.py tests/test_appendix.py

# Synthetic local smoke run
python3 scripts/run_pipeline.py --synthetic --n-draws 4 --n-seeds 2

# Example Slurm array invocation (100 draws -> 10 shards)
# sbatch --array=0-9 --cpus-per-task=8 --wrap="python3 scripts/run_pipeline.py --n-draws 100 --n-seeds 5 --shard-id \$SLURM_ARRAY_TASK_ID --num-shards 10 --n-jobs 8"
```
