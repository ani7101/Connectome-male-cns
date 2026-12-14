# Reproducing the MaleCNS shuffle, lesion and RL results

This branch (`results/malecns-2026-12`) is a complete, self-contained snapshot: code, input data, calibration, cluster commands, every result table, the analysis scripts and the LaTeX report. Code-only branches (`master`, `feat/*`) do not carry results.

## What is where

| Path | Contents |
|---|---|
| `src/connectome/` | Simulator, wiring rungs, lesions, NMF, hypothesis tests (the `connectome` package) |
| `scripts/run_pipeline.py`, `scripts/run_dissociation.py` | Shuffle (H1, NMF separability) and lesion (DDI) experiments |
| `scripts/power_study.py` | Power, effect sizes and confidence intervals for every test |
| `scripts/rl_base_weights.py`, `scripts/rl_vs_shuffle.py` (+ `plot_*`) | RL weight tuning and the random vs native vs RL comparison |
| `scripts/submit_sweep.sh`, `scripts/torch_sweep.sbatch`, `scripts/setup_torch.sh` | Slurm submission scripts |
| `hpc/slurm/` | Slurm command guide and the full command log (personal details replaced by placeholders) |
| `input/` | MaleCNS v1.0 input files (Git LFS) with `SHA256SUMS` |
| `config/malecns_drive_calibration.json` | Calibrated stimulus amplitudes (from the input population only) |
| `data/aragon_gamma_2p.csv` | Recorded gamma-KC vinegar responses (Aragon et al. 2022, CC BY 4.0; see `data/README.md`) |
| `outputs/power-study/` | Per-run reports and per-graph tables (`data/`) and the power-study tables (Git LFS for large CSVs) |
| `outputs/rl_base/`, `docs/rl-base/`, `models/rl_base/` | RL outputs, figures, tables and saved models |
| `report/` | LaTeX report (`main.tex`, `main.pdf`), figure and table scripts, and `analysis/` (real-vs-simulated checks and the number checker) |
| `IMPLEMENTATION_PLAN.md`, `LOGS.md`, `PROGRESS.md` | Pre-registrations, chronological log, progress table |

## 1. Get the files

```bash
git clone https://github.com/ani7101/Connectome-male-cns.git && cd Connectome-male-cns
git checkout results/malecns-2026-12
git lfs pull
(cd input && shasum -a 256 -c SHA256SUMS)
```

The input files are a binary export of the MaleCNS v1.0 connectome (neurons, transmitter-derived signs, and a CSR graph of connections with at least 3 synapses; the loader keeps connections with at least 5).

## 2. Environment

Cluster simulations used Python 3.12 with `requirements-cluster.txt`; the local analysis used Python 3.13 with `requirements-analysis.txt`.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-cluster.txt
python3 -m pytest -q
```

## 3. Re-run the simulations

The confirmatory runs need a Slurm cluster (about 4,200 CPU-hours in total). `hpc/slurm/README.md` gives every command; replace `<ACCOUNT>` and `<CLUSTER_SSH_HOST>` with your own. In short, from the repository root on the cluster:

```bash
date -d "+47 hours" "+%Y-%m-%dT%H:%M:%S" > SWEEP_DEADLINE
D=$(cat SWEEP_DEADLINE); COMMON="--radius 20000 --guard-min-region-cells 200 --seed 20261213 --calibration-seed 0"
SWEEP_OUTPUT=outputs/confirm-h1 SWEEP_DEADLINE=$D MEM=64G TIME=02:00:00 MAX_CONCURRENT=15 SUMMARY_CPUS=16 SUMMARY_MEM=256G SUMMARY_TIME=12:00:00 bash scripts/submit_sweep.sh <ACCOUNT> wiring 120 $COMMON --n-draws 5000 --n-seeds 2 --experiments looming_threat vinegar female_fly --h1-tasks looming_threat vinegar
SWEEP_OUTPUT=outputs/confirm-lesion SWEEP_DEADLINE=$D MEM=64G TIME=02:00:00 MAX_CONCURRENT=16 SUMMARY_CPUS=16 SUMMARY_MEM=384G SUMMARY_TIME=12:00:00 bash scripts/submit_sweep.sh <ACCOUNT> dissociation 160 $COMMON --n-draws 1000 --n-seeds 4
SWEEP_OUTPUT=outputs/confirm-native32 SWEEP_DEADLINE=$D MEM=64G TIME=02:00:00 MAX_CONCURRENT=1 SUMMARY_CPUS=16 SUMMARY_MEM=64G SUMMARY_TIME=04:00:00 bash scripts/submit_sweep.sh <ACCOUNT> dissociation 1 --rungs --n-seeds 32 --extra-tasks female_fly --guard-min-region-cells 200 --seed 20261213 --calibration-seed 0
```

Small checks run on a laptop, for example the native lesion test with a few seeds:

```bash
python3 scripts/run_dissociation.py --data-dir input --drive-calibration config/malecns_drive_calibration.json --rungs --n-seeds 4 --seed 20261213 --calibration-seed 0 --guard-min-region-cells 200 --out-dir outputs/local-native
```

Copy each run's `report.json` and per-graph tables into `outputs/power-study/data/<run>/` (see `outputs/power-study/README.md`).

### RL runs

The RL jobs reuse the same environment and `input/`. `hpc/slurm/README.md` (section 8) has the Slurm versions with resources; the underlying commands are:

```bash
C="--data-dir input --drive-calibration config/malecns_drive_calibration.json"
python3 scripts/rl_base_weights.py readiness $C --out-dir outputs/rl_base/readiness
python3 scripts/rl_base_weights.py train $C --name generalist --out-dir outputs/rl_base/generalist                       # v1
python3 scripts/rl_base_weights.py train $C --tasks looming_threat --name specialist_looming_threat --out-dir outputs/rl_base/specialist_looming_threat
python3 scripts/rl_base_weights.py train $C --name pilot --iterations 15 --val-every 3 --out-dir outputs/rl_base/pilot_v2  # v2
python3 scripts/rl_base_weights.py test $C --models outputs/rl_base/pilot_v2/models/pilot_top1.json --out-dir outputs/rl_base/pilot_v2_test
M="--main-run outputs/confirm-h1/wiring"   # run A's output folder (needs its trials.csv from the cluster)
python3 scripts/rl_vs_shuffle.py evaluate $M $C --models outputs/rl_base/pilot_v2/models/pilot_top1.json --n-seeds 32 --out-dir outputs/rl_base/rl_vs_shuffle
python3 scripts/rl_vs_shuffle.py shuffles $M $C --rung rung5_spatial_swap --draws 0 100 --out-dir outputs/rl_base/rl_vs_shuffle
python3 scripts/rl_vs_shuffle.py reweight $M $C --models outputs/rl_base/pilot_v2/models/pilot_top1.json --n-draws 199 --out-dir outputs/rl_base/rl_vs_shuffle
python3 scripts/rl_vs_shuffle.py compare $M --out-dir outputs/rl_base/rl_vs_shuffle --primary pilot_top1
python3 scripts/plot_rl_vs_shuffle.py --run outputs/rl_base/rl_vs_shuffle --out docs/rl-base/vs-shuffle
```

The saved models (`models/rl_base/`, `outputs/rl_base/*/models/`) can be loaded without retraining; see `models/rl_base/README.md`.

## 4. Re-run every analysis from the stored tables (no cluster needed)

```bash
D=outputs/power-study/data
python3 scripts/power_study.py --runs $D/rehearsal-4draws $D/full-100-original-guard $D/full-100-reanalysis $D/full-1000 --pool full-100-reanalysis full-1000 --native12 $D/native-12seeds --appendix $D/appendix-original.json --out outputs/power-study
python3 scripts/power_study.py --runs $D/full-1000 $D/confirm-h1 $D/confirm-lesion --pool full-1000 confirm-lesion --native12 $D/confirm-native32 --out outputs/power-study/confirm
```

Both reproduce the stored tables exactly (fixed bootstrap seed).

## 5. Real-versus-simulated checks (local, about 30 minutes on 6 cores)

```bash
python3 report/analysis/real_vs_sim.py audit     --data-dir input --out report/analysis/out
python3 report/analysis/real_vs_sim.py simulate  --data-dir input --drive-calibration config/malecns_drive_calibration.json --out report/analysis/out --seeds 8 --n-jobs 6
python3 report/analysis/real_vs_sim.py mechanism --data-dir input --drive-calibration config/malecns_drive_calibration.json --out report/analysis/out --seeds 8 --n-jobs 6
```

## 6. Rebuild the report

```bash
python3 report/scripts/make_tables.py
python3 report/scripts/make_figures.py
python3 report/analysis/check_numbers.py      # every key number in main.tex is recomputed and must match
cd report && tectonic -X compile main.tex
```

## Seeds

| Run | Seed |
|---|---|
| Earlier runs (rehearsal, 100 and 1,000 draws, 12 native seeds) | 0 |
| Confirmatory runs A, B, C and the RL comparison | 20261213 |
| Known-null calibration in confirmatory runs | 0 (`--calibration-seed 0`) |
| Power-study bootstrap | 20261213 (fixed in `scripts/power_study.py`) |
| Real-vs-simulated local checks | seeds 0-7; lesion controls drawn with seed 20261213 |
