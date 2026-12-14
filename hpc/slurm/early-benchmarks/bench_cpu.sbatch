#!/bin/bash
# LIF step benchmark (cpu). See scripts/bench_sim.py. Submit from the project root on the HPC.
#SBATCH --job-name=bench-cpu
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
ROOT=/scratch/<NETID>/connectome-shuffling
PY=/scratch/<NETID>/connectome/env/bin/python
export HOME=$ROOT/home NUMBA_CACHE_DIR=$ROOT/cache/numba PYTHONPATH=$ROOT/src
mkdir -p "$HOME" "$NUMBA_CACHE_DIR" "$ROOT/logs" "$ROOT/results" "$ROOT/cache/bench"
cd "$ROOT"
SECONDS=0
"$PY" scripts/bench_sim.py cpu --procs 32 --json results/bench_cpu_${SLURM_JOB_ID}.json
echo "elapsed ${SECONDS}s"
