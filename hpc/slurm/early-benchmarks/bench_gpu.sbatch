#!/bin/bash
# LIF step benchmark (gpu). See scripts/bench_sim.py. Submit from the project root on the HPC.
#SBATCH --job-name=bench-gpu
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
ROOT=/scratch/<NETID>/connectome-shuffling
PY=/scratch/<NETID>/envs/exp01/bin/python
export HOME=$ROOT/home NUMBA_CACHE_DIR=$ROOT/cache/numba PYTHONPATH=$ROOT/src
mkdir -p "$HOME" "$NUMBA_CACHE_DIR" "$ROOT/logs" "$ROOT/results" "$ROOT/cache/bench"
cd "$ROOT"
SECONDS=0
"$PY" scripts/bench_sim.py gpu --json results/bench_gpu_${SLURM_JOB_ID}.json
echo "elapsed ${SECONDS}s"
