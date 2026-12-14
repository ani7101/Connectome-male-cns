#!/bin/bash
# LIF step benchmark (export). See scripts/bench_sim.py. Submit from the project root on the HPC.
#SBATCH --job-name=bench-export
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
ROOT=/scratch/<NETID>/connectome-shuffling
PY=/scratch/<NETID>/connectome/env/bin/python
export HOME=$ROOT/home NUMBA_CACHE_DIR=$ROOT/cache/numba PYTHONPATH=$ROOT/src
mkdir -p "$HOME" "$NUMBA_CACHE_DIR" "$ROOT/logs" "$ROOT/results" "$ROOT/cache/bench"
cd "$ROOT"
SECONDS=0
"$PY" scripts/bench_sim.py export
echo "elapsed ${SECONDS}s"
