#!/bin/bash
# One draw of each shuffle kind on the full MaleCNS graph, one array task (fresh process) per kind.
# Submit from the project root on the HPC:  sbatch hpc/run_all_kinds.sbatch [extra args]
#SBATCH --job-name=wiring-kinds
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=cpu_short
#SBATCH --array=0-5
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
KINDS=(native full sign within_neuron degree region)
KIND=${KINDS[$SLURM_ARRAY_TASK_ID]}
ROOT=/scratch/<NETID>/connectome-shuffling
PY=/scratch/<NETID>/connectome/env/bin/python
export HOME=$ROOT/home NUMBA_CACHE_DIR=$ROOT/cache/numba PYTHONPATH=$ROOT/src
mkdir -p "$HOME" "$NUMBA_CACHE_DIR" "$ROOT/logs" "$ROOT/results"
cd "$ROOT"
SECONDS=0
"$PY" scripts/run_all_kinds.py --data-dir data/raw --cache-dir cache/graph --hub-dir cache/hubs \
    --kinds "$KIND" --out "results/kinds_${SLURM_ARRAY_JOB_ID}_${KIND}.json" "$@"
echo "elapsed ${SECONDS}s"
