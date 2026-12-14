#!/bin/bash
# DNp01 inputs under each shuffle (scripts/example_giant_fiber.py), one array task per kind.
#SBATCH --job-name=wiring-dnp01
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=cpu_short
#SBATCH --array=0-5
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
KINDS=(native full sign within_neuron degree region)
ROOT=/scratch/<NETID>/connectome-shuffling
export HOME=$ROOT/home NUMBA_CACHE_DIR=$ROOT/cache/numba PYTHONPATH=$ROOT/src
cd "$ROOT"
/scratch/<NETID>/connectome/env/bin/python scripts/example_giant_fiber.py --data-dir data/raw \
    --cache-dir cache/graph --hub-dir cache/hubs --kinds "${KINDS[$SLURM_ARRAY_TASK_ID]}"
