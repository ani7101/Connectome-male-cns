#!/bin/bash
#SBATCH --job-name=connectome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python_bin=${PILOT_PYTHON:-"$PWD/.venv/bin/python"}
run_dir=${PILOT_OUTPUT:-outputs/torch-native}
data_dir=${PILOT_DATA:-input}
args=(--native-only --data-dir "$data_dir" --n-seeds 2 --out-dir "$run_dir")
echo "UTC $(date -u) host=$(hostname) job=${SLURM_JOB_ID:?} task=${SLURM_ARRAY_TASK_ID:-summary}"
"$python_bin" -c 'import sys, numpy, scipy, pandas; print(sys.version, numpy.__version__, scipy.__version__, pandas.__version__)'
case "${1:-}" in
  run)
    [[ ${SLURM_ARRAY_TASK_COUNT:?} == 6 ]]
    args+=(--shard-id "${SLURM_ARRAY_TASK_ID:?}" --num-shards 6)
    ;;
  summarize)
    for task in looming_threat vinegar female_fly; do
      for seed in 0000 0001; do
        archive="$run_dir/standard/draw_0000/$task/intact/seed_$seed.npz"
        [[ -s "$archive" ]] || { echo "Missing $archive" >&2; exit 1; }
      done
    done
    ;;
  *) echo 'Expected run or summarize' >&2; exit 2 ;;
esac
time "$python_bin" -u scripts/run_pipeline.py "${args[@]}"
echo "Completed $(date -u)"
