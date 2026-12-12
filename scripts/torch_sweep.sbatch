#!/bin/bash
# Multi-CPU NYU Torch worker for calibration, wiring and lesion-dissociation sweeps.
# Usage (via scripts/submit_sweep.sh): sbatch torch_sweep.sbatch DESIGN STAGE [extra CLI args]
#   DESIGN: calibrate | wiring | dissociation | appendix      STAGE: run (array shard) | summarize (reduce)
#SBATCH --job-name=connectome-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=112G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
# One process per CPU; keep BLAS single-threaded inside each worker.
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python_bin=${SWEEP_PYTHON:-"$PWD/.venv/bin/python"}
design=${1:?Expected calibrate, wiring, dissociation or appendix}
stage=${2:?Expected run or summarize}
shift 2
out_root=${SWEEP_OUTPUT:-outputs/torch}
calibration="$out_root/drive_calibration.json"
# Reuse the committed MaleCNS calibration (same input files) unless a fresh one was computed here.
drive=$calibration
[[ -s $drive ]] || drive=config/malecns_drive_calibration.json
cal_args=()
[[ -s $drive ]] && cal_args=(--drive-calibration "$drive")
cpus=${SLURM_CPUS_PER_TASK:-1}
echo "UTC $(date -u) host=$(hostname) job=${SLURM_JOB_ID:?} task=${SLURM_ARRAY_TASK_ID:-none} cpus=$cpus design=$design stage=$stage"
"$python_bin" -c 'import sys, numpy, scipy, pandas, sklearn; print(sys.version, numpy.__version__, scipy.__version__, pandas.__version__, sklearn.__version__)'

case "$design" in
  calibrate)
    time "$python_bin" -u scripts/calibrate_drive.py --data-dir input --n-jobs "$cpus" --out "$calibration" "$@"
    exit 0 ;;
  appendix)
    time "$python_bin" -u scripts/run_pipeline.py --appendix-only --data-dir input --n-jobs "$cpus" \
      --out-dir "$out_root/appendix" ${cal_args[@]+"${cal_args[@]}"} "$@"
    exit 0 ;;
  wiring) script=scripts/run_pipeline.py; args=(--nmf --out-dir "$out_root/wiring") ;;
  dissociation) script=scripts/run_dissociation.py; args=(--out-dir "$out_root/dissociation") ;;
  *) echo "Unknown design $design" >&2; exit 2 ;;
esac
args+=(--data-dir input --n-jobs "$cpus" --shard-strategy block ${cal_args[@]+"${cal_args[@]}"})
case "$stage" in
  run) args+=(--shard-id "${SLURM_ARRAY_TASK_ID:?}" --num-shards "${SLURM_ARRAY_TASK_COUNT:?}") ;;
  summarize) ;;  # Unsharded rerun verifies every archive, fills gaps, then reduces once.
  *) echo "Expected run or summarize" >&2; exit 2 ;;
esac
time "$python_bin" -u "$script" "${args[@]}" "$@"
echo "Completed $(date -u)"
