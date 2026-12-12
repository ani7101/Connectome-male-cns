#!/bin/bash
# Submit multi-CPU Torch sweeps. Each array task runs one block shard on --cpus-per-task CPUs.
#   bash scripts/submit_sweep.sh ACCOUNT DESIGN [SHARDS] [extra CLI args...]
# DESIGN: calibrate | wiring | dissociation | all (calibrate, then both sweeps after it succeeds).
# Example: bash scripts/submit_sweep.sh "$account" dissociation 50 --n-draws 100 --n-seeds 2 --radius R
# Env: CPUS (default 16), MEM (32G), TIME (08:00:00), MAX_CONCURRENT (20), SWEEP_OUTPUT (outputs/torch).
set -euo pipefail
cd "$(dirname "$0")/.."
account=${1:?Pass the exact Account value from my_slurm_accounts}
design=${2:?Expected calibrate, wiring, dissociation or all}
shards=${3:-50}
shift $(( $# < 3 ? $# : 3 ))
[[ $shards =~ ^[0-9]+$ && $shards -ge 1 ]] || { echo "SHARDS must be a positive integer" >&2; exit 2; }
[[ -x .venv/bin/python ]] || { echo "Run scripts/setup_torch.sh first" >&2; exit 1; }
for f in meta.json neurons.bin ntsign.bin graph_w3.bin; do
  [[ -s "input/$f" ]] || { echo "Missing input/$f" >&2; exit 1; }
done
mkdir -p logs
res=(--account="$account" --cpus-per-task="${CPUS:-16}" --mem="${MEM:-32G}" --time="${TIME:-08:00:00}")
batch=(sbatch --parsable "${res[@]}")

submit_design() {  # design dependency extra-args...
  local name=$1 dep=$2; shift 2
  local after=()
  [[ -n $dep ]] && after=(--dependency="afterok:$dep" --kill-on-invalid-dep=yes)
  local array summary
  array=$("${batch[@]}" ${after[@]+"${after[@]}"} --job-name="connectome-$name" \
    --array="0-$((shards - 1))%${MAX_CONCURRENT:-20}" scripts/torch_sweep.sbatch "$name" run "$@")
  array=${array%%;*}
  summary=$("${batch[@]}" --dependency="afterok:$array" --kill-on-invalid-dep=yes \
    --job-name="connectome-$name-summary" scripts/torch_sweep.sbatch "$name" summarize "$@")
  echo "$name array=$array summary=${summary%%;*}" | tee -a "logs/jobs-$name-$array.txt"
}

case "$design" in
  calibrate)
    job=$("${batch[@]}" --job-name=connectome-calibrate scripts/torch_sweep.sbatch calibrate run "$@")
    echo "calibrate job=${job%%;*}" ;;
  wiring|dissociation) submit_design "$design" "" "$@" ;;
  all)
    cal=$("${batch[@]}" --job-name=connectome-calibrate scripts/torch_sweep.sbatch calibrate run)
    cal=${cal%%;*}
    echo "calibrate job=$cal"
    submit_design wiring "$cal" "$@"
    submit_design dissociation "$cal" "$@" ;;
  *) echo "Unknown design $design" >&2; exit 2 ;;
esac
