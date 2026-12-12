#!/bin/bash
# Submit multi-CPU Torch sweeps. Each array task runs one block shard on --cpus-per-task CPUs.
#   bash scripts/submit_sweep.sh ACCOUNT DESIGN [SHARDS] [extra CLI args...]
# DESIGN (see docs/torch-pilot.md, "Two-day plan"):
#   rehearse  fast sweep at 4 draws per rung on 2 shards -> outputs/torch-rehearsal (about 1 h). Needs --radius.
#   fast      lesion 2x2x2 sweep, 99 draws per rung, 1 seed, 20 shards; it also yields the intact
#             wiring test. Submits the gamma KC appendix job alongside. Needs --radius.
#   appendix  simulated vs recorded gamma KC comparison only (one job).
#   calibrate | wiring | dissociation | all   individual stages with the original 16-CPU defaults.
# Env: CPUS, MEM, TIME (array tasks), SUMMARY_CPUS, SUMMARY_MEM, SUMMARY_TIME (reducer),
#      MAX_CONCURRENT (20), SWEEP_OUTPUT (outputs/torch). Unset values take the design's defaults.
set -euo pipefail
cd "$(dirname "$0")/.."
account=${1:?Pass the exact Account value from my_slurm_accounts}
design=${2:?Expected rehearse, fast, appendix, calibrate, wiring, dissociation or all}
shift 2
case "$design" in
  rehearse) default_shards=2 ;;
  fast) default_shards=20 ;;
  *) default_shards=50 ;;
esac
shards=$default_shards
if [[ ${1:-} =~ ^[0-9]+$ ]]; then shards=$1; shift; fi
[[ $shards -ge 1 ]] || { echo "SHARDS must be a positive integer" >&2; exit 2; }
[[ -x .venv/bin/python ]] || { echo "Run scripts/setup_torch.sh first" >&2; exit 1; }
for f in meta.json neurons.bin ntsign.bin graph_w3.bin; do
  [[ -s "input/$f" ]] || { echo "Missing input/$f" >&2; exit 1; }
done
mkdir -p logs

if [[ $design == rehearse || $design == fast ]]; then
  [[ " $* " == *" --radius "* ]] || { echo "$design needs --radius (rung 5 spatial swap radius)" >&2; exit 2; }
  # Sized from measured MaleCNS costs: ~90 s CPU per paired run, ~110 s per rung 3-5 rewire,
  # 3.2 GB peak per rewiring worker. One shard of the fast design finishes in about 30 min.
  cpus=${CPUS:-20} mem=${MEM:-64G} time=${TIME:-02:00:00}
  sum_cpus=${SUMMARY_CPUS:-8} sum_mem=${SUMMARY_MEM:-64G} sum_time=${SUMMARY_TIME:-04:00:00}
else
  cpus=${CPUS:-16} mem=${MEM:-32G} time=${TIME:-08:00:00}
  sum_cpus=${SUMMARY_CPUS:-$cpus} sum_mem=${SUMMARY_MEM:-$mem} sum_time=${SUMMARY_TIME:-$time}
fi
batch=(sbatch --parsable --account="$account")
array_res=(--cpus-per-task="$cpus" --mem="$mem" --time="$time")
sum_res=(--cpus-per-task="$sum_cpus" --mem="$sum_mem" --time="$sum_time")

submit_design() {  # design dependency extra-args...
  local name=$1 dep=$2; shift 2
  local after=()
  [[ -n $dep ]] && after=(--dependency="afterok:$dep" --kill-on-invalid-dep=yes)
  local array summary
  array=$("${batch[@]}" "${array_res[@]}" ${after[@]+"${after[@]}"} --job-name="connectome-$name" \
    --array="0-$((shards - 1))%${MAX_CONCURRENT:-20}" scripts/torch_sweep.sbatch "$name" run "$@")
  array=${array%%;*}
  summary=$("${batch[@]}" "${sum_res[@]}" --dependency="afterok:$array" --kill-on-invalid-dep=yes \
    --job-name="connectome-$name-summary" scripts/torch_sweep.sbatch "$name" summarize "$@")
  echo "$name array=$array summary=${summary%%;*}" | tee -a "logs/jobs-$name-$array.txt"
}

submit_appendix() {  # 60 independent 2 s vinegar trials over 20 CPUs: about 15 min.
  local job
  job=$("${batch[@]}" --cpus-per-task="${APPENDIX_CPUS:-20}" --mem="${APPENDIX_MEM:-48G}" \
    --time="${APPENDIX_TIME:-01:00:00}" --job-name=connectome-appendix scripts/torch_sweep.sbatch appendix run)
  echo "appendix job=${job%%;*}"
}

case "$design" in
  rehearse)
    export SWEEP_OUTPUT=${SWEEP_OUTPUT:-outputs/torch-rehearsal}
    submit_design dissociation "" --n-draws 4 --n-seeds 1 "$@" ;;
  fast)
    submit_design dissociation "" --n-draws 99 --n-seeds 1 "$@"
    submit_appendix ;;
  appendix) submit_appendix ;;
  calibrate)
    job=$("${batch[@]}" "${array_res[@]}" --job-name=connectome-calibrate scripts/torch_sweep.sbatch calibrate run "$@")
    echo "calibrate job=${job%%;*}" ;;
  wiring|dissociation) submit_design "$design" "" "$@" ;;
  all)
    cal=$("${batch[@]}" "${array_res[@]}" --job-name=connectome-calibrate scripts/torch_sweep.sbatch calibrate run)
    cal=${cal%%;*}
    echo "calibrate job=$cal"
    submit_design wiring "$cal" "$@"
    submit_design dissociation "$cal" "$@" ;;
  *) echo "Unknown design $design" >&2; exit 2 ;;
esac
