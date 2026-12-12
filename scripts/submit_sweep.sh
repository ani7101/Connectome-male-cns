#!/bin/bash
# Submit multi-CPU Torch sweeps. Each array task runs one block shard on --cpus-per-task CPUs
# (32 by default, the per-job ceiling we plan for; CPUS=16 etc. lowers it).
#   bash scripts/submit_sweep.sh ACCOUNT DESIGN [SHARDS] [extra CLI args...]
# DESIGN (see docs/torch-pilot.md, "Full design on Torch"):
#   full      the whole design in one sweep: 5 rungs x 100 draws, 3 tasks (vinegar, looming, courtship),
#             2 seeds, intact + lesions A/B + matched controls, NMF, the full run_pipeline.py wiring report
#             (gate, integration, variance, wiring test, appendix, joint Holm, spectra, efficiency search)
#             from the same intact jobs, including a single gamma KC appendix calculation. 12 shards. Needs --radius.
#   fast      alias of full (kept so older commands still run the whole design).
#   rehearse  full at 4 draws per rung on 2 shards -> outputs/torch-rehearsal (about 10 min). Needs --radius.
#   appendix  simulated vs recorded gamma KC comparison only (one job).
#   calibrate | wiring | dissociation | all   individual stages (25 shards, 112G by default;
#             calibration alone keeps 64G because it never rewires).
# Env: CPUS, MEM, TIME (array tasks), SUMMARY_CPUS, SUMMARY_MEM, SUMMARY_TIME (reducer),
#      APPENDIX_CPUS, APPENDIX_MEM, APPENDIX_TIME, MAX_CONCURRENT (20 array tasks at once; set 1 if
#      32 CPUs is your total allowance), SWEEP_OUTPUT (outputs/torch). Unset values take the defaults.
set -euo pipefail
cd "$(dirname "$0")/.."
account=${1:?Pass the exact Account value from my_slurm_accounts}
design=${2:?Expected full, rehearse, appendix, calibrate, wiring, dissociation or all}
shift 2
[[ $design == fast ]] && design=full
case "$design" in
  rehearse) default_shards=2 ;;
  full) default_shards=12 ;;
  *) default_shards=25 ;;
esac
shards=$default_shards
if [[ ${1:-} =~ ^[0-9]+$ ]]; then shards=$1; shift; fi
[[ $shards -ge 1 ]] || { echo "SHARDS must be a positive integer" >&2; exit 2; }
[[ -x .venv/bin/python ]] || { echo "Run scripts/setup_torch.sh first" >&2; exit 1; }
for f in meta.json neurons.bin ntsign.bin graph_w3.bin; do
  [[ -s "input/$f" ]] || { echo "Missing input/$f" >&2; exit 1; }
done
mkdir -p logs

if [[ $design == rehearse || $design == full ]]; then
  [[ " $* " == *" --radius "* ]] || { echo "$design needs --radius (rung 5 spatial swap radius)" >&2; exit 2; }
  # Sized from measured MaleCNS costs: ~15 s CPU per paired run with the event-driven simulator
  # (4 concurrent workers), 84-160 s per rung 3-5 rewire, 3.2 GB peak per rewiring worker
  # (about 12 rewires run ahead on 32 workers). One 32-CPU shard of the full design
  # (~1,250 pairs) finishes in about 15-25 min.
  cpus=${CPUS:-32} mem=${MEM:-112G} time=${TIME:-02:00:00}
  sum_cpus=${SUMMARY_CPUS:-8} sum_mem=${SUMMARY_MEM:-64G} sum_time=${SUMMARY_TIME:-04:00:00}
else
  # Same runner and worker count as full, so the same memory: concurrent rewires plus 32 simulators.
  cpus=${CPUS:-32} mem=${MEM:-112G} time=${TIME:-08:00:00}
  sum_cpus=${SUMMARY_CPUS:-$cpus} sum_mem=${SUMMARY_MEM:-$mem} sum_time=${SUMMARY_TIME:-$time}
fi
for n in "$cpus" "$sum_cpus" "${APPENDIX_CPUS:-30}"; do
  [[ $n =~ ^[1-9][0-9]*$ ]] || { echo "CPU counts must be positive integers, got '$n'" >&2; exit 2; }
done
limit=${MAX_CONCURRENT:-20}
[[ $limit =~ ^[1-9][0-9]*$ ]] || { echo "MAX_CONCURRENT must be positive" >&2; exit 2; }
batch=(sbatch --parsable --account="$account")
# Use one absolute cluster-local cutoff across submissions, dependencies and retries.
if [[ -n ${SWEEP_DEADLINE:-} ]]; then
  [[ $SWEEP_DEADLINE =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}$ ]] || {
    echo "SWEEP_DEADLINE must be YYYY-MM-DDTHH:MM:SS in cluster time" >&2
    exit 2
  }
  batch+=(--deadline="$SWEEP_DEADLINE")
fi
array_res=(--cpus-per-task="$cpus" --mem="$mem" --time="$time")
sum_res=(--cpus-per-task="$sum_cpus" --mem="$sum_mem" --time="$sum_time")
cal_res=(--cpus-per-task="$cpus" --mem="${MEM:-64G}" --time="$time")  # Calibration never rewires.

submit_design() {  # design dependency extra-args...
  local name=$1 dep=$2; shift 2
  local after=()
  [[ -n $dep ]] && after=(--dependency="afterok:$dep" --kill-on-invalid-dep=yes)
  local array summary
  array=$("${batch[@]}" "${array_res[@]}" ${after[@]+"${after[@]}"} --job-name="connectome-$name" \
    --array="0-$((shards - 1))%$limit" scripts/torch_sweep.sbatch "$name" run "$@")
  array=${array%%;*}
  summary=$("${batch[@]}" "${sum_res[@]}" --dependency="afterok:$array" --kill-on-invalid-dep=yes \
    --job-name="connectome-$name-summary" scripts/torch_sweep.sbatch "$name" summarize "$@")
  echo "$name array=$array summary=${summary%%;*}" | tee -a "logs/jobs-$name-$array.txt"
}

submit_appendix() {  # 60 independent 2 s vinegar trials; 30 CPUs run them in two even rounds (~10 min).
  local job
  job=$("${batch[@]}" --cpus-per-task="${APPENDIX_CPUS:-30}" --mem="${APPENDIX_MEM:-72G}" \
    --time="${APPENDIX_TIME:-01:00:00}" --job-name=connectome-appendix scripts/torch_sweep.sbatch appendix run)
  echo "appendix job=${job%%;*}" | tee "logs/jobs-appendix-${job%%;*}.txt"
}

case "$design" in
  rehearse)
    export SWEEP_OUTPUT=${SWEEP_OUTPUT:-outputs/torch-rehearsal}
    submit_design dissociation "" --n-draws 4 --n-seeds 2 --extra-tasks female_fly --optimize "$@" ;;
  full)
    submit_design dissociation "" --n-draws 100 --n-seeds 2 --extra-tasks female_fly --optimize \
      --appendix-out "${SWEEP_OUTPUT:-outputs/torch}/appendix/appendix.json" "$@" ;;
  appendix) submit_appendix ;;
  calibrate)
    job=$("${batch[@]}" "${cal_res[@]}" --job-name=connectome-calibrate scripts/torch_sweep.sbatch calibrate run "$@")
    echo "calibrate job=${job%%;*}" ;;
  wiring|dissociation) submit_design "$design" "" "$@" ;;
  all)
    cal=$("${batch[@]}" "${cal_res[@]}" --job-name=connectome-calibrate scripts/torch_sweep.sbatch calibrate run)
    cal=${cal%%;*}
    echo "calibrate job=$cal"
    submit_design wiring "$cal" "$@"
    submit_design dissociation "$cal" "$@" ;;
  *) echo "Unknown design $design" >&2; exit 2 ;;
esac
