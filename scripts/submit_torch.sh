#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
account=${1:?Pass the exact Account value from my_slurm_accounts}
seeds=${2:-100}
case "$seeds" in
  2) limit=2 ;;
  100) limit=6 ;;
  *) echo "Expected 2 or 100 seeds" >&2; exit 2 ;;
esac
[[ -x .venv/bin/python ]] || { echo "Prepare .venv first" >&2; exit 1; }
for f in meta.json neurons.bin ntsign.bin graph_w3.bin; do
  [[ -s "input/$f" ]] || { echo "Missing input/$f" >&2; exit 1; }
done
mkdir -p logs
batch=(sbatch --parsable --account="$account")
array=$("${batch[@]}" --array="0-$((3 * seeds - 1))%$limit" scripts/torch_pilot.sbatch run "$seeds")
array=${array%%;*}
echo "Array $array" | tee "logs/jobs-$array.txt"
summary=$("${batch[@]}" --dependency="afterok:$array" --kill-on-invalid-dep=yes --job-name=connectome-summary scripts/torch_pilot.sbatch summarize "$seeds")
echo "Summary ${summary%%;*}" | tee -a "logs/jobs-$array.txt"
