#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
account=${1:?Pass the exact Account value from my_slurm_accounts}
[[ -x .venv/bin/python ]] || { echo "Prepare .venv first" >&2; exit 1; }
for f in meta.json neurons.bin ntsign.bin graph_w3.bin; do
  [[ -s "input/$f" ]] || { echo "Missing input/$f" >&2; exit 1; }
done
mkdir -p logs
batch=(sbatch --parsable --account="$account")
array=$("${batch[@]}" --array=0-5%2 scripts/torch_pilot.sbatch run)
array=${array%%;*}
echo "Array $array" | tee "logs/jobs-$array.txt"
summary=$("${batch[@]}" --dependency="afterok:$array" --kill-on-invalid-dep=yes --job-name=connectome-summary scripts/torch_pilot.sbatch summarize)
echo "Summary ${summary%%;*}" | tee -a "logs/jobs-$array.txt"
