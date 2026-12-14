# Slurm commands for the MaleCNS shuffle, lesion and RL experiments

This folder records how every cluster job in the project was set up, submitted, controlled and monitored on a Slurm cluster (NYU Torch). The batch scripts themselves are in `scripts/` on `master`: `setup_torch.sh`, `submit_sweep.sh`, `torch_sweep.sbatch`, `submit_torch.sh` and `torch_pilot.sbatch`. The guide in `docs/torch-pilot.md` explains them.

| File | Contents |
|---|---|
| `README.md` | This guide: the commands for each stage, as templates |
| `command-log.md` | Every Slurm command actually run (67 unique commands), in chronological order |
| `early-benchmarks/*.sbatch` | First benchmarking scripts from the wiring-module project (CPU/GPU export and simulation benchmarks, one draw per shuffle kind) |
| `Torch-START-HERE.txt` | The original hand-off instructions for unpacking and verifying the package on the cluster |

## Placeholders

Personal details are removed. Replace these placeholders with your own values:

| Placeholder | Meaning |
|---|---|
| `<NETID>` | Cluster user name (inside commands we use `$USER` where possible) |
| `<ACCOUNT>` | Slurm account to charge (`--account`) |
| `<ACCOUNT_PREFIX>_` | Account prefix used when looping over accounts |
| `<PI>` | PI-specific partition or account suffix |
| `<CLUSTER_SSH_HOST>` | SSH alias of the cluster login node (from `~/.ssh/config`) |
| `<LOCAL_PROJECT>`, `<LOCAL_PATH>`, `<LOCAL_TMP>`, `<LOCAL_FILE>` | Paths on the local laptop |
| `<JOBID>` | A Slurm job ID from an earlier command |
| `<NODE>`, `<LOGIN_NODE>`, `<IP>`, `<EMAIL>`, `<USER>` | Node names, hosts and other identifiers |

The cluster project folder is `/scratch/$USER/connectome-male-cns` (main experiments) and `/scratch/$USER/connectome-rl` (RL).

## 1. Environment (once)

Build the Python environment on a compute node, never on the login node:

```bash
ssh <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && srun --account=<ACCOUNT> --partition=cpu_short -c 4 --mem=8G -t 00:25:00 --job-name=cmc-setup bash -c "set -e; export HOME=\$PWD/.home PIP_CACHE_DIR=\$PWD/.pip-cache; /usr/bin/python3.12 -m venv .venv; .venv/bin/python -m pip install -q --upgrade pip; .venv/bin/python -m pip install -q numpy==1.26.4 scipy==1.17.1 pandas==2.2.3 scikit-learn==1.6.1 gymnasium==0.29.1"'
```

Upload code from a committed tree, and record which commit is on the cluster:

```bash
git archive --format=tar HEAD | ssh <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && tar xf - && echo <commit> > SOURCE_COMMIT'
```

Every sweep shares one deadline, so no job runs past the allocation window:

```bash
ssh <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && date -d "+47 hours" "+%Y-%m-%dT%H:%M:%S" > SWEEP_DEADLINE'
```

Reducers must request a `--time` that ends before `SWEEP_DEADLINE`. Otherwise Slurm cancels them at submission with state `DEADLINE`.

## 2. Native run (no shuffles)

```bash
ssh <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && sbatch --parsable --account=<ACCOUNT> --cpus-per-task=6 --mem=32G --time=00:30:00 --deadline="$(cat SWEEP_DEADLINE)" --job-name=cmc-native --output=logs/native-%j.log --wrap="OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/run_pipeline.py --data-dir input --native-only --drive-calibration config/malecns_drive_calibration.json --n-seeds 2 --n-jobs 6 --out-dir outputs/handoff-native"'
```

## 3. Full designs with `submit_sweep.sh`

`submit_sweep.sh ACCOUNT STAGE SHARDS [run arguments]` submits an array of `SHARDS` tasks running `torch_sweep.sbatch`, plus a reducer that waits for the array (`afterok`). Environment variables set the resources:

| Variable | Meaning |
|---|---|
| `SWEEP_OUTPUT` | Output folder |
| `SWEEP_DEADLINE` | Shared deadline |
| `MEM`, `TIME` | Per array task |
| `MAX_CONCURRENT` | Array throttle (`%N`) |
| `SUMMARY_CPUS`, `SUMMARY_MEM`, `SUMMARY_TIME` | Reducer resources |

Rehearsal, then the first full design (100 draws per rung):

```bash
ssh <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && export SWEEP_DEADLINE=$(cat SWEEP_DEADLINE) && bash scripts/submit_sweep.sh <ACCOUNT> rehearse --radius 20000'
ssh <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && export SWEEP_DEADLINE=$(cat SWEEP_DEADLINE) MAX_CONCURRENT=48 && bash scripts/submit_sweep.sh <ACCOUNT> full 48 --radius 20000'
```

1,000 draws per rung with the pre-registered guard and two-task H1:

```bash
ssh <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && export SWEEP_OUTPUT=outputs/torch-1000 SWEEP_DEADLINE=$(cat SWEEP_DEADLINE) MEM=64G TIME=02:00:00 MAX_CONCURRENT=93 SUMMARY_CPUS=16 SUMMARY_MEM=256G SUMMARY_TIME=24:00:00 && bash scripts/submit_sweep.sh <ACCOUNT> full 120 --radius 20000 --n-draws 1000 --guard-min-region-cells 200 --h1-tasks looming_threat vinegar < /dev/null'
```

Pre-registered confirmatory rerun (seed 20261213). The smoke test comes first, then runs A, B and C:

```bash
ssh <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && export SWEEP_OUTPUT=outputs/confirm-smoke SWEEP_DEADLINE=$(cat SWEEP_DEADLINE) MEM=64G TIME=01:00:00 MAX_CONCURRENT=1 SUMMARY_CPUS=16 SUMMARY_MEM=128G SUMMARY_TIME=01:30:00 && bash scripts/submit_sweep.sh <ACCOUNT> wiring 1 --radius 20000 --n-draws 4 --n-seeds 2 --experiments looming_threat vinegar female_fly --h1-tasks looming_threat vinegar --guard-min-region-cells 200 --seed 20261213 --calibration-seed 0 < /dev/null'
```

```bash
ssh <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && D=$(cat SWEEP_DEADLINE); COMMON="--radius 20000 --guard-min-region-cells 200 --seed 20261213 --calibration-seed 0"
SWEEP_OUTPUT=outputs/confirm-h1 SWEEP_DEADLINE=$D MEM=64G TIME=02:00:00 MAX_CONCURRENT=15 SUMMARY_CPUS=16 SUMMARY_MEM=256G SUMMARY_TIME=12:00:00 bash scripts/submit_sweep.sh <ACCOUNT> wiring 120 $COMMON --n-draws 5000 --n-seeds 2 --experiments looming_threat vinegar female_fly --h1-tasks looming_threat vinegar < /dev/null
SWEEP_OUTPUT=outputs/confirm-lesion SWEEP_DEADLINE=$D MEM=64G TIME=02:00:00 MAX_CONCURRENT=16 SUMMARY_CPUS=16 SUMMARY_MEM=384G SUMMARY_TIME=12:00:00 bash scripts/submit_sweep.sh <ACCOUNT> dissociation 160 $COMMON --n-draws 1000 --n-seeds 4 < /dev/null
SWEEP_OUTPUT=outputs/confirm-native32 SWEEP_DEADLINE=$D MEM=64G TIME=02:00:00 MAX_CONCURRENT=1 SUMMARY_CPUS=16 SUMMARY_MEM=64G SUMMARY_TIME=04:00:00 bash scripts/submit_sweep.sh <ACCOUNT> dissociation 1 --rungs --n-seeds 32 --extra-tasks female_fly --guard-min-region-cells 200 --seed 20261213 --calibration-seed 0 < /dev/null'
```

The original confirmatory submission asked for `SUMMARY_TIME=24:00:00`. That ran past the deadline, so Slurm cancelled both reducers. They were resubmitted with 12 h, as in section 4. The template above already uses 12 h.

## 4. Resubmitting a reducer

```bash
ssh <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && D=$(cat SWEEP_DEADLINE) && COMMON="--radius 20000 --guard-min-region-cells 200 --seed 20261213 --calibration-seed 0" && SWEEP_OUTPUT=outputs/confirm-h1 sbatch --parsable --account=<ACCOUNT> --deadline=$D --cpus-per-task=16 --mem=256G --time=12:00:00 --dependency=afterok:<ARRAY_JOBID> --kill-on-invalid-dep=yes --job-name=connectome-wiring-summary scripts/torch_sweep.sbatch wiring summarize $COMMON --n-draws 5000 --n-seeds 2 --experiments looming_threat vinegar female_fly --h1-tasks looming_threat vinegar'
```

## 5. Controlling running jobs

```bash
ssh <CLUSTER_SSH_HOST> 'scontrol update JobId=<ARRAY_JOBID> ArrayTaskThrottle=25'
```

```bash
ssh <CLUSTER_SSH_HOST> 'scontrol update JobId=<JOBID> Partition=cs,all'
```

```bash
ssh <CLUSTER_SSH_HOST> 'scancel <JOBID>'
```

## 6. Monitoring

```bash
ssh <CLUSTER_SSH_HOST> 'squeue -u $USER -h -r -o "%j %t %C" | grep connectome | sort | uniq -c'
```

```bash
ssh <CLUSTER_SSH_HOST> 'sacct -j <ARRAY_JOBID> -X -n -o State | sort | uniq -c'
```

```bash
ssh <CLUSTER_SSH_HOST> 'sacct -j <JOBID> -X -n -o JobID,State,Elapsed,MaxRSS'
```

## 7. Retrieving results

Copy only the result tables, streamed as a tar archive:

```bash
ssh <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns/outputs/confirm-h1/wiring && tar cf - report.json scores.csv latent_separability.csv' | tar xf - -C outputs/power-study/data/confirm-h1
```

## 8. RL jobs

All RL jobs run from `/scratch/$USER/connectome-rl` and reuse the main project's environment and input data:

```bash
ACC=<ACCOUNT>; PY=/scratch/$USER/connectome-male-cns/.venv/bin/python; DATA=/scratch/$USER/connectome-male-cns/input
ENV="export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1;"
COMMON="--data-dir $DATA --drive-calibration config/malecns_drive_calibration.json"
sub() { sbatch --parsable --account=$ACC --gres=none "$@"; }
```

Version 1, the generalist, then a test that waits for the generalist and the three specialists:

```bash
g=$(sub -c 32 --mem=96G -t 03:00:00 -J rl-generalist -o logs/%x-%j.log --wrap="$ENV $PY -u scripts/rl_base_weights.py train $COMMON --name generalist --n-jobs 32 --out-dir outputs/generalist")
t=$(sub -c 32 --mem=96G -t 02:00:00 -J rl-test -o logs/%x-%j.log --dependency=afterok:$g:<SPECIALIST_JOBIDS> --kill-on-invalid-dep=yes --wrap="$ENV $PY -u scripts/rl_base_weights.py test $COMMON --models <model files> --n-jobs 32 --out-dir outputs/test")
```

Version 2 pilot and its test:

```bash
p=$(sub -c 32 --mem=96G -t 04:00:00 -J rl-pilot-v2 -o logs/%x-%j.log --wrap="$ENV $PY -u scripts/rl_base_weights.py train $COMMON --name pilot --iterations 15 --val-every 3 --n-jobs 32 --out-dir outputs/pilot_v2")
t=$(sub -c 32 --mem=96G -t 01:30:00 -J rl-pilot-v2-test -o logs/%x-%j.log --dependency=afterok:$p --kill-on-invalid-dep=yes --wrap="$ENV $PY -u scripts/rl_base_weights.py test $COMMON --models <model files> --n-jobs 32 --out-dir outputs/pilot_v2_test")
```

Random vs native vs RL. Evaluation and the three rung shuffle jobs run in parallel; the comparison waits for all of them:

```bash
MAIN=/scratch/$USER/connectome-male-cns/outputs/confirm-h1/wiring; OUT=outputs/rl_vs_shuffle
C2="--main-run $MAIN --data-dir $DATA --drive-calibration config/malecns_drive_calibration.json --out-dir $OUT"
e=$(sub -c 32 --mem=96G -t 01:00:00 -J rl-vs-shuffle-eval -o logs/%x-%j.log --wrap="$ENV $PY -u scripts/rl_vs_shuffle.py evaluate $C2 --models <model files> --n-seeds 32 --n-jobs 32")
ids=$e
for r in rung3_degree_strength_swap rung4_region_swap rung5_spatial_swap; do
  s=$(sub -c 24 --mem=128G -t 01:30:00 -J rl-vs-shuffle-${r%%_*} -o logs/%x-%j.log --wrap="$ENV $PY -u scripts/rl_vs_shuffle.py shuffles $C2 --rung $r --draws 0 100 --n-jobs 24"); ids="$ids:$s"
done
c=$(sub -c 4 --mem=32G -t 00:40:00 -J rl-vs-shuffle-compare -o logs/%x-%j.log --dependency=afterok:$ids --kill-on-invalid-dep=yes --wrap="$ENV $PY -u scripts/rl_vs_shuffle.py compare --main-run $MAIN --out-dir $OUT --primary pilot_top1")
```

The full set, including the specialists, the ablation job, the preflight and the random-weight control, is in `command-log.md`.

## Rules used throughout

- Run computation only through `sbatch` or `srun`, never on the login node.
- Give every array task its own CPUs and set `OPENBLAS_NUM_THREADS=1` and its siblings, so that NumPy does not oversubscribe the cores.
- Use one shared `SWEEP_DEADLINE`, and check that `--time` for reducers ends before it.
- Make dependent jobs wait with `afterok` and `--kill-on-invalid-dep=yes`.
- Upload code from a commit and record it, so each result can be traced to a source tree.
