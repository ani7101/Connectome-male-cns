# NYU Torch CPU experiments, pilot and 100-run design

## Purpose and limits

Use your existing active NYU project allocation. On Torch, run `my_slurm_accounts` and copy the **Account** entry corresponding to your project. The same string appears as `slurm_account_name` in the project portal. This is the value for `--account`. Torch selects a partition automatically. [NYU allocations](https://services.rt.nyu.edu/docs/hpc/getting_started/Slurm_Accounts/requesting_an_allocation/) · [Torch submission policy](https://services.rt.nyu.edu/docs/hpc/submitting_jobs/slurm_submitting_jobs/) · [Account lookup](https://services.rt.nyu.edu/docs/hpc/tools_and_software/utils/)

The default submission runs **100 pairs per experiment**. One pair uses the same noise seed for stimulus and blank. There are 300 pairs and 600 simulated conditions. An optional two-seed pilot checks execution at lower cost. All use the unmodified MaleCNS graph, minimum five synapses, 165,122 neurons and 6,206,071 signed edges. Each uses the default 1 s simulation, 250 ms onset, 0.5 ms step and 50 ms bins. A small intact pilot cannot establish significance or a lesion effect.

| Array index | Pilot index | Experiment | Readout |
|---|---|---|---|
| 0–99 | 0–1 | looming_threat | DN_escape or DNp01 |
| 100–199 | 2–3 | vinegar | γ KC and MBON |
| 200–299 | 4–5 | female_fly | DN_approach, DNa02 or pIP10 |

Each block starts at seed index zero. The runner derives a deterministic seed from base seed 0 and job identity including the task. Matching seed indices across tasks do not share a random stream. Each array element and the dependent reducer request 1 CPU, 6 GiB RAM, 30 minutes and zero GPUs. At most six workers run concurrently (two for pilot). The requested upper bound including reduction is 150.5 CPU-hours (3.5 for pilot). Check allocation and array limits before submission. Actual use depends on node speed. [Slurm array behavior](https://slurm.schedmd.com/job_array.html)

## 1. Transfer from your computer

The supplied upload archive already contains the four binary input files, Python source, entry point, setup and submission scripts, and these instructions. To regenerate it after edits, run `python3 scripts/package_torch.py` from the repository. This reads only the required data under reference. The package excludes prior sweeps, Git history and credentials.

From the repository root on the NYU network or VPN, substitute your NetID once. Use the NYU data-transfer node for the archive and the login node for submission. [NYU data transfers](https://services.rt.nyu.edu/docs/hpc/storage/data_transfers/)

```bash
netid=YOUR_NETID
scp outputs/connectome-torch-100.tar.gz outputs/connectome-torch-100.tar.gz.sha256 "$netid@dtn.torch.hpc.nyu.edu:/scratch/$netid/"
ssh "$netid@login.torch.hpc.nyu.edu"
```

## 2. Prepare a fresh working directory on Torch

```bash
cd "/scratch/$USER"
sha256sum -c connectome-torch-100.tar.gz.sha256
mkdir connectome-100
cd connectome-100
tar -xzf ../connectome-torch-100.tar.gz
my_slurm_accounts
bash scripts/setup_torch.sh
```

Continue only after checksum verification prints OK. Use a new directory if the name already exists. Setup uses uv to provision Python 3.12 in a project-local virtual environment and installs NumPy 1.26.4, SciPy 1.17.1, and pandas 2.2.3. It uses python3 with pip to bootstrap uv locally if needed. Setup requires package download access. For an existing Python 3.12 installation, an alternative is `python3.12 -m venv .venv` followed by `.venv/bin/python -m pip install numpy==1.26.4 scipy==1.17.1 pandas==2.2.3`. The compute jobs invoke that interpreter directly. [NYU virtual environments](https://services.rt.nyu.edu/docs/hpc/tools_and_software/python_packages_with_virtual_environments/)

## 3. Submit and monitor

```bash
account=REPLACE_WITH_ACCOUNT_COLUMN
# Choose one design. Use seeds=2 for a six-pair rehearsal.
seeds=100
bash scripts/submit_torch.sh "$account" "$seeds"
squeue -u "$USER"
```

The wrapper runs `sbatch --account=... --array=0-299%6` by default or `--array=0-5%2` for the pilot, records the array ID, and submits the reducer with `--dependency=afterok:ARRAY_ID`. It writes both IDs to `logs/jobs-ARRAY_ID.txt`. Replace the values below with those printed. The array writes one log per task. The reducer log ends in 4294967294 because it runs outside the array.

```bash
array_id=REPLACE_ARRAY_ID
summary_id=REPLACE_SUMMARY_ID
sacct -j "$array_id,$summary_id" --format=JobID,State,ExitCode,Elapsed,AllocCPUS,MaxRSS
cat logs/connectome-summary-*.log
cat outputs/torch-native-$seeds/report.json
```

Save the accounting output with the results. Use `squeue -j "$array_id" -o "%.20i %.10T %R"` for pending reasons. An invalid account usually means the active allocation and account string need checking. For TIMEOUT or OUT_OF_MEMORY inspect the failed index's log and accounting before changing the resource request. A failed array cancels its dependent reducer. After all workers stop, rerun the submission command from the same directory to reuse fingerprint-verified successes. For a changed design or corrupted archives use a fresh directory. If only reduction failed, use `sbatch --account="$account" scripts/torch_pilot.sbatch summarize "$seeds"` after verifying every array element completed.

## 4. Judge execution and response separately

1. **Execution** requires 300 completed array tasks (six for pilot), a completed reducer, exit codes 0:0, one nonempty seed archive per task and seed and a current report. The reducer checks that every expected archive exists before calling verified resume. The CSV files are `trials.csv` and `activations.csv` under `outputs/torch-native-$seeds`.
2. **Network activity** requires `failed_jobs = 0` and `native_guards = true`. These checks cover the global and regional firing rates and fraction of active neurons.
3. **Task response** requires `response_gate = true`. Each task's mean downstream stimulus-minus-blank response must reach 1 Hz. Inspect all seeds in trials.csv by selecting rows where experiment equals roi. The γ KC-only population is reported separately. A healthy global firing rate can coexist with an unresponsive downstream circuit.
4. If the first check passes and the response gate fails, the cluster workflow worked. Revisit stimulus calibration and readout sensitivity before allocating a larger sweep. Two seeds give a feasibility check. Any later formal five-rung test needs a prespecified spatial radius, independent calibration checks and at least 99 usable draws per rung.

From your computer, preserve results and logs outside scratch. [NYU storage and transfer guidance](https://services.rt.nyu.edu/docs/hpc/storage/data_transfers/)

```bash
seeds=100  # use 2 if retrieving the pilot
mkdir -p outputs/torch-return
scp -r "$netid@dtn.torch.hpc.nyu.edu:/scratch/$netid/connectome-100/outputs/torch-native-$seeds" "$netid@dtn.torch.hpc.nyu.edu:/scratch/$netid/connectome-100/logs" outputs/torch-return/
```

## 5. How to combine experiments

The target is the expected change in firing rate for a uniformly selected task from these three tasks on this fixed graph. Keep the three individual responses as primary diagnostics.

1. Within each pair, average the stimulus-minus-blank rate across the experiment's designated readout neurons. Use only the intact standard rows where `experiment == roi` in trials.csv. Additional ROIs are diagnostic views of the same trial.
2. Average those paired differences over the 100 seeds for each task. Repeated fly network simulations have used trial averaging, including 30 trials in [Connectomic analysis of taste circuits in Drosophila](https://www.nature.com/articles/s41598-025-89088-9). The choice of 100 here is a simulation budget. It does not follow from a power calculation.
3. Give each task mean weight 1/3. All are signed Hz. This preserves the existing balanced wiring score and prevents a large readout population from getting more votes. Precision weights would favor less noisy tasks and change the target. A large response can still dominate the magnitude, so retain the separate 1 Hz requirement for every task.
4. Following the fixed-task stratified bootstrap in [Agarwal et al. (2021)](https://arxiv.org/abs/2108.13264), independently sample 100 paired deltas with replacement within each task, recompute the three means and their average, and repeat 2,000 times. Report the 2.5th and 97.5th percentiles for each task and the combined statistic. Use the base seed and alphabetical task order for reproducibility. These are marginal intervals, conditional on this graph and simulator. A constant observed response gives a zero-width bootstrap interval even if rare responses are possible.
5. In report.json inspect `integration.tasks` for counts, failures, means and intervals, then `integration.mean_hz` and `integration.ci95_hz`. Missing or duplicate pairs stop reduction. A failed guard withholds that task mean and the composite and blocks the response gate. A low but valid response remains visible. For one seed intervals are null. Two-seed intervals are exploratory.

Neurons, time bins and repeated model runs do not provide additional independent animals. See [Saravanan et al. (2020)](https://pubmed.ncbi.nlm.nih.gov/33644783/) on dependence in neuroscience data. No resampling across flies or wirings occurs here. These 100 seeds cannot substitute for 100 independent wiring draws. The empirical calcium comparison retains its own experimental units and measurement scale. Keep both Layer 5 hypothesis tests and lesions separate from this intact diagnostic.

## 6. Local validation before submission

Reproduce the software check with `python3 scripts/run_pipeline.py --synthetic --native-only --n-seeds 100 --n-jobs 3 --out-dir outputs/torch-100-check`. Use the array for full MaleCNS to keep one pair per worker. The generic CLI retains its two-seed default for small demonstrations.

| Readout | Synthetic 100-seed mean [95% interval], Hz | Local MaleCNS two-seed mean, Hz |
|---|---:|---:|
| Looming threat | 2.818 [2.673, 2.965] | 0 |
| Vinegar | 1.893 [1.832, 1.955] | 0.077 |
| Female fly | 3.148 [3.013, 3.285] | 0 |
| Equal-task mean | 2.620 [2.553, 2.689] | 0.026 |

Both local designs passed activity guards. Only the synthetic fixture cleared the response gate. Use the larger MaleCNS run to quantify that discrepancy if desired. More seeds improve precision but cannot correct an insensitive stimulus or readout. Resolve the intact response issue before interpreting lesions. No Torch results are included here.

## Multi-CPU sweeps

The pilot above runs one single-CPU job per pair. The sweeps below use [submit_sweep.sh](../scripts/submit_sweep.sh) and [torch_sweep.sbatch](../scripts/torch_sweep.sbatch). Each array task runs one **contiguous block** of the job grid (`--shard-strategy block`) with `--n-jobs $SLURM_CPUS_PER_TASK` worker processes. Workers rewire upcoming wiring draws while earlier draws simulate, so no CPU waits on the slow rung 3–5 rewiring. A dependent reducer reruns the design without sharding, verifies every archive, fills any gap and reduces once. BLAS threads stay at one per worker.

Rerun `bash scripts/setup_torch.sh` in an existing directory to add scikit-learn 1.6.1, which the NMF step needs. Repackage with `python3 scripts/package_torch.py` to ship the new scripts, the recording excerpt, the committed drive calibration and this guide.

### Two-day plan (recommended)

This plan answers both questions with one sweep over all three tasks: about **200 CPU-hours**, down from 280–400 for the separate stages. Every job asks for at most **32 CPUs**. After the jobs start, it needs about 40 minutes of wall time when all 12 shards run at once. If 32 CPUs is your total allowance, so only one shard runs at a time, it needs about 7 hours. Either way, it finishes well inside two days with a day of queue waiting to spare.

| What changed | Why it is safe |
|---|---|
| One lesion sweep replaces the separate wiring sweep. Its intact jobs feed the original-versus-shuffled wiring test (`intact_wiring` in `report.json`). | The intact jobs are rescored on the registered readouts (vinegar: γ KC and MBON), not the lesion-free ones, so readout, statistic, calibration guard and Holm correction are the same as in `run_pipeline.py`. |
| All three tasks run. Vinegar (reward) and looming (threat) form the 2×2 lesion design; courtship (`female_fly`) runs every wiring and lesion condition as a third task. | The intact wiring test keeps the original equal-weight three-task statistic, and the NMF separability test covers all three tasks. Courtship was 0.17 Hz locally, below the 1 Hz readiness gate, so check `native` courtship in the report before interpreting it. |
| 1 seed per graph instead of 2. | The original and every shuffled graph go through the same procedure, so the rank test stays exact. Fewer seeds lowers power, not validity. The 8-seed native 2×2 already ran locally ([dissociation.md](dissociation.md)). |
| 99 draws per rung instead of 100. | 99 is the smallest count for a Holm decision across five rungs (minimum p = 1/100). |
| Calibration is reused from `config/malecns_drive_calibration.json`. | It was computed on the same four input files with the same code. |
| The γ KC appendix runs as its own 30-CPU job instead of serially inside a reducer. | Trials are independent. The parallel result is identical to the serial one. |
| Faster rung 3–5 rewiring: chunked random draws, no per-swap NumPy calls. One rewire takes 84 s (rung 3) to 160 s (rung 5) instead of about 5–8 minutes. | Same swap chain and constraints. The sampler version enters the sweep digest, so older caches are never mixed in. |

All five rungs, the matched lesion controls, NMF and the appendix are kept.

**Suggested order.** Fix the rung 5 radius from anatomy before running anything (see below). Also settle the activity guard for shuffled graphs ([open decision 6](../IMPLEMENTATION_PLAN.md)). In a local check, all four MaleCNS rung 3 draws failed it on two tiny regions. The rehearsal report shows how many draws per rung pass.

```bash
account=REPLACE_WITH_ACCOUNT_COLUMN
R=REPLACE_WITH_RADIUS            # source coordinate units, chosen before looking at results

# 0. Rehearsal: 4 draws per rung, 1 seed, 2 shards x 32 CPUs -> outputs/torch-rehearsal.
#    About 210 pairs, ~5 CPU-hours, ~15 min after start. Checks timing and memory at full scale.
bash scripts/submit_sweep.sh "$account" rehearse --radius "$R"
sacct -j ARRAY_JOB_ID --format=JobID,Elapsed,MaxRSS,State     # each shard should take < 30 min, MaxRSS < 112G

# 1. Full run: 12 shards x 32 CPUs (2 h limit each), an 8-CPU reducer, and a 30-CPU appendix job.
#    If 32 CPUs is your total allowance, add MAX_CONCURRENT=1 in front so shards run one at a time.
#    About 7,440 pairs over three tasks, ~200 CPU-hours.
bash scripts/submit_sweep.sh "$account" fast --radius "$R"

# 2. Results
#    outputs/torch/dissociation/report.json   intact_wiring (H1), readout + latent DDI rank tests, factorial table, NMF
#    outputs/torch/appendix/appendix.json     simulated vs recorded gamma KC permutation test
```

If the rehearsal shards run longer than 30 minutes, raise the limit (`TIME=04:00:00`) or use more shards (`fast 24 --radius "$R"`). If memory fails, set `MEM=160G` or lower the CPUs (`CPUS=24 MEM=96G`). With fewer CPUs per job, use more shards so each still fits the time limit. To recalibrate drive on Torch first, run `bash scripts/submit_sweep.sh "$account" calibrate`. Later stages then prefer `outputs/torch/drive_calibration.json` over the committed file.

**Sizing (measured on MaleCNS locally).**

- One paired run costs 65–110 s of CPU, depending on contention.
- One rung 3–5 rewire costs 84–160 s and peaks at 3.2 GB.
- A pickled graph is 89 MB.
- The fast grid has (1 + 5 × 99) graphs × 3 tasks × 5 lesion conditions × 1 seed = 7,440 pairs, so each of the 12 shards gets about 620 pairs, roughly 30–40 minutes on 32 CPUs. Dropping courtship (`--extra-tasks` with no value overrides it) brings this back to 4,960 pairs and about 135 CPU-hours.
- Memory per 32-CPU shard: up to 6 rewires at once (3.2 GB each) plus 32 simulating workers. 112G leaves headroom; the rehearsal's MaxRSS confirms it.
- Each shard also recomputes its intact baselines (2 pairs) and the hub of each rung it touches.

### Individual stages

The original stages remain available with 32-CPU, 112G, 25-shard defaults (calibration alone keeps 64G because it never rewires) (`CPUS`, `MEM`, `TIME` and the SHARDS argument override them):

```bash
bash scripts/submit_sweep.sh "$account" calibrate
bash scripts/submit_sweep.sh "$account" dissociation 50 --n-draws 100 --n-seeds 2 --radius R
bash scripts/submit_sweep.sh "$account" wiring 50 --n-draws 100 --n-seeds 2 --radius R --experiments looming_threat vinegar
bash scripts/submit_sweep.sh "$account" appendix
bash scripts/submit_sweep.sh "$account" all 50 --n-draws 100 --n-seeds 2 --radius R     # calibrate, then both sweeps
```

Environment overrides:
- Array tasks: `CPUS`, `MEM`, `TIME`.
- Reducer: `SUMMARY_CPUS`, `SUMMARY_MEM`, `SUMMARY_TIME`.
- Appendix: `APPENDIX_CPUS`, `APPENDIX_MEM`, `APPENDIX_TIME`.
- `MAX_CONCURRENT` (20 array tasks at once; `1` when 32 CPUs is your total allowance) and `SWEEP_OUTPUT` (`outputs/torch`).
- CPU counts must be positive integers. All defaults stay at or below 32 CPUs per job.

Job IDs are logged under `logs/`. The `wiring` stage stops at the response gate while courtship stays below 1 Hz, so pass `--experiments looming_threat vinegar` as shown.

**Choosing the radius.** Specify the rung 5 radius from anatomy before looking at edge lengths. Pass `--rungs rung1_full_shuffle rung2_sign_shuffle rung3_degree_strength_swap rung4_region_swap` to `run_dissociation.py` to omit rung 5. The five-rung rank test is then skipped, while deficits, DDIs and the factorial table are still reported. `run_pipeline.py` always requires all five rungs.
