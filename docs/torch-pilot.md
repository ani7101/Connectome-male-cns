# NYU Torch CPU pilot

## Purpose and limits

Use your existing active NYU project allocation. On Torch, run `my_slurm_accounts` and copy the **Account** entry corresponding to your project. The same string appears as `slurm_account_name` in the project portal. This is the value for `--account`. Torch selects a partition automatically. [NYU allocations](https://services.rt.nyu.edu/docs/hpc/getting_started/Slurm_Accounts/requesting_an_allocation/) · [Torch submission policy](https://services.rt.nyu.edu/docs/hpc/submitting_jobs/slurm_submitting_jobs/) · [Account lookup](https://services.rt.nyu.edu/docs/hpc/tools_and_software/utils/)

The pilot checks cluster execution, correct job sharding, reproducible activity and intact responses. Six jobs cover three experiments at two seed indices. Each job compares stimulus with its same-seed blank. This gives 12 simulated conditions. All use the unmodified MaleCNS graph, minimum five synapses, 165,122 neurons and 6,206,071 signed edges. Each uses the default 1 s simulation, 250 ms onset, 0.5 ms step and 50 ms bins. A small intact pilot cannot establish significance or a lesion effect.

| Array index | Experiment | Seed index | Readout |
|---|---|---|---|
| 0, 1 | looming_threat | 0, 1 | DN_escape or DNp01 |
| 2, 3 | vinegar | 0, 1 | γ KC and MBON |
| 4, 5 | female_fly | 0, 1 | DN_approach, DNa02 or pIP10 |

The runner derives a separate deterministic RNG seed from the base seed 0 and each job identity. Each array element requests 1 CPU, 6 GiB RAM, 30 minutes, and zero GPUs. At most two elements run concurrently. A seventh job requests the same resources for verification and reduction after all six succeed. The requested upper bound is 3.5 CPU-hours including the reducer. Queue time and observed usage will vary. [Slurm array behavior](https://slurm.schedmd.com/job_array.html)

## 1. Transfer from your computer

The supplied upload archive already contains the four binary input files, Python source, entry point, setup and submission scripts, and these instructions. To regenerate it after edits, run `python3 scripts/package_torch.py` from the repository. This reads only the required data under reference. The package excludes prior sweeps, Git history and credentials.

From the repository root on the NYU network or VPN, substitute your NetID once. Use the NYU data-transfer node for the archive and the login node for submission. [NYU data transfers](https://services.rt.nyu.edu/docs/hpc/storage/data_transfers/)

```bash
netid=YOUR_NETID
scp outputs/connectome-torch.tar.gz outputs/connectome-torch.tar.gz.sha256 "$netid@dtn.torch.hpc.nyu.edu:/scratch/$netid/"
ssh "$netid@login.torch.hpc.nyu.edu"
```

## 2. Prepare a fresh working directory on Torch

```bash
cd "/scratch/$USER"
sha256sum -c connectome-torch.tar.gz.sha256
mkdir connectome-pilot
cd connectome-pilot
tar -xzf ../connectome-torch.tar.gz
my_slurm_accounts
bash scripts/setup_torch.sh
```

Continue only after checksum verification prints OK. Use a new directory if the name already exists. Setup uses uv to provision Python 3.12 in a project-local virtual environment and installs NumPy 1.26.4, SciPy 1.17.1, and pandas 2.2.3. It uses python3 with pip to bootstrap uv locally if needed. Setup requires package download access. For an existing Python 3.12 installation, an alternative is `python3.12 -m venv .venv` followed by `.venv/bin/python -m pip install numpy==1.26.4 scipy==1.17.1 pandas==2.2.3`. The compute jobs invoke that interpreter directly. [NYU virtual environments](https://services.rt.nyu.edu/docs/hpc/tools_and_software/python_packages_with_virtual_environments/)

## 3. Submit and monitor

```bash
account=REPLACE_WITH_ACCOUNT_COLUMN
bash scripts/submit_torch.sh "$account"
squeue -u "$USER"
```

The wrapper runs `sbatch --account=... --array=0-5%2`, records the array ID, and submits the reducer with `--dependency=afterok:ARRAY_ID`. It writes both IDs to `logs/jobs-ARRAY_ID.txt`. Replace the values below with those printed. The array writes one log per task. The reducer log ends in 4294967294 because it runs outside the array.

```bash
array_id=REPLACE_ARRAY_ID
summary_id=REPLACE_SUMMARY_ID
sacct -j "$array_id,$summary_id" --format=JobID,State,ExitCode,Elapsed,AllocCPUS,MaxRSS
cat logs/connectome-summary-*.log
cat outputs/torch-native/report.json
```

Save the accounting output with the results. Use `squeue -j "$array_id" -o "%.20i %.10T %R"` for pending reasons. An invalid account usually means the active allocation and account string need checking. For TIMEOUT or OUT_OF_MEMORY inspect the failed index's log and accounting before changing the resource request. A failed array cancels its dependent reducer. After all workers stop, rerun the submission command from the same directory to reuse fingerprint-verified successes. For a changed design or corrupted archives use a fresh directory. If only reduction failed, use `sbatch --account="$account" scripts/torch_pilot.sbatch summarize` after verifying all six jobs completed.

## 4. Judge the result before increasing the run count

1. **Execution** requires six completed array tasks and a completed reducer, exit codes 0:0, six nonempty seed archives and a current report. The reducer checks that every expected archive exists before calling verified resume. The CSV files are `trials.csv` and `activations.csv` under `outputs/torch-native`.
2. **Network activity** requires `failed_jobs = 0` and `native_guards = true`. These checks cover the global and regional firing rates and fraction of active neurons.
3. **Task response** requires `response_gate = true`. Each task's mean downstream stimulus-minus-blank response must reach 1 Hz. Inspect both seeds in trials.csv by selecting rows where experiment equals roi. The γ KC-only population is reported separately. A healthy global firing rate can coexist with an unresponsive downstream circuit.
4. If the first check passes and the response gate fails, the cluster workflow worked. Revisit stimulus calibration and readout sensitivity before allocating a larger sweep. Two seeds give a feasibility check. Any later formal five-rung test needs a prespecified spatial radius, independent calibration checks and at least 99 usable draws per rung.

From your computer, preserve results and logs outside scratch. [NYU storage and transfer guidance](https://services.rt.nyu.edu/docs/hpc/storage/data_transfers/)

```bash
mkdir -p outputs/torch-return
scp -r "$netid@dtn.torch.hpc.nyu.edu:/scratch/$netid/connectome-pilot/outputs/torch-native" "$netid@dtn.torch.hpc.nyu.edu:/scratch/$netid/connectome-pilot/logs" outputs/torch-return/
```
