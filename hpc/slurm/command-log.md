# Slurm command log

Every cluster command that submitted, controlled or inspected Slurm jobs in this project, in chronological order, as run from a laptop over SSH.
Personal details are replaced by placeholders (see `README.md`). Job IDs are replaced by `<JOBID>`. Commands are otherwise verbatim, including CPU, memory and time requests.

### 2026-12-10 — Batch submission

```bash
rsync -a --delete --exclude '.venv' --exclude '__pycache__' --exclude '*.egg-info' --exclude '.pytest_cache' src scripts hpc tests pyproject.toml PLAN.md <CLUSTER_SSH_HOST>:/scratch/<NETID>/connectome-shuffling/ && ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/<NETID>/connectome-shuffling && mkdir -p logs && sbatch hpc/run_all_kinds.sbatch && ls'
```

### 2026-12-10 — Interactive checks (srun)

```bash
ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'srun --jobid <JOBID> --overlap ps -u <NETID> -o pid,etime,time,rss,pcpu,cmd 2>&1 | head; srun --jobid <JOBID> --overlap bash -c "pip_spy=\$(command -v py-spy); echo pyspy=\$pip_spy" 2>&1 | tail -1'
```

### 2026-12-10 — Job control

```bash
ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'scancel <JOBID>; rm -rf /scratch/<NETID>/connectome-shuffling/cache/hubs' && rsync -a --delete --exclude '.venv' --exclude '__pycache__' --exclude '*.egg-info' --exclude '.pytest_cache' src scripts hpc tests pyproject.toml PLAN.md README.md <CLUSTER_SSH_HOST>:/scratch/<NETID>/connectome-shuffling/ && ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/<NETID>/connectome-shuffling && sbatch hpc/run_all_kinds.sbatch'
```

### 2026-12-11 — Batch submission

```bash
.venv/bin/python - <<'EOF'
# quick local check of inputs_of on the toy graph
import sys; sys.path.insert(0, "scripts")
from tests.conftest import make_toy
from wiring import shuffle_wiring
from example_giant_fiber import inputs_of
con = make_toy()
for k in ["native", "within_neuron", "degree"]:
    w = shuffle_wiring(con, k)
    print(k, inputs_of(w, con, 5))
EOF
rsync -a --exclude '.venv' --exclude '__pycache__' --exclude '*.egg-info' --exclude '.pytest_cache' src scripts hpc <CLUSTER_SSH_HOST>:/scratch/<NETID>/connectome-shuffling/ && ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/<NETID>/connectome-shuffling && sbatch hpc/example_giant_fiber.sbatch'
```

### 2026-12-11 — Batch submission

```bash
cat <LOCAL_PROJECT>/hpc/run_all_kinds.sbatch; ssh -o ConnectTimeout=10 <CLUSTER_SSH_HOST> 'grep -l -r --include=*.sbatch --include=*.slurm --include=*.sh -e "--gres" /scratch/<NETID>/rsi /scratch/<NETID>/ppo_dev /scratch/<NETID>/envs 2>/dev/null | head -3 | while read f; do echo "== $f"; grep "#SBATCH" "$f"; done' 2>&1 | head -40
```

### 2026-12-11 — Batch submission

```bash
for m in export cpu gpu; do
case $m in
 export) PART="cpu_short"; RES="#SBATCH --cpus-per-task=1
#SBATCH --mem=32G"; T=00:30:00; PY=/scratch/<NETID>/connectome/env/bin/python; ARGS="export";;
 cpu) PART="cpu_short"; RES="#SBATCH --cpus-per-task=32
#SBATCH --mem=64G"; T=01:00:00; PY=/scratch/<NETID>/connectome/env/bin/python; ARGS='cpu --procs 32 --json results/bench_cpu_${SLURM_JOB_ID}.json';;
 gpu) PART="l40s_public"; RES="#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G"; T=00:30:00; PY=/scratch/<NETID>/envs/exp01/bin/python; ARGS='gpu --json results/bench_gpu_${SLURM_JOB_ID}.json';;
esac
cat > hpc/bench_$m.sbatch <<EOF
#!/bin/bash
# LIF step benchmark ($m). See scripts/bench_sim.py. Submit from the project root on the HPC.
#SBATCH --job-name=bench-$m
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=$PART
$RES
#SBATCH --time=$T
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
ROOT=/scratch/<NETID>/connectome-shuffling
PY=$PY
export HOME=\$ROOT/home NUMBA_CACHE_DIR=\$ROOT/cache/numba PYTHONPATH=\$ROOT/src
mkdir -p "\$HOME" "\$NUMBA_CACHE_DIR" "\$ROOT/logs" "\$ROOT/results" "\$ROOT/cache/bench"
cd "\$ROOT"
SECONDS=0
"\$PY" scripts/bench_sim.py $ARGS
echo "elapsed \${SECONDS}s"
EOF
done
cat hpc/bench_gpu.sbatch; rsync -a scripts/bench_sim.py <CLUSTER_SSH_HOST>:/scratch/<NETID>/connectome-shuffling/scripts/ && rsync -a hpc/bench_*.sbatch <CLUSTER_SSH_HOST>:/scratch/<NETID>/connectome-shuffling/hpc/ && ssh <CLUSTER_SSH_HOST> 'cd /scratch/<NETID>/connectome-shuffling && E=$(sbatch --parsable hpc/bench_export.sbatch) && echo export=$E && C=$(sbatch --parsable --dependency=afterok:$E hpc/bench_cpu.sbatch) && echo cpu=$C && G=$(sbatch --parsable --dependency=afterok:$E hpc/bench_gpu.sbatch) && echo gpu=$G; squeue -u <NETID>'
```

### 2026-12-11 — Batch submission

```bash
cat > <LOCAL_TMP> <<'EOF'
import pandas as pd, re
a = pd.read_feather("/scratch/<NETID>/connectome-shuffling/data/raw/body-annotations-male-cns-v1.0-minconf-0.5.feather",
                    columns=["bodyId","type","class","superclass","status","somaSide"])
a = a[a.status.eq("Traced")]
t = a["type"].fillna("")
pats = {"looming": r"^(LPLC2|LC4)$", "giant_fiber": r"^DNp01$", "steer": r"^DNa0[12]$", "forward": r"^(oDN1|DNp09|DNg97|DNb0[56])$",
        "backward": r"^(MDN|DNp50)$", "female_visual": r"^LC10", "P1": r"^P1", "vinegar_ORN": r"(DM1|VA2|DM4|DP1m)",
        "ppk23": r"(ppk23|ppk25|M_)", }
for k, p in pats.items():
    m = a[t.str.contains(p, regex=True)]
    print(k, len(m), m.groupby(["type","somaSide"], dropna=False).size().head(12).to_dict())
print("ORN superclass sample:", a[a.superclass.fillna("").str.contains("sensory")]["class"].value_counts().head(12).to_dict())
print("ORN types sample:", sorted(t[a["class"].fillna("").str.contains("olfactory|ORN", case=False, regex=True)].unique())[:40])
print("DN count:", (a.superclass.fillna("")=="descending_neuron").sum(), a.superclass.value_counts().to_dict())
EOF
rsync -a <LOCAL_TMP> <CLUSTER_SSH_HOST>:/scratch/<NETID>/connectome-shuffling/scripts/tmp_types.py && ssh <CLUSTER_SSH_HOST> 'cd /scratch/<NETID>/connectome-shuffling && sbatch --parsable --account=<ACCOUNT> --partition=cpu_short --cpus-per-task=1 --mem=8G --time=00:10:00 --output=logs/types-%j.out --wrap "/scratch/<NETID>/connectome/env/bin/python scripts/tmp_types.py"'
```

### 2026-12-11 — Cluster probing (partitions, limits, nodes)

```bash
ssh -o ConnectTimeout=15 <CLUSTER_SSH_HOST> 'cd /scratch/<NETID>/connectome-shuffling; for p in h100 h200_public rtx6000_lzanna l40s; do echo -n "$p: "; sbatch --test-only --partition=$p hpc/bench_gpu.sbatch 2>&1 | tail -1; done'
```

### 2026-12-12 — Cluster probing (partitions, limits, nodes)

```bash
timeout 90 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'scontrol show partition -o 2>/dev/null | awk "{name=\"\";aa=\"\";da=\"\";aq=\"\";q=\"\";tot=\"\";nodes=\"\";mt=\"\";tres=\"\";pm=\"\"; for(i=1;i<=NF;i++){split(\$i,kv,\"=\"); k=kv[1]; v=substr(\$i,length(k)+2); if(k==\"PartitionName\")name=v; if(k==\"AllowAccounts\")aa=v; if(k==\"DenyAccounts\")da=v; if(k==\"AllowQos\")aq=v; if(k==\"QoS\")q=v; if(k==\"TotalCPUs\")tot=v; if(k==\"TotalNodes\")nodes=v; if(k==\"MaxTime\")mt=v; if(k==\"TRES\")tres=v; if(k==\"PreemptMode\")pm=v} print name\" | nodes=\"nodes\" cpus=\"tot\" | qos=\"q\" | allowAcc=\"aa\" | deny=\"da\" | maxT=\"mt\" | preempt=\"pm\" | \"tres}" | sed "s/billing=[^,]*,//" | cut -c1-260'
```

### 2026-12-12 — Cluster probing (partitions, limits, nodes)

```bash
timeout 240 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'for a in <PI> cds general cilvr; do for g in l40s h200 a100 h100 b200 rtx6000; do r=$(timeout 20 sbatch --test-only --account=<ACCOUNT_PREFIX>_$a --gres=gpu:1 --constraint=$g --cpus-per-task=4 --mem=16G --time=0:10:00 --wrap=hostname 2>&1 | tail -1); p=$(echo "$r" | grep -oE "partition [^ ]+" | head -1); echo "$a | $g | ${p:-$(echo $r | cut -c1-70)}"; done; done'
```

### 2026-12-12 — Cluster probing (partitions, limits, nodes)

```bash
timeout 90 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'for g in l40s b200; do echo "== <PI> $g"; timeout 20 sbatch --test-only --account=<ACCOUNT> --gres=gpu:1 --constraint=$g --cpus-per-task=4 --mem=16G --time=0:10:00 --wrap=hostname 2>&1 | grep -oE "partition [^ ]+|Preempts.*" | head -2; done; echo "== cilvr a100"; timeout 20 sbatch --test-only --account=<ACCOUNT> --gres=gpu:1 --constraint=a100 --cpus-per-task=4 --mem=16G --time=0:10:00 --wrap=hostname 2>&1 | tail -1 | cut -c1-120'
```

### 2026-12-12 — Cluster probing (partitions, limits, nodes)

```bash
timeout 90 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'date; for p in l40s_<PI> l40s_public h200_cds h200_public h200_courant a100_cds a100_cilvr b200_courant rtx6000_courant; do sinfo -N -h -p $p -O NodeList:12,Gres:30,GresUsed:40,StateLong:14 2>/dev/null | awk -v p=$p "{t=0;u=0; if(match(\$2,/gpu:[a-z0-9]*:?([0-9]+)/,a)){} n=split(\$2,g,\":\"); t=g[n]+0; sub(/\\(.*/,\"\",t); m=split(\$3,h,\":\"); split(h[m],uu,\"(\"); u=uu[1]+0; st=\$4; if(st ~ /drain|down|maint|reserved/){bad+=t} else {T+=t;U+=u}} END{printf \"%-16s total_up=%3d used=%3d free=%3d  unavailable=%d\\n\", p, T, U, T-U, bad}"; done; echo "--- pool caps in use (QOS)"; for q in l40s_<PI> l40s_public h200_cds h200_public h200_courant a100_cds a100_cilvr rtx6000_courant; do echo -n "$q: "; scontrol show assoc_mgr flags=qos qos=$q 2>/dev/null | grep -oE "GrpTRES=[^ ]*" | head -1 | grep -oE "gres/gpu=[^,]*"; done; echo "--- pending GPU jobs per partition"; squeue -h -t PD -o "%P %b" 2>/dev/null | grep -i gpu | awk "{print \$1}" | tr , "\n" | sort | uniq -c | sort -rn | head -12'
```

### 2026-12-12 — Cluster probing (partitions, limits, nodes)

```bash
timeout 150 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'date; echo "--- idle CPUs (Allocated/Idle/Other/Total)"; for p in cpu_short cs cl cpu_prem; do echo -n "$p: "; sinfo -h -p $p -O CPUsState 2>/dev/null | head -1; done; echo "--- idle whole nodes"; for p in cs cl cpu_prem; do echo -n "$p: "; sinfo -h -p $p -t idle -O Nodes 2>/dev/null | head -1; done; echo "--- my jobs"; squeue -u $USER -h -o "%i %P %T %C" | head; echo "--- test-only start estimates (<PI>)"; T(){ timeout 25 sbatch --test-only --account=<ACCOUNT> "$@" --mem-per-cpu=2G --time=2:00:00 --wrap=hostname 2>&1 | tail -1 | grep -oE "start at [^ ]+|partition [^ ]+|error.*" | tr "\n" " "; echo; }; echo -n "cpu_short 32: "; T -p cpu_short -c 32; for n in 128 256 512 1024 2048; do echo -n "cs ${n} (tasks): "; T -p cs -n $n; done; for n in 128 512 1024; do echo -n "cpu_prem ${n}: "; T -p cpu_prem --comment="preemption=yes;requeue=true" -n $n; done'
```

### 2026-12-12 — Cluster probing (partitions, limits, nodes)

```bash
timeout 200 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'T(){ timeout 45 sbatch --test-only --account=<ACCOUNT> "$@" --mem-per-cpu=2G --time=2:00:00 --wrap=hostname 2>&1 | tail -1 | cut -c1-150; }; for n in 256 512 1024; do echo -n "cpu_prem $n: "; T -p cpu_prem --comment="preemption=yes;requeue=true" -n $n; done; for n in 256 512; do echo -n "cs $n: "; T -p cs -n $n; done; echo "--- my jobs detail"; squeue -u $USER -h -o "%i %j %P %T %C %M %l" | head -10'
```

### 2026-12-12 — Environment setup

```bash
timeout 1500 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && mkdir -p logs && srun --account=<ACCOUNT> --partition=cpu_short -c 4 --mem=8G -t 00:25:00 --job-name=cmc-setup bash -c "export HOME=\$PWD/.home; mkdir -p \$HOME; hostname; bash scripts/setup_torch.sh 2>&1 | tail -15" 2>&1 | tail -25'
```

### 2026-12-12 — Environment setup

```bash
timeout 1500 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && rm -rf .venv && srun --account=<ACCOUNT> --partition=cpu_short -c 4 --mem=8G -t 00:25:00 --job-name=cmc-setup bash -c "set -e; export HOME=\$PWD/.home PIP_CACHE_DIR=\$PWD/.pip-cache; hostname; /usr/bin/python3.12 -m venv .venv; .venv/bin/python -m pip install -q --upgrade pip; .venv/bin/python -m pip install -q numpy==1.26.4 scipy==1.17.1 pandas==2.2.3 scikit-learn==1.6.1 gymnasium==0.29.1; PYTHONPATH=src .venv/bin/python -c \"import connectome.latent, connectome.rl, numpy, scipy, pandas, sklearn; print(numpy.__version__, scipy.__version__, pandas.__version__, sklearn.__version__)\"; .venv/bin/python scripts/run_pipeline.py --help | head -3" 2>&1 | tail -15'
```

### 2026-12-12 — Batch submission

```bash
timeout 120 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && mkdir -p logs && export SWEEP_DEADLINE="$(date -d "+47 hours" "+%Y-%m-%dT%H:%M:%S")" && echo "$SWEEP_DEADLINE" > SWEEP_DEADLINE && echo deadline=$SWEEP_DEADLINE && sbatch --parsable --account=<ACCOUNT> --cpus-per-task=6 --mem=32G --time=00:30:00 --deadline="$SWEEP_DEADLINE" --job-name=cmc-native --output=logs/native-%j.log --wrap="OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/run_pipeline.py --data-dir input --native-only --drive-calibration config/malecns_drive_calibration.json --n-seeds 2 --n-jobs 6 --out-dir outputs/handoff-native"; sleep 5; squeue -u $USER -h -o "%.10i %.12j %.8T %.10M %.12P %R"'
```

### 2026-12-12 — Sweep submission

```bash
timeout 180 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && .venv/bin/python -c "import json;r=json.load(open(\"outputs/handoff-native/report.json\"));print({k:r[k] for k in r if k in (\"n_neurons\",\"n_edges\",\"graph\",\"response_gate\")})" 2>&1 | head -5; export SWEEP_DEADLINE=$(cat SWEEP_DEADLINE); echo "radius=20000" > RADIUS; bash scripts/submit_sweep.sh <ACCOUNT> rehearse --radius 20000; sleep 8; squeue -u $USER -h -o "%.14i %.32j %.8T %.10M %.10P %.5C %.6m %R"'
```

### 2026-12-12 — Monitoring

```bash
timeout 120 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'squeue -u $USER -h -o "%.14i %.8T %.40P %R"; squeue -u $USER --start -h -o "%.14i %.20S %R" | head; scontrol show job 26420796_1 | grep -oE "(Partition|QOS|Reason)=[^ ]*"'
```

### 2026-12-12 — Cluster probing (partitions, limits, nodes)

```bash
timeout 120 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'for n in <NODE> <NODE>; do echo "== $n"; scontrol show node $n | grep -oE "(CPUTot|RealMemory|AvailableFeatures|ActiveFeatures|Sockets|CoresPerSocket|ThreadsPerCore)=[^ ]*" | tr "\n" " "; echo; done; srun --account=<ACCOUNT> --jobid=<JOBID> --overlap -n1 bash -c "lscpu | grep -E \"Model name|Socket|Core|Thread|MHz|L3\"" 2>&1 | head -12'
```

### 2026-12-12 — Interactive checks (srun)

```bash
timeout 120 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'srun --account=<ACCOUNT> --jobid=<JOBID> --overlap -n1 bash -c "hostname; lscpu | grep \"Model name\"" 2>&1 | head -3'
```

### 2026-12-12 — Environment setup

```bash
timeout 600 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && srun --account=<ACCOUNT> --partition=cpu_short -c 2 --mem=8G -t 00:10:00 --job-name=cmc-inspect .venv/bin/python - <<EOF
import pandas as pd, numpy as np, glob, collections, re
t = pd.read_csv("outputs/torch-rehearsal/dissociation/trials.csv")
print(t.columns.tolist())
cols=[c for c in t.columns if "guard" in c or "rush" in c or "reason" in c or c=="valid"]
print(cols)
sub = t[t.roi==t.experiment] if "roi" in t else t
print(sub.groupby("rung").valid.mean())
rc=[c for c in t.columns if "reason" in c]
if rc:
    reasons=collections.Counter()
    for rung,g in sub.groupby("rung"):
        cnt=collections.Counter()
        for s in g[rc[0]].dropna().astype(str):
            for part in s.split(";"):
                cnt[re.sub(r"\(.*","",part.strip())]+=1
        print(rung, cnt.most_common(8))
f=sorted(glob.glob("outputs/torch-rehearsal/dissociation/rung3_degree_strength_swap/**/*.npz", recursive=True))[0]
z=np.load(f, allow_pickle=False); print(f); print({k:z[k].shape for k in z.files})
EOF' 2>&1 | grep -v "^srun:" | cut -c1-600
```

### 2026-12-12 — Environment setup

```bash
timeout 600 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && srun --account=<ACCOUNT> --partition=cpu_short -c 2 --mem=8G -t 00:10:00 --job-name=cmc-inspect .venv/bin/python - <<EOF
import numpy as np, glob, json, re, collections
root="outputs/torch-rehearsal/dissociation"
for rung in ["standard","rung1_full_shuffle","rung2_sign_shuffle","rung3_degree_strength_swap","rung4_region_swap","rung5_spatial_swap"]:
    cnt=collections.Counter(); n=0; ratios=[]
    for f in glob.glob(f"{root}/{rung}/**/*.npz", recursive=True):
        z=np.load(f, allow_pickle=False)
        if bool(z["rush_hour_passed"]): continue
        n+=1
        m=json.loads(str(z["meta_json"]))
        s=json.dumps(m)
        for r in re.findall(r"(region_blowup|region_collapse|seizure_mean_rate|seizure_rate_ratio|silent_rate_ratio|silent_active_frac)[:]?([A-Za-z_0-9]*)", s):
            cnt[":".join(x for x in r if x)]+=1
        for k in ("rate_ratio",):
            mm=re.findall(r"\"rate_ratio\": ([0-9.eE+-]+)", s); ratios+= [float(x) for x in mm[:1]]
    print(rung, "failed", n, "global_ratio_median", (np.median(ratios) if ratios else None), cnt.most_common(6))
EOF' 2>&1 | grep -v "^srun:" | cut -c1-700
```

### 2026-12-12 — Environment setup

```bash
cat > <LOCAL_TMP> <<'EOF'
import sys, glob, collections, numpy as np
sys.path.insert(0, "src")
from connectome.data import load_binary_connectome
conn = load_binary_connectome("input")
regions = conn.regions
uniq, inv = np.unique(regions, return_inverse=True)
sizes = np.bincount(inv)
root = "outputs/torch-rehearsal/dissociation"
def load(f):
    z = np.load(f, allow_pickle=False); return z["stim_rates_hz"].astype(float), z["blank_rates_hz"].astype(float), bool(z["rush_hour_passed"])
base = {}
for f in glob.glob(f"{root}/standard/draw_0000/*/intact/seed_*.npz"):
    exp, seed = f.split("/")[-3], f.split("/")[-1]
    base[(exp, seed)] = load(f)[:2]
def reasons(r, b):
    out = []
    m, bm = r.mean(), b.mean(); ratio = m / bm if bm > 0 else np.inf
    if m > 200: out.append("seizure_mean")
    if (r > 0).mean() < 0.01: out.append("silent_frac")
    if ratio < 0.25: out.append("silent_ratio")
    elif ratio > 2.5: out.append("seizure_ratio")
    rm = np.bincount(inv, r) / sizes; rb = np.bincount(inv, b) / sizes
    for i in range(len(uniq)):
        if rm[i] > 200 or (rb[i] > 0 and rm[i] / rb[i] > 2.5): out.append(f"blowup:{uniq[i]}({sizes[i]})")
        elif rb[i] > 0 and rm[i] / rb[i] < 0.25: out.append(f"collapse:{uniq[i]}({sizes[i]})")
    return out, ratio
for rung in ["standard", "rung1_full_shuffle", "rung2_sign_shuffle", "rung3_degree_strength_swap", "rung4_region_swap", "rung5_spatial_swap"]:
    cnt = collections.Counter(); ratios = []; nfail = 0; ntot = 0; only_small = 0
    for f in glob.glob(f"{root}/{rung}/**/*.npz", recursive=True):
        exp, seed = f.split("/")[-4], f.split("/")[-1]
        s, bl, passed = load(f); ntot += 1
        bs, bb = base[(exp, seed)]
        rs, ratio = reasons(s, bs); rb_, _ = reasons(bl, bb)
        ratios.append(ratio)
        if passed: continue
        nfail += 1
        allr = set(rs) | set(rb_)
        for x in allr: cnt[x] += 1
        if allr and all(x.startswith(("blowup", "collapse")) and int(x.split("(")[1][:-1]) < 200 for x in allr): only_small += 1
    print(f"{rung}: failed {nfail}/{ntot}; global stim ratio median {np.median(ratios):.2f} [{np.min(ratios):.2f}-{np.max(ratios):.2f}]; failures only in regions <200 cells: {only_small}")
    print("   ", cnt.most_common(7))
EOF
timeout 120 scp -q <LOCAL_TMP> <CLUSTER_SSH_HOST>:/scratch/<NETID>/connectome-male-cns/guard_reasons.py && timeout 900 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && srun --account=<ACCOUNT> --partition=cpu_short -c 2 --mem=16G -t 00:15:00 --job-name=cmc-inspect .venv/bin/python guard_reasons.py 2>&1 | grep -v "^srun:\|INFO\|DEBUG" | cut -c1-600'
```

### 2026-12-12 — Environment setup

```bash
sed -i '' 's|exp, seed = f.split("/")\[-4\], f.split("/")\[-1\]|exp, seed = f.split("/")[-3], f.split("/")[-1]|' <LOCAL_TMP> && timeout 120 scp -q <LOCAL_TMP> <CLUSTER_SSH_HOST>:/scratch/<NETID>/connectome-male-cns/guard_reasons.py && timeout 900 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && srun --account=<ACCOUNT> --partition=cpu_short -c 2 --mem=16G -t 00:15:00 --job-name=cmc-inspect .venv/bin/python guard_reasons.py 2>&1 | grep -v "^srun:\|INFO\|DEBUG" | cut -c1-700'
```

### 2026-12-12 — Sweep submission

```bash
timeout 180 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && ls outputs; export SWEEP_DEADLINE=$(cat SWEEP_DEADLINE) MAX_CONCURRENT=48; echo deadline=$SWEEP_DEADLINE; bash scripts/submit_sweep.sh <ACCOUNT> full 48 --radius 20000; sleep 20; squeue -u $USER -h -o "%T %P" | sort | uniq -c; squeue -u $USER -h -t R -o "%C" | paste -sd+ | bc'
```

### 2026-12-12 — Interactive checks (srun)

```bash
timeout 300 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'date +%T; echo running=$(squeue -u $USER -h -t R | wc -l) cpus=$(squeue -u $USER -h -t R -o %C | paste -sd+ | bc) pending=$(squeue -u $USER -h -t PD -r | wc -l); echo archives=$(find /scratch/$USER/connectome-male-cns/outputs/torch/dissociation -name "*.npz" | wc -l); squeue -u $USER -h -t R -o "%i %N %P" > /tmp/cmc_nodes.txt; awk "{print \$3}" /tmp/cmc_nodes.txt | sort | uniq -c; awk "!seen[\$2]++" /tmp/cmc_nodes.txt | while read j n p; do m=$(timeout 20 srun --jobid=$j --overlap -n1 bash -c "lscpu | grep \"Model name\" | sed \"s/.*: *//\"" 2>/dev/null); echo "$n|$m"; done | sort -t"|" -k2 | awk -F"|" "{c[\$2]++; nodes[\$2]=nodes[\$2]\" \"\$1} END{for(k in c) print c[k]\" nodes: \"k\" ->\"nodes[k]}"'
```

### 2026-12-12 — Interactive checks (srun)

```bash
timeout 400 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'squeue -u $USER -h -t R -o "%i %N %P %C" > /tmp/cmc_nodes.txt; echo cpus=$(awk "{s+=\$4} END{print s}" /tmp/cmc_nodes.txt) jobs=$(wc -l < /tmp/cmc_nodes.txt); awk "!seen[\$2]++" /tmp/cmc_nodes.txt | while read j n p c; do m=$(timeout 25 srun --jobid=$j --overlap -n1 bash -c "lscpu | grep \"Model name\" | sed \"s/.*: *//\"" < /dev/null 2>/dev/null); echo "$n|$p|$m"; done > /tmp/cmc_models.txt; awk -F"|" "{print \$3}" /tmp/cmc_models.txt | sort | uniq -c; awk "{print \$2}" /tmp/cmc_nodes.txt | sort | uniq -c | sort -rn | head -40 | tr "\n" " "; echo; cat /tmp/cmc_models.txt | tr "\n" " "'
```

### 2026-12-12 — Cluster probing (partitions, limits, nodes)

```bash
timeout 300 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'scontrol show partition all 2>/dev/null | grep -oE "(PreemptMode|PriorityTier|MaxTime|QoS|Nodes)=[^ ]*" | tr "\n" " "; echo; for n in <NODE> <NODE> <NODE> <NODE>; do j=$(squeue -u $USER -h -t R -w $n -o %i | head -1); [ -z "$j" ] && continue; echo "== $n"; scontrol show node $n | grep -oE "(CPUTot|RealMemory|Sockets|CoresPerSocket|ThreadsPerCore|Gres)=[^ ]*" | tr "\n" " "; echo; timeout 25 srun --jobid=$j --overlap -n1 bash -c "lscpu | grep -E \"^(CPU max MHz|L3 cache|NUMA node\\(s\\))\"" < /dev/null 2>/dev/null; done; echo; echo running=$(squeue -u $USER -h -t R | wc -l) cpus=$(squeue -u $USER -h -t R -o %C | paste -sd+ | bc); sacct -j <JOBID> -X -o State -n | sort | uniq -c; echo archives=$(find /scratch/$USER/connectome-male-cns/outputs/torch/dissociation -name "*.npz" | wc -l); date +%T'
```

### 2026-12-12 — Environment setup

```bash
timeout 600 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && srun --account=<ACCOUNT> --partition=cpu_short -c 1 --mem=4G -t 00:05:00 --job-name=cmc-report .venv/bin/python - <<EOF
import json
r=json.load(open("outputs/torch/dissociation/report.json"))
d=lambda x,n=900: json.dumps(x, default=str)[:n]
print("guard_failures", d(r["guard_failures"]))
print("control_matching", d(r["control_matching"],400))
print("readout_cells", r["readout_cells"], "n_draws", r["n_draws"], "n_seeds", r["n_seeds"])
rd=r["readout"]
print("readout keys", list(rd))
print("native", d(rd.get("native")))
print("native_seed_test", d(rd.get("native_seed_test")))
print("readout wiring_test", d(rd.get("wiring_test"),1500))
iw=r["intact_wiring"]
print("intact keys", list(iw) if isinstance(iw,dict) else iw)
for k,v in (iw.get("tests") or {}).items(): print(" ", k, {x:v.get(x) for x in ("native","n","failed","exceedances","null_mean","percentile","p","p_holm","reject")})
print("calibration passed", {k:v.get("passed") for k,v in (iw.get("calibration") or {}).items()})
wr=r["wiring_report"]; print("wiring_report", {k:(wr[k] if k in ("response_gate","native_readouts_hz","note") else "...") for k in wr})
n=r.get("nmf",{}); print("nmf keys", list(n)); print("nmf", d({k:n[k] for k in n if k not in ("components",)},1500))
import os
p="outputs/torch/appendix/appendix.json"
if os.path.exists(p):
    a=json.load(open(p)); print("appendix", d({k:a.get(k) for k in ("permutation_p","shape_r","n_trials")}))
else:
    print("appendix files", os.listdir("outputs/torch/appendix"))
EOF' 2>&1 | grep -v "^srun:" | cut -c1-1600
```

### 2026-12-12 — Environment setup

```bash
timeout 600 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && srun --account=<ACCOUNT> --partition=cpu_short -c 1 --mem=4G -t 00:05:00 --job-name=cmc-report .venv/bin/python -c "
import json; r=json.load(open(\"outputs/torch/dissociation/report.json\")); iw=r[\"intact_wiring\"]
print(\"withheld:\", iw.get(\"withheld\"))
for k in (\"rung3_degree_strength_swap\",\"rung5_spatial_swap\",\"rung4_region_swap\"): print(k, iw[\"calibration\"][k])
a=json.load(open(\"outputs/torch/appendix/appendix.json\")); print({k:a[k] for k in a if not isinstance(a[k],(list,dict))})
"; du -sh outputs/torch' 2>&1 | grep -v "^srun:" | cut -c1-700
```

### 2026-12-12 — RL jobs

```bash
timeout 180 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'set -e; cd /scratch/$USER/connectome-rl
ACC=<ACCOUNT>; PY=/scratch/$USER/connectome-male-cns/.venv/bin/python; DATA=/scratch/$USER/connectome-male-cns/input
ENV="export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1;"
COMMON="--data-dir $DATA --drive-calibration config/malecns_drive_calibration.json"
sub() { sbatch --parsable --account=$ACC --gres=none "$@"; }
r=$(sub -c 32 --mem=96G -t 00:40:00 -J rl-readiness -o logs/%x-%j.log --wrap="$ENV $PY -u scripts/rl_base_weights.py readiness $COMMON --n-jobs 32 --out-dir outputs/readiness")
g=$(sub -c 64 --mem=160G -t 03:00:00 -J rl-generalist -o logs/%x-%j.log --wrap="$ENV $PY -u scripts/rl_base_weights.py train $COMMON --name generalist --n-jobs 64 --out-dir outputs/generalist")
deps=$g
for t in looming_threat female_fly vinegar; do
  j=$(sub -c 32 --mem=96G -t 02:00:00 -J rl-spec-$t -o logs/%x-%j.log --wrap="$ENV $PY -u scripts/rl_base_weights.py train $COMMON --tasks $t --name specialist_$t --n-jobs 32 --out-dir outputs/specialist_$t")
  deps=$deps:$j
done
MODELS="outputs/generalist/models/generalist_top1.json outputs/generalist/models/generalist_top2.json outputs/generalist/models/generalist_top3.json outputs/specialist_looming_threat/models/specialist_looming_threat_top1.json outputs/specialist_female_fly/models/specialist_female_fly_top1.json outputs/specialist_vinegar/models/specialist_vinegar_top1.json"
t=$(sub -c 64 --mem=160G -t 01:30:00 -J rl-test -o logs/%x-%j.log --dependency=afterok:$deps --kill-on-invalid-dep=yes --wrap="$ENV $PY -u scripts/rl_base_weights.py test $COMMON --models $MODELS --n-jobs 64 --out-dir outputs/test")
echo "readiness=$r generalist=$g specialists+gen=$deps test=$t" | tee logs/jobs.txt
sleep 20; squeue -u $USER -h -o "%.10i %.28j %.8T %.8M %.4C %.6m %.10P %R"'
```

### 2026-12-12 — Job control

```bash
timeout 120 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'for j in <JOBID> <JOBID> <JOBID> <JOBID> <JOBID>; do scontrol update JobId=$j Partition=cs,all 2>&1; done; sleep 30; squeue -u $USER -h -o "%.10i %.28j %.8T %.8M %.4C %.6m %.12P %.8b %R"'
```

### 2026-12-12 — Cluster probing (partitions, limits, nodes)

```bash
timeout 120 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-rl; for opt in "-p cs -c 64" "-p all -c 64" "-p cs -c 32" "-p all -c 32" "-p cpu_prem -c 64"; do echo "== $opt: $(sbatch --test-only --account=<ACCOUNT> --gres=none $opt --mem=120G -t 03:00:00 --wrap=true 2>&1 | tail -1)"; done'
```

### 2026-12-12 — RL jobs

```bash
timeout 180 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'set -e; cd /scratch/$USER/connectome-rl
scancel <JOBID> <JOBID>
ACC=<ACCOUNT>; PY=/scratch/$USER/connectome-male-cns/.venv/bin/python; DATA=/scratch/$USER/connectome-male-cns/input
ENV="export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1;"
COMMON="--data-dir $DATA --drive-calibration config/malecns_drive_calibration.json"
sub() { sbatch --parsable --account=$ACC --gres=none "$@"; }
g=$(sub -c 32 --mem=96G -t 03:00:00 -J rl-generalist -o logs/%x-%j.log --wrap="$ENV $PY -u scripts/rl_base_weights.py train $COMMON --name generalist --n-jobs 32 --out-dir outputs/generalist")
MODELS="outputs/generalist/models/generalist_top1.json outputs/generalist/models/generalist_top2.json outputs/generalist/models/generalist_top3.json outputs/specialist_looming_threat/models/specialist_looming_threat_top1.json outputs/specialist_female_fly/models/specialist_female_fly_top1.json outputs/specialist_vinegar/models/specialist_vinegar_top1.json"
t=$(sub -c 32 --mem=96G -t 02:00:00 -J rl-test -o logs/%x-%j.log --dependency=afterok:$g:<JOBID>:<JOBID>:<JOBID> --kill-on-invalid-dep=yes --wrap="$ENV $PY -u scripts/rl_base_weights.py test $COMMON --models $MODELS --n-jobs 32 --out-dir outputs/test")
echo "generalist=$g test=$t (specialists <JOBID> <JOBID> <JOBID>)" | tee -a logs/jobs.txt
sleep 25; squeue -u $USER -h -o "%.10i %.24j %.8T %.8M %.4C %.8P %R"'
```

### 2026-12-13 — Environment setup

```bash
timeout 600 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && srun --account=<ACCOUNT> --partition=cpu_short -c 1 --mem=4G -t 00:05:00 --job-name=cmc-report .venv/bin/python - <<EOF
import json, pandas as pd
r=json.load(open("outputs/torch/dissociation/report.json"))
d=lambda x,n=1200: json.dumps(x, default=str)[:n]
t=pd.read_csv("outputs/torch/dissociation/trials.csv")
s=t[(t.rung=="standard")&(t.roi==t.experiment)]
print(s[["experiment","lesion","seed_idx","valid","delta_rates_hz"]].sort_values(["experiment","lesion","seed_idx"]).to_string(index=False))
wr=r["wiring_report"]
print("integration", d(wr.get("integration")))
print("native_guards", d(wr.get("native_guards")))
n=r["nmf"]; print("sep_native", d(n.get("separability_native"))); print("sep_test", d(n.get("separability_test"),600))
print("latent native", d(n["latent"]["native"]))
EOF' 2>&1 | grep -v "^srun:" | cut -c1-1300
```

### 2026-12-13 — Reducer (summary) submission

```bash
cat > <LOCAL_TMP> <<'EOF'
"""Re-evaluate the guard with no region floor and require the archived flags exactly."""
import sys, collections, logging
sys.path.insert(0, "src")
logging.disable(logging.INFO)
from connectome.data import load_binary_connectome
from connectome.results import iter_archives

root = "outputs/torch/dissociation"
conn = load_binary_connectome("input")
archived = {(j["rung"], j["draw_id"], j["experiment"], j["lesion"], j["seed_idx"]): v for j, _, v, _ in iter_archives(root, conn)}
recomputed = {(j["rung"], j["draw_id"], j["experiment"], j["lesion"], j["seed_idx"]): v for j, _, v, _ in iter_archives(root, conn, 0)}
fails = collections.Counter(k[0] for k, v in archived.items() if not v)
print("jobs", len(archived), "archived failures by rung", dict(sorted(fails.items())))
mismatch = [k for k in archived if archived[k] != recomputed[k]]
print("mismatches", len(mismatch), mismatch[:5])
expected = {"standard": 3, "rung1_full_shuffle": 3000, "rung2_sign_shuffle": 3000,
            "rung3_degree_strength_swap": 2594, "rung4_region_swap": 2562, "rung5_spatial_swap": 2225}
ok = not mismatch and dict(fails) == expected and len(archived) == 15030
print("REPRODUCTION", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
EOF
timeout 120 scp -q <LOCAL_TMP> <CLUSTER_SSH_HOST>:/scratch/<NETID>/connectome-male-cns/repro_check.py && timeout 180 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && dl=$(cat SWEEP_DEADLINE) && acct=<ACCOUNT> && \
r=$(sbatch --parsable --account=$acct --cpus-per-task=2 --mem=32G --time=00:45:00 --deadline=$dl --job-name=cmc-repro --output=logs/repro-%j.log --wrap="OPENBLAS_NUM_THREADS=1 .venv/bin/python repro_check.py") && \
n=$(sbatch --parsable --account=$acct --cpus-per-task=32 --mem=112G --time=01:00:00 --deadline=$dl --job-name=cmc-native12 --output=logs/native12-%j.log --wrap="OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u scripts/run_dissociation.py --data-dir input --rungs --n-seeds 12 --extra-tasks female_fly --drive-calibration config/malecns_drive_calibration.json --guard-min-region-cells 200 --h1-tasks looming_threat vinegar --n-jobs 32 --out-dir outputs/torch-native12") && \
s=$(sbatch --parsable --account=$acct --cpus-per-task=8 --mem=64G --time=04:00:00 --deadline=$dl --dependency=afterok:$r --kill-on-invalid-dep=yes --job-name=cmc-reanalysis scripts/torch_sweep.sbatch dissociation summarize --n-draws 100 --n-seeds 2 --extra-tasks female_fly --optimize --appendix-out outputs/torch/appendix/appendix-reanalysis.json --radius 20000 --guard-min-region-cells 200 --h1-tasks looming_threat vinegar) && \
echo "repro=$r native12=$n reanalysis=$s" | tee -a logs/jobs-reanalysis.txt; sleep 10; squeue -u $USER -h -o "%.10i %.16j %.8T %.8M %.10P %.4C %R"'
```

### 2026-12-13 — Sweep submission

```bash
ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && export SWEEP_OUTPUT=outputs/torch-1000 SWEEP_DEADLINE=$(cat SWEEP_DEADLINE) MEM=64G TIME=02:00:00 MAX_CONCURRENT=93 SUMMARY_CPUS=16 SUMMARY_MEM=256G SUMMARY_TIME=24:00:00 && bash scripts/submit_sweep.sh <ACCOUNT> full 120 --radius 20000 --n-draws 1000 --guard-min-region-cells 200 --h1-tasks looming_threat vinegar < /dev/null; sleep 30; squeue -u $USER -h -o "%.18i %.9P %.30j %.2t %.10M %R" | grep -v e6-rl2 | awk "{print \$4, \$6}" | sort | uniq -c | head'
```

### 2026-12-13 — RL jobs

```bash
cat <LOCAL_TMP> | timeout 120 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'set -e; cd /scratch/$USER/connectome-rl; mkdir -p tools logs; cat > tools/inspect_groups.py; PY=/scratch/$USER/connectome-male-cns/.venv/bin/python; DATA=/scratch/$USER/connectome-male-cns/input; j=$(sbatch --parsable --account=<ACCOUNT> --gres=none -c 2 --mem=48G -t 00:20:00 -J rl-inspect -o logs/%x-%j.log --wrap="$PY -u tools/inspect_groups.py $DATA"); echo job=$j; sleep 5; squeue -h -j $j -o "%.10i %.12j %.8T %R"'
```

### 2026-12-13 — RL jobs

```bash
shasum -a 256 scripts/rl_base_weights.py && tar czf - scripts/rl_base_weights.py | timeout 180 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'set -e; cd /scratch/$USER/connectome-rl; tar xzf -; sha256sum scripts/rl_base_weights.py; ls outputs/generalist/models/
ACC=<ACCOUNT>; PY=/scratch/$USER/connectome-male-cns/.venv/bin/python; DATA=/scratch/$USER/connectome-male-cns/input
ENV="export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1;"
COMMON="--data-dir $DATA --drive-calibration config/malecns_drive_calibration.json"
sub() { sbatch --parsable --account=$ACC --gres=none "$@"; }
p=$(sub -c 32 --mem=96G -t 04:00:00 -J rl-pilot-v2 -o logs/%x-%j.log --wrap="$ENV $PY -u scripts/rl_base_weights.py train $COMMON --name pilot --iterations 15 --val-every 3 --n-jobs 32 --out-dir outputs/pilot_v2")
M="outputs/pilot_v2/models/pilot_top1.json outputs/pilot_v2/models/pilot_top2.json outputs/pilot_v2/models/pilot_top3.json outputs/generalist/models/generalist_top1.json"
t=$(sub -c 32 --mem=96G -t 01:30:00 -J rl-pilot-v2-test -o logs/%x-%j.log --dependency=afterok:$p --kill-on-invalid-dep=yes --wrap="$ENV $PY -u scripts/rl_base_weights.py test $COMMON --models $M --n-jobs 32 --out-dir outputs/pilot_v2_test")
echo "pilot_v2 train=$p test=$t" | tee -a logs/jobs.txt
sleep 20; squeue -u $USER -h -o "%.10i %.20j %.8T %.8M %.4C %.10P %R"'
```

### 2026-12-13 — Cluster probing (partitions, limits, nodes)

```bash
ssh -o ConnectTimeout=15 <CLUSTER_SSH_HOST> 'sacctmgr -nP show assoc user=$USER format=account,partition,qos,grptres,maxtres,maxjobs,maxsubmit; echo ---; sacctmgr -nP show qos format=name,maxtrespu,maxjobspu,maxwall,grptres | head -20; echo ---; scontrol show partition cpu_short | grep -E "MaxTime|MaxCPUsPerNode|QoS|DefMemPerCPU"' 2>&1 | head -40
```

### 2026-12-13 — Sweep submission

```bash
ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && export SWEEP_OUTPUT=outputs/confirm-smoke SWEEP_DEADLINE=$(cat SWEEP_DEADLINE) MEM=64G TIME=01:00:00 MAX_CONCURRENT=1 SUMMARY_CPUS=16 SUMMARY_MEM=128G SUMMARY_TIME=01:30:00 && bash scripts/submit_sweep.sh <ACCOUNT> wiring 1 --radius 20000 --n-draws 4 --n-seeds 2 --experiments looming_threat vinegar female_fly --h1-tasks looming_threat vinegar --guard-min-region-cells 200 --seed 20261213 --calibration-seed 0 < /dev/null'
```

### 2026-12-13 — Cluster probing (partitions, limits, nodes)

```bash
ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'for n in <NODE> <NODE>; do scontrol show node $n | grep -oE "NodeName=\S+|CPUTot=\S+|Sockets=\S+|CoresPerSocket=\S+|ThreadsPerCore=\S+" | tr "\n" " "; echo; done'
```

### 2026-12-13 — Cluster probing (partitions, limits, nodes)

```bash
ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'sinfo -h -o "%P|%C|%G|%D" ; echo ---; sinfo -h -N -o "%N|%C|%G|%t" | awk -F"|" "{split(\$2,c,\"/\"); a+=c[1]; i+=c[2]; t+=c[4]} END{print \"cores alloc\",a,\"idle\",i,\"total\",t}"; echo ---; squeue -h -t PD | wc -l; squeue -h -t R | wc -l; scontrol show node | grep -oE "Gres=gpu:[^ ]+|AllocTRES=[^ ]*gres/gpu=[0-9]+" | head -0; sinfo -h -N -o "%N %G %t" | grep -i gpu | awk "{split(\$2,a,\":\"); g+=a[3]+0; n++} END{print \"gpu nodes\",n,\"gpus\",g}"; scontrol show node | grep -oE "gres/gpu=[0-9]+" | awk -F= "NR%2==0{}{s+=\$2} END{print \"gpu tres sum(cfg+alloc)\",s}"'
```

### 2026-12-13 — Sweep submission

```bash
ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && scancel <JOBID>; D=$(cat SWEEP_DEADLINE); COMMON="--radius 20000 --guard-min-region-cells 200 --seed 20261213 --calibration-seed 0"
echo "== A"; SWEEP_OUTPUT=outputs/confirm-h1 SWEEP_DEADLINE=$D MEM=64G TIME=02:00:00 MAX_CONCURRENT=15 SUMMARY_CPUS=16 SUMMARY_MEM=256G SUMMARY_TIME=24:00:00 bash scripts/submit_sweep.sh <ACCOUNT> wiring 120 $COMMON --n-draws 5000 --n-seeds 2 --experiments looming_threat vinegar female_fly --h1-tasks looming_threat vinegar < /dev/null
echo "== B"; SWEEP_OUTPUT=outputs/confirm-lesion SWEEP_DEADLINE=$D MEM=64G TIME=02:00:00 MAX_CONCURRENT=16 SUMMARY_CPUS=16 SUMMARY_MEM=384G SUMMARY_TIME=24:00:00 bash scripts/submit_sweep.sh <ACCOUNT> dissociation 160 $COMMON --n-draws 1000 --n-seeds 4 < /dev/null
echo "== C"; SWEEP_OUTPUT=outputs/confirm-native32 SWEEP_DEADLINE=$D MEM=64G TIME=02:00:00 MAX_CONCURRENT=1 SUMMARY_CPUS=16 SUMMARY_MEM=64G SUMMARY_TIME=04:00:00 bash scripts/submit_sweep.sh <ACCOUNT> dissociation 1 --rungs --n-seeds 32 --extra-tasks female_fly --guard-min-region-cells 200 --seed 20261213 --calibration-seed 0 < /dev/null
sleep 45; squeue -u $USER -h -r -o "%j %t" | grep connectome | sort | uniq -c'
```

### 2026-12-13 — Job control

```bash
ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'scontrol update JobId=<JOBID> ArrayTaskThrottle=25 && scontrol update JobId=<JOBID> ArrayTaskThrottle=25; sleep 60; scontrol show job <JOBID> | grep -o "ArrayTaskThrottle=[0-9]*" | head -1; scontrol show job <JOBID> | grep -o "ArrayTaskThrottle=[0-9]*" | head -1; squeue -u $USER -h -r -o "%j %t %C" | grep connectome | awk "{c[\$1\" \"\$2]++; if(\$2==\"R\") cpu+=\$3} END{for(k in c) print c[k], k; print \"running CPUs:\", cpu}"; for j in <JOBID> <JOBID> <JOBID>; do printf "%s done: " $j; sacct -j $j -X -n -o State | grep -c COMPLETED; done'
```

### 2026-12-13 — Job control

```bash
ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'scontrol update JobId=<JOBID> ArrayTaskThrottle=25; sleep 90; scontrol show job <JOBID> | grep -o "ArrayTaskThrottle=[0-9]*" | head -1; squeue -u $USER -h -r -o "%j %t %C" | grep connectome | awk "{c[\$1\" \"\$2]++; if(\$2==\"R\") cpu+=\$3} END{for(k in c) print c[k], k; print \"running CPUs:\", cpu}"'
```

### 2026-12-13 — Job control

```bash
ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns; date; for j in $(squeue -u $USER -h -o "%A %j" | grep -E "connectome-(wiring|dissociation)$" | awk "{print \$1}" | sort -u | head -0); do :; done; scontrol show job -d $(squeue -u $USER -h -r -o "%F %j" | grep -E "connectome-(wiring|dissociation)$" | awk "{print \$1}" | sort -u | head -1) | grep -oE "ArrayTaskThrottle=\S+|JobState=\S+" | sort | uniq -c; sacct -u $USER -S 13:50 -n -X -o JobName%30,State | sort | uniq -c; ls -t logs/connectome-*.log | head -60 | xargs grep -l -iE "Traceback|Error|Killed|oom" 2>/dev/null | head; f=$(ls -t logs/connectome-wiring-*.log | head -1); echo "== $f"; tail -3 $f'
```

### 2026-12-13 — Cluster probing (partitions, limits, nodes)

```bash
ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'scontrol show config | grep -iE "^PriorityType|^PriorityWeight|^PriorityDecayHalfLife|^PriorityMaxAge|^PriorityFavorSmall|^PriorityFlags|^SchedulerType|^SchedulerParameters|^PreemptType|^PreemptMode|^FairShare|^PriorityCalcPeriod"; sprio -u $USER -h -o "%i %Y %A %F %J %P %Q" | head -3; sshare -U -h -o Account,User,RawShares,NormShares,RawUsage,EffectvUsage,FairShare 2>/dev/null | head -3'
```

### 2026-12-13 — Monitoring

```bash
ssh -o ConnectTimeout=15 <CLUSTER_SSH_HOST> 'squeue -u $USER -o "%i %j %T %M %C"; f=$(scontrol show job <JOBID> | grep -o "StdOut=[^ ]*" | cut -d= -f2); echo $f; grep -E "iter [0-9]+/|blocks:|done in" $f | tail -8' 2>&1 | head -30
```

### 2026-12-13 — Monitoring

```bash
ssh -o ConnectTimeout=15 <CLUSTER_SSH_HOST> 'echo running=$(squeue -u $USER -h -t R | wc -l) cpus=$(squeue -u $USER -h -t R -o %C | paste -sd+ | bc) gpus=$(squeue -u $USER -h -t R -o %b | grep -c gpu); f=$(scontrol show job <JOBID> | grep -o "StdOut=[^ ]*" | cut -d= -f2); echo $f; grep -E "iter [0-9]+/|done in" $f | tail -6' 2>&1
```

### 2026-12-13 — Reducer (summary) submission

```bash
ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-male-cns && D=$(cat SWEEP_DEADLINE) && COMMON="--radius 20000 --guard-min-region-cells 200 --seed 20261213 --calibration-seed 0" && A=$(SWEEP_OUTPUT=outputs/confirm-h1 sbatch --parsable --account=<ACCOUNT> --deadline=$D --cpus-per-task=16 --mem=256G --time=12:00:00 --dependency=afterok:<JOBID> --kill-on-invalid-dep=yes --job-name=connectome-wiring-summary scripts/torch_sweep.sbatch wiring summarize $COMMON --n-draws 5000 --n-seeds 2 --experiments looming_threat vinegar female_fly --h1-tasks looming_threat vinegar) && B=$(SWEEP_OUTPUT=outputs/confirm-lesion sbatch --parsable --account=<ACCOUNT> --deadline=$D --cpus-per-task=16 --mem=384G --time=12:00:00 --dependency=afterok:<JOBID> --kill-on-invalid-dep=yes --job-name=connectome-dissociation-summary scripts/torch_sweep.sbatch dissociation summarize $COMMON --n-draws 1000 --n-seeds 4) && echo "A reducer=$A B reducer=$B" && sleep 5 && squeue -h -j ${A%%;*},${B%%;*} -o "%i %j %t %R"'
```

### 2026-12-13 — RL jobs

```bash
sed -n 106,118p scripts/rl_base_weights.py && sed -n 268,325p scripts/rl_base_weights.py && sed -n 402,425p scripts/rl_base_weights.py && sed -n '/^def main/,$p' scripts/rl_base_weights.py | grep -n "src\b\|src =\|data_dir\|calibration" | head; ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-rl && ls && cat logs/jobs.txt | tail -3 && ls slurm* jobs* 2>/dev/null; ls *.sbatch scripts/*.sbatch 2>/dev/null'
```

### 2026-12-13 — RL jobs

```bash
cat <LOCAL_TMP> | timeout 120 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'set -e; cd /scratch/$USER/connectome-rl; cat > tools/ablate_pilot.py
ACC=<ACCOUNT>; PY=/scratch/$USER/connectome-male-cns/.venv/bin/python; DATA=/scratch/$USER/connectome-male-cns/input
ENV="export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1;"
j=$(sbatch --parsable --account=$ACC --gres=none -c 24 --mem=72G -t 00:45:00 -J rl-ablate -o logs/%x-%j.log --wrap="$ENV $PY -u tools/ablate_pilot.py --data-dir $DATA --n-jobs 24")
echo "pilot_v2 ablation=$j" | tee -a logs/jobs.txt; sleep 15; squeue -u $USER -h -o "%.10i %.20j %.8T %.8M %.4C %R"'
```

### 2026-12-14 — RL jobs

```bash
shasum -a 256 scripts/rl_base_weights.py scripts/rl_vs_shuffle.py && tar czf - scripts/rl_base_weights.py scripts/rl_vs_shuffle.py | timeout 180 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'set -e; cd /scratch/$USER/connectome-rl; tar xzf -; sha256sum scripts/rl_base_weights.py scripts/rl_vs_shuffle.py
ACC=<ACCOUNT>; PY=/scratch/$USER/connectome-male-cns/.venv/bin/python; DATA=/scratch/$USER/connectome-male-cns/input
MAIN=/scratch/$USER/connectome-male-cns/outputs/confirm-h1/wiring; OUT=outputs/rl_vs_shuffle_preflight
ENV="export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1;"
COMMON="--main-run $MAIN --data-dir $DATA --drive-calibration config/malecns_drive_calibration.json"
CMD="$ENV $PY -u scripts/rl_vs_shuffle.py evaluate $COMMON --n-seeds 2 --n-jobs 14 --out-dir $OUT & "
for r in rung3_degree_strength_swap rung4_region_swap rung5_spatial_swap; do CMD+="$PY -u scripts/rl_vs_shuffle.py shuffles $COMMON --rung $r --draws 0 1 --out-dir $OUT/$r & "; done
CMD+="wait"
j=$(sbatch --parsable --account=$ACC --gres=none -c 16 --mem=64G -t 00:45:00 -J rl-vs-shuffle-preflight -o logs/%x-%j.log --wrap="$CMD")
echo "rl_vs_shuffle preflight=$j" | tee -a logs/jobs.txt; sleep 10; squeue -h -j $j -o "%i %j %T %M %C"'
```

### 2026-12-14 — RL jobs

```bash
shasum -a 256 scripts/rl_vs_shuffle.py && COPYFILE_DISABLE=1 tar czf - scripts/rl_vs_shuffle.py | timeout 180 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'set -e; cd /scratch/$USER/connectome-rl; tar xzf -; sha256sum scripts/rl_vs_shuffle.py
ACC=<ACCOUNT>; PY=/scratch/$USER/connectome-male-cns/.venv/bin/python; DATA=/scratch/$USER/connectome-male-cns/input
MAIN=/scratch/$USER/connectome-male-cns/outputs/confirm-h1/wiring; OUT=outputs/rl_vs_shuffle
ENV="export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1;"
COMMON="--main-run $MAIN --data-dir $DATA --drive-calibration config/malecns_drive_calibration.json --out-dir $OUT"
M="outputs/pilot_v2/models/pilot_top1.json outputs/pilot_v2/models/pilot_top2.json outputs/pilot_v2/models/pilot_top3.json outputs/generalist/models/generalist_top1.json"
sub() { sbatch --parsable --account=$ACC --gres=none "$@"; }
e=$(sub -c 32 --mem=96G -t 01:00:00 -J rl-vs-shuffle-eval -o logs/%x-%j.log --wrap="$ENV $PY -u scripts/rl_vs_shuffle.py evaluate $COMMON --models $M --n-seeds 32 --n-jobs 32")
ids=$e
for r in rung3_degree_strength_swap rung4_region_swap rung5_spatial_swap; do
  s=$(sub -c 24 --mem=128G -t 01:30:00 -J rl-vs-shuffle-${r%%_*} -o logs/%x-%j.log --wrap="$ENV $PY -u scripts/rl_vs_shuffle.py shuffles $COMMON --rung $r --draws 0 100 --n-jobs 24")
  ids="$ids:$s"
done
c=$(sub -c 4 --mem=32G -t 00:40:00 -J rl-vs-shuffle-compare -o logs/%x-%j.log --dependency=afterok:$ids --kill-on-invalid-dep=yes --wrap="$ENV $PY -u scripts/rl_vs_shuffle.py compare --main-run $MAIN --out-dir $OUT --primary pilot_top1")
echo "rl_vs_shuffle eval+shuffles=$ids compare=$c" | tee -a logs/jobs.txt; sleep 15; squeue -u $USER -h -o "%.10i %.24j %.8T %.6M %.4C" | grep rl-vs'
```

### 2026-12-14 — RL jobs

```bash
shasum -a 256 scripts/rl_vs_shuffle.py && COPYFILE_DISABLE=1 tar czf - scripts/rl_vs_shuffle.py | timeout 180 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'set -e; cd /scratch/$USER/connectome-rl; tar xzf -; sha256sum scripts/rl_vs_shuffle.py
ACC=<ACCOUNT>; PY=/scratch/$USER/connectome-male-cns/.venv/bin/python; DATA=/scratch/$USER/connectome-male-cns/input
MAIN=/scratch/$USER/connectome-male-cns/outputs/confirm-h1/wiring; OUT=outputs/rl_vs_shuffle
ENV="export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1;"
COMMON="--main-run $MAIN --data-dir $DATA --drive-calibration config/malecns_drive_calibration.json --out-dir $OUT"
sub() { sbatch --parsable --account=$ACC --gres=none "$@"; }
w=$(sub -c 32 --mem=96G -t 01:00:00 -J rl-random-weights -o logs/%x-%j.log --wrap="$ENV $PY -u scripts/rl_vs_shuffle.py reweight $COMMON --models outputs/pilot_v2/models/pilot_top1.json --n-draws 199 --n-jobs 32")
c=$(sub -c 4 --mem=32G -t 00:40:00 -J rl-vs-shuffle-compare -o logs/%x-%j.log --dependency=afterok:$w --kill-on-invalid-dep=yes --wrap="$ENV $PY -u scripts/rl_vs_shuffle.py compare --main-run $MAIN --out-dir $OUT --primary pilot_top1")
echo "rl_vs_shuffle random-weights=$w compare=$c" | tee -a logs/jobs.txt; sleep 15; squeue -h -j $w,$c -o "%i %j %T %M %C"'
```

### date not recorded — RL jobs

```bash
cd <LOCAL_PROJECT>/Connectome-male-cns-rl && cat <LOCAL_TMP> | timeout 120 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'set -e; cd /scratch/$USER/connectome-rl; mkdir -p tools logs; cat > tools/inspect_groups.py; PY=/scratch/$USER/connectome-male-cns/.venv/bin/python; DATA=/scratch/$USER/connectome-male-cns/input; j=$(sbatch --parsable --account=<ACCOUNT> --gres=none -c 2 --mem=48G -t 00:20:00 -J rl-inspect -o logs/%x-%j.log --wrap="$PY -u tools/inspect_groups.py $DATA"); echo job=$j; sleep 5; squeue -h -j $j -o "%.10i %.12j %.8T %R"'
```

### date not recorded — RL jobs

```bash
cd <LOCAL_PROJECT>/Connectome-male-cns-rl && shasum -a 256 scripts/rl_base_weights.py && tar czf - scripts/rl_base_weights.py | timeout 180 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'set -e; cd /scratch/$USER/connectome-rl; tar xzf -; sha256sum scripts/rl_base_weights.py; ls outputs/generalist/models/
ACC=<ACCOUNT>; PY=/scratch/$USER/connectome-male-cns/.venv/bin/python; DATA=/scratch/$USER/connectome-male-cns/input
ENV="export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1;"
COMMON="--data-dir $DATA --drive-calibration config/malecns_drive_calibration.json"
sub() { sbatch --parsable --account=$ACC --gres=none "$@"; }
p=$(sub -c 32 --mem=96G -t 04:00:00 -J rl-pilot-v2 -o logs/%x-%j.log --wrap="$ENV $PY -u scripts/rl_base_weights.py train $COMMON --name pilot --iterations 15 --val-every 3 --n-jobs 32 --out-dir outputs/pilot_v2")
M="outputs/pilot_v2/models/pilot_top1.json outputs/pilot_v2/models/pilot_top2.json outputs/pilot_v2/models/pilot_top3.json outputs/generalist/models/generalist_top1.json"
t=$(sub -c 32 --mem=96G -t 01:30:00 -J rl-pilot-v2-test -o logs/%x-%j.log --dependency=afterok:$p --kill-on-invalid-dep=yes --wrap="$ENV $PY -u scripts/rl_base_weights.py test $COMMON --models $M --n-jobs 32 --out-dir outputs/pilot_v2_test")
echo "pilot_v2 train=$p test=$t" | tee -a logs/jobs.txt
sleep 20; squeue -u $USER -h -o "%.10i %.20j %.8T %.8M %.4C %.10P %R"'
```

### date not recorded — RL jobs

```bash
cd <LOCAL_PROJECT>/Connectome-male-cns-rl && sed -n 106,118p scripts/rl_base_weights.py && sed -n 268,325p scripts/rl_base_weights.py && sed -n 402,425p scripts/rl_base_weights.py && sed -n '/^def main/,$p' scripts/rl_base_weights.py | grep -n "src\b\|src =\|data_dir\|calibration" | head; ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/$USER/connectome-rl && ls && cat logs/jobs.txt | tail -3 && ls slurm* jobs* 2>/dev/null; ls *.sbatch scripts/*.sbatch 2>/dev/null'
```

### date not recorded — RL jobs

```bash
cd <LOCAL_PROJECT>/Connectome-male-cns-rl && shasum -a 256 scripts/rl_base_weights.py scripts/rl_vs_shuffle.py && tar czf - scripts/rl_base_weights.py scripts/rl_vs_shuffle.py | timeout 180 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'set -e; cd /scratch/$USER/connectome-rl; tar xzf -; sha256sum scripts/rl_base_weights.py scripts/rl_vs_shuffle.py
ACC=<ACCOUNT>; PY=/scratch/$USER/connectome-male-cns/.venv/bin/python; DATA=/scratch/$USER/connectome-male-cns/input
MAIN=/scratch/$USER/connectome-male-cns/outputs/confirm-h1/wiring; OUT=outputs/rl_vs_shuffle_preflight
ENV="export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1;"
COMMON="--main-run $MAIN --data-dir $DATA --drive-calibration config/malecns_drive_calibration.json"
CMD="$ENV $PY -u scripts/rl_vs_shuffle.py evaluate $COMMON --n-seeds 2 --n-jobs 14 --out-dir $OUT & "
for r in rung3_degree_strength_swap rung4_region_swap rung5_spatial_swap; do CMD+="$PY -u scripts/rl_vs_shuffle.py shuffles $COMMON --rung $r --draws 0 1 --out-dir $OUT/$r & "; done
CMD+="wait"
j=$(sbatch --parsable --account=$ACC --gres=none -c 16 --mem=64G -t 00:45:00 -J rl-vs-shuffle-preflight -o logs/%x-%j.log --wrap="$CMD")
echo "rl_vs_shuffle preflight=$j" | tee -a logs/jobs.txt; sleep 10; squeue -h -j $j -o "%i %j %T %M %C"'
```

### date not recorded — RL jobs

```bash
cd <LOCAL_PROJECT>/Connectome-male-cns-rl && shasum -a 256 scripts/rl_vs_shuffle.py && COPYFILE_DISABLE=1 tar czf - scripts/rl_vs_shuffle.py | timeout 180 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'set -e; cd /scratch/$USER/connectome-rl; tar xzf -; sha256sum scripts/rl_vs_shuffle.py
ACC=<ACCOUNT>; PY=/scratch/$USER/connectome-male-cns/.venv/bin/python; DATA=/scratch/$USER/connectome-male-cns/input
MAIN=/scratch/$USER/connectome-male-cns/outputs/confirm-h1/wiring; OUT=outputs/rl_vs_shuffle
ENV="export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1;"
COMMON="--main-run $MAIN --data-dir $DATA --drive-calibration config/malecns_drive_calibration.json --out-dir $OUT"
M="outputs/pilot_v2/models/pilot_top1.json outputs/pilot_v2/models/pilot_top2.json outputs/pilot_v2/models/pilot_top3.json outputs/generalist/models/generalist_top1.json"
sub() { sbatch --parsable --account=$ACC --gres=none "$@"; }
e=$(sub -c 32 --mem=96G -t 01:00:00 -J rl-vs-shuffle-eval -o logs/%x-%j.log --wrap="$ENV $PY -u scripts/rl_vs_shuffle.py evaluate $COMMON --models $M --n-seeds 32 --n-jobs 32")
ids=$e
for r in rung3_degree_strength_swap rung4_region_swap rung5_spatial_swap; do
  s=$(sub -c 24 --mem=128G -t 01:30:00 -J rl-vs-shuffle-${r%%_*} -o logs/%x-%j.log --wrap="$ENV $PY -u scripts/rl_vs_shuffle.py shuffles $COMMON --rung $r --draws 0 100 --n-jobs 24")
  ids="$ids:$s"
done
c=$(sub -c 4 --mem=32G -t 00:40:00 -J rl-vs-shuffle-compare -o logs/%x-%j.log --dependency=afterok:$ids --kill-on-invalid-dep=yes --wrap="$ENV $PY -u scripts/rl_vs_shuffle.py compare --main-run $MAIN --out-dir $OUT --primary pilot_top1")
echo "rl_vs_shuffle eval+shuffles=$ids compare=$c" | tee -a logs/jobs.txt; sleep 15; squeue -u $USER -h -o "%.10i %.24j %.8T %.6M %.4C" | grep rl-vs'
```

### date not recorded — RL jobs

```bash
cd <LOCAL_PROJECT>/Connectome-male-cns-rl && shasum -a 256 scripts/rl_vs_shuffle.py && COPYFILE_DISABLE=1 tar czf - scripts/rl_vs_shuffle.py | timeout 180 ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'set -e; cd /scratch/$USER/connectome-rl; tar xzf -; sha256sum scripts/rl_vs_shuffle.py
ACC=<ACCOUNT>; PY=/scratch/$USER/connectome-male-cns/.venv/bin/python; DATA=/scratch/$USER/connectome-male-cns/input
MAIN=/scratch/$USER/connectome-male-cns/outputs/confirm-h1/wiring; OUT=outputs/rl_vs_shuffle
ENV="export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1;"
COMMON="--main-run $MAIN --data-dir $DATA --drive-calibration config/malecns_drive_calibration.json --out-dir $OUT"
sub() { sbatch --parsable --account=$ACC --gres=none "$@"; }
w=$(sub -c 32 --mem=96G -t 01:00:00 -J rl-random-weights -o logs/%x-%j.log --wrap="$ENV $PY -u scripts/rl_vs_shuffle.py reweight $COMMON --models outputs/pilot_v2/models/pilot_top1.json --n-draws 199 --n-jobs 32")
c=$(sub -c 4 --mem=32G -t 00:40:00 -J rl-vs-shuffle-compare -o logs/%x-%j.log --dependency=afterok:$w --kill-on-invalid-dep=yes --wrap="$ENV $PY -u scripts/rl_vs_shuffle.py compare --main-run $MAIN --out-dir $OUT --primary pilot_top1")
echo "rl_vs_shuffle random-weights=$w compare=$c" | tee -a logs/jobs.txt; sleep 15; squeue -h -j $w,$c -o "%i %j %T %M %C"'
```

### date not recorded — Batch submission

```bash
cd <LOCAL_PROJECT> && rsync -a --delete --exclude '.venv' --exclude '__pycache__' --exclude '*.egg-info' --exclude '.pytest_cache' src scripts hpc tests pyproject.toml PLAN.md <CLUSTER_SSH_HOST>:/scratch/<NETID>/connectome-shuffling/ && ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/<NETID>/connectome-shuffling && mkdir -p logs && sbatch hpc/run_all_kinds.sbatch && ls'
```

### date not recorded — Job control

```bash
cd <LOCAL_PROJECT> && ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'scancel <JOBID>; rm -rf /scratch/<NETID>/connectome-shuffling/cache/hubs' && rsync -a --delete --exclude '.venv' --exclude '__pycache__' --exclude '*.egg-info' --exclude '.pytest_cache' src scripts hpc tests pyproject.toml PLAN.md README.md <CLUSTER_SSH_HOST>:/scratch/<NETID>/connectome-shuffling/ && ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/<NETID>/connectome-shuffling && sbatch hpc/run_all_kinds.sbatch'
```

### date not recorded — Batch submission

```bash
cd <LOCAL_PROJECT> && .venv/bin/python - <<'EOF'
# quick local check of inputs_of on the toy graph
import sys; sys.path.insert(0, "scripts")
from tests.conftest import make_toy
from wiring import shuffle_wiring
from example_giant_fiber import inputs_of
con = make_toy()
for k in ["native", "within_neuron", "degree"]:
    w = shuffle_wiring(con, k)
    print(k, inputs_of(w, con, 5))
EOF
rsync -a --exclude '.venv' --exclude '__pycache__' --exclude '*.egg-info' --exclude '.pytest_cache' src scripts hpc <CLUSTER_SSH_HOST>:/scratch/<NETID>/connectome-shuffling/ && ssh -o BatchMode=yes <CLUSTER_SSH_HOST> 'cd /scratch/<NETID>/connectome-shuffling && sbatch hpc/example_giant_fiber.sbatch'
```

### date not recorded — Batch submission

```bash
cd <LOCAL_PROJECT> && for m in export cpu gpu; do
case $m in
 export) PART="cpu_short"; RES="#SBATCH --cpus-per-task=1
#SBATCH --mem=32G"; T=00:30:00; PY=/scratch/<NETID>/connectome/env/bin/python; ARGS="export";;
 cpu) PART="cpu_short"; RES="#SBATCH --cpus-per-task=32
#SBATCH --mem=64G"; T=01:00:00; PY=/scratch/<NETID>/connectome/env/bin/python; ARGS='cpu --procs 32 --json results/bench_cpu_${SLURM_JOB_ID}.json';;
 gpu) PART="l40s_public"; RES="#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G"; T=00:30:00; PY=/scratch/<NETID>/envs/exp01/bin/python; ARGS='gpu --json results/bench_gpu_${SLURM_JOB_ID}.json';;
esac
cat > hpc/bench_$m.sbatch <<EOF
#!/bin/bash
# LIF step benchmark ($m). See scripts/bench_sim.py. Submit from the project root on the HPC.
#SBATCH --job-name=bench-$m
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=$PART
$RES
#SBATCH --time=$T
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
ROOT=/scratch/<NETID>/connectome-shuffling
PY=$PY
export HOME=\$ROOT/home NUMBA_CACHE_DIR=\$ROOT/cache/numba PYTHONPATH=\$ROOT/src
mkdir -p "\$HOME" "\$NUMBA_CACHE_DIR" "\$ROOT/logs" "\$ROOT/results" "\$ROOT/cache/bench"
cd "\$ROOT"
SECONDS=0
"\$PY" scripts/bench_sim.py $ARGS
echo "elapsed \${SECONDS}s"
EOF
done
cat hpc/bench_gpu.sbatch; rsync -a scripts/bench_sim.py <CLUSTER_SSH_HOST>:/scratch/<NETID>/connectome-shuffling/scripts/ && rsync -a hpc/bench_*.sbatch <CLUSTER_SSH_HOST>:/scratch/<NETID>/connectome-shuffling/hpc/ && ssh <CLUSTER_SSH_HOST> 'cd /scratch/<NETID>/connectome-shuffling && E=$(sbatch --parsable hpc/bench_export.sbatch) && echo export=$E && C=$(sbatch --parsable --dependency=afterok:$E hpc/bench_cpu.sbatch) && echo cpu=$C && G=$(sbatch --parsable --dependency=afterok:$E hpc/bench_gpu.sbatch) && echo gpu=$G; squeue -u <NETID>'
```
