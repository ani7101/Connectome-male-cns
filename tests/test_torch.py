"""Exercise Slurm argument routing locally without submitting jobs."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("args,seeds,limit", [([], 100, 6), (["2"], 2, 2)])
def test_torch_submission(tmp_path, args, seeds, limit):
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts/submit_torch.sh", tmp_path / "scripts")
    (tmp_path / "input").mkdir()
    for name in ("meta.json", "neurons.bin", "ntsign.bin", "graph_w3.bin"):
        (tmp_path / "input" / name).write_bytes(b"x")
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/bash\necho "$@" >> commands\n')
    python.chmod(0o755)
    stub = tmp_path / "sbatch"
    stub.write_text('#!/bin/bash\necho "$@" >> calls\necho "123;cluster"\n')
    stub.chmod(0o755)
    count = 3 * seeds
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", SLURM_SUBMIT_DIR=str(tmp_path),
               SLURM_JOB_ID="123", SLURM_ARRAY_TASK_COUNT=str(count), SLURM_ARRAY_TASK_ID=str(count-1),
               PILOT_PYTHON=str(python), PILOT_OUTPUT="")
    subprocess.run(["bash", "scripts/submit_torch.sh", "project", *args], cwd=tmp_path, env=env, check=True)
    array, summary = (tmp_path / "calls").read_text().splitlines()
    assert f"--account=project --array=0-{count-1}%{limit}" in array and array.endswith(f"run {seeds}")
    assert "--dependency=afterok:123 " in summary and summary.endswith(f"summarize {seeds}")
    worker = ["bash", str(ROOT / "scripts/torch_pilot.sbatch")]
    subprocess.run([*worker, "run", str(seeds)], env=env, check=True)
    assert (f"--n-seeds {seeds} --out-dir outputs/torch-native-{seeds} "
            f"--shard-id {count-1} --num-shards {count}") in (tmp_path / "commands").read_text()
    missing = subprocess.run([*worker, "summarize", str(seeds)], env=env, capture_output=True)
    assert missing.returncode == 1 and b"Missing" in missing.stderr


@pytest.mark.parametrize("design", ["dissociation", "all"])
def test_multi_cpu_sweep_submission(tmp_path, design):
    (tmp_path / "scripts").mkdir()
    for name in ("submit_sweep.sh", "torch_sweep.sbatch"):
        shutil.copy(ROOT / "scripts" / name, tmp_path / "scripts")
    (tmp_path / "input").mkdir()
    for name in ("meta.json", "neurons.bin", "ntsign.bin", "graph_w3.bin"):
        (tmp_path / "input" / name).write_bytes(b"x")
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/bash\necho "$@" >> commands\n')
    python.chmod(0o755)
    stub = tmp_path / "sbatch"
    stub.write_text('#!/bin/bash\necho "$@" >> calls\necho "77;cluster"\n')
    stub.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", CPUS="8", MAX_CONCURRENT="5")
    subprocess.run(["bash", "scripts/submit_sweep.sh", "proj", design, "10", "--n-draws", "100"],
                   cwd=tmp_path, env=env, check=True)
    calls = (tmp_path / "calls").read_text().splitlines()
    arrays = [c for c in calls if "--array=0-9%5" in c]
    assert all("--account=proj --cpus-per-task=8" in c for c in calls)
    assert arrays and all(c.endswith("run --n-draws 100") for c in arrays)
    assert all("--dependency=afterok:77" in c for c in calls if "summarize" in c)
    if design == "all":
        assert len(calls) == 5 and "calibrate run" in calls[0] and "--dependency=afterok:77" in arrays[0]
    else:
        assert len(calls) == 2
    worker = ["bash", "scripts/torch_sweep.sbatch"]
    wenv = dict(env, SLURM_SUBMIT_DIR=str(tmp_path), SLURM_JOB_ID="77", SLURM_ARRAY_TASK_ID="3",
                SLURM_ARRAY_TASK_COUNT="10", SLURM_CPUS_PER_TASK="8", SWEEP_PYTHON=str(python))
    subprocess.run([*worker, "dissociation", "run", "--n-draws", "100"], cwd=tmp_path, env=wenv, check=True)
    command = (tmp_path / "commands").read_text().splitlines()[-1]
    assert command.startswith("-u scripts/run_dissociation.py --out-dir outputs/torch/dissociation")
    assert "--n-jobs 8 --shard-strategy block --shard-id 3 --num-shards 10 --n-draws 100" in command
    subprocess.run([*worker, "wiring", "summarize"], cwd=tmp_path, env=wenv, check=True)
    command = (tmp_path / "commands").read_text().splitlines()[-1]
    assert "scripts/run_pipeline.py --nmf" in command and "--shard-id" not in command


def _sweep_sandbox(tmp_path):
    (tmp_path / "scripts").mkdir()
    for name in ("submit_sweep.sh", "torch_sweep.sbatch"):
        shutil.copy(ROOT / "scripts" / name, tmp_path / "scripts")
    (tmp_path / "input").mkdir()
    for name in ("meta.json", "neurons.bin", "ntsign.bin", "graph_w3.bin"):
        (tmp_path / "input" / name).write_bytes(b"x")
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/bash\necho "$@" >> commands\n')
    python.chmod(0o755)
    stub = tmp_path / "sbatch"
    stub.write_text('#!/bin/bash\necho "SWEEP_OUTPUT=${SWEEP_OUTPUT:-} $@" >> calls\necho "77;cluster"\n')
    stub.chmod(0o755)
    env = {k: v for k, v in os.environ.items()
           if k not in ("CPUS", "MEM", "TIME", "SWEEP_OUTPUT", "MAX_CONCURRENT") and not k.startswith(("SUMMARY_", "APPENDIX_"))}
    return python, dict(env, PATH=f"{tmp_path}:{os.environ['PATH']}")


@pytest.mark.parametrize("design", ["full", "fast"])  # fast is kept as an alias of the full design
def test_full_design_profiles(tmp_path, design):
    python, env = _sweep_sandbox(tmp_path)
    submit = ["bash", "scripts/submit_sweep.sh", "proj"]
    missing = subprocess.run([*submit, design], cwd=tmp_path, env=env, capture_output=True)
    assert missing.returncode == 2 and b"--radius" in missing.stderr

    subprocess.run([*submit, design, "--radius", "5000"], cwd=tmp_path, env=env, check=True)
    calls = (tmp_path / "calls").read_text().splitlines()
    assert len(calls) == 2
    array, summary = calls
    assert "--cpus-per-task=32 --mem=112G --time=02:00:00" in array and "--array=0-11%20" in array
    full = ("--n-draws 100 --n-seeds 2 --extra-tasks female_fly --optimize "
            "--appendix-out outputs/torch/appendix/appendix.json --radius 5000")
    assert array.endswith("dissociation run " + full)
    assert "--cpus-per-task=8 --mem=64G --time=04:00:00 --dependency=afterok:77" in summary
    assert summary.endswith("dissociation summarize " + full)
    (tmp_path / "calls").unlink()
    subprocess.run([*submit, "appendix"], cwd=tmp_path, env=env, check=True)
    appendix = (tmp_path / "calls").read_text().strip()
    assert appendix.endswith("appendix run") and "--cpus-per-task=30 --mem=72G" in appendix

    (tmp_path / "calls").unlink()
    subprocess.run([*submit, "rehearse", "--radius", "5000"], cwd=tmp_path, env=env, check=True)
    calls = (tmp_path / "calls").read_text().splitlines()
    assert len(calls) == 2 and all(c.startswith("SWEEP_OUTPUT=outputs/torch-rehearsal ") for c in calls)
    assert "--array=0-1%20" in calls[0] and calls[0].endswith("--n-draws 4 --n-seeds 2 --extra-tasks female_fly --optimize --radius 5000")
    assert "--cpus-per-task=32" in calls[0]

    (tmp_path / "calls").unlink()
    subprocess.run([*submit, "dissociation"], cwd=tmp_path, env=env, check=True)
    calls = (tmp_path / "calls").read_text().splitlines()
    assert "--cpus-per-task=32 --mem=112G" in calls[0] and "--array=0-24%20" in calls[0]
    assert "--cpus-per-task=32 --mem=112G" in calls[1]  # The reducer may rewire missing draws too.

    (tmp_path / "calls").unlink()
    subprocess.run([*submit, "all"], cwd=tmp_path, env=env, check=True)
    calls = (tmp_path / "calls").read_text().splitlines()
    assert "connectome-calibrate" in calls[0] and "--mem=64G" in calls[0]  # Calibration never rewires.
    assert all("--mem=112G" in c for c in calls[1:]) and len(calls) == 5
    bad = subprocess.run([*submit, "fast", "--radius", "5000"], cwd=tmp_path, env=dict(env, CPUS="0"),
                         capture_output=True)
    assert bad.returncode == 2 and b"positive integers" in bad.stderr

    # Worker: the committed MaleCNS calibration is used when no fresh one exists.
    (tmp_path / "config").mkdir()
    (tmp_path / "config/malecns_drive_calibration.json").write_text("{}")
    wenv = dict(env, SLURM_SUBMIT_DIR=str(tmp_path), SLURM_JOB_ID="77", SLURM_CPUS_PER_TASK="20",
                SWEEP_PYTHON=str(python))
    subprocess.run(["bash", "scripts/torch_sweep.sbatch", "appendix", "run"], cwd=tmp_path, env=wenv, check=True)
    command = (tmp_path / "commands").read_text().splitlines()[-1]
    assert command == ("-u scripts/run_pipeline.py --appendix-only --data-dir input --n-jobs 20 "
                       "--out-dir outputs/torch/appendix --drive-calibration config/malecns_drive_calibration.json")
    (tmp_path / "outputs/torch").mkdir(parents=True)
    (tmp_path / "outputs/torch/drive_calibration.json").write_text("{}")
    subprocess.run(["bash", "scripts/torch_sweep.sbatch", "dissociation", "summarize"], cwd=tmp_path, env=wenv, check=True)
    command = (tmp_path / "commands").read_text().splitlines()[-1]
    assert "--drive-calibration outputs/torch/drive_calibration.json" in command


def test_single_slot_full_submits_no_overlapping_appendix(tmp_path):
    _, env = _sweep_sandbox(tmp_path)
    cmd = ["bash", "scripts/submit_sweep.sh", "proj", "full", "--radius", "5000"]
    assert subprocess.run(cmd, cwd=tmp_path, env=dict(env, MAX_CONCURRENT="0")).returncode == 2
    subprocess.run(cmd, cwd=tmp_path, env=dict(env, MAX_CONCURRENT="1", SWEEP_DEADLINE="2030-01-01T10:00:00"), check=True)
    array, summary = (tmp_path / "calls").read_text().splitlines()
    assert "--array=0-11%1" in array and "--dependency=afterok:77" in summary
    assert "--appendix-out" in summary
    assert all("--deadline=2030-01-01T10:00:00" in cmd for cmd in (array, summary))
