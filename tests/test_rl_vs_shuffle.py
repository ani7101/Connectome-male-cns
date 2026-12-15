"""Checks for scripts/rl_vs_shuffle.py: the runner's seed and draw rules, statistics, compare and the CLI."""

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rl_base_weights as rb  # noqa: E402
import rl_vs_shuffle as rvs  # noqa: E402
from connectome.data import make_synthetic_connectome  # noqa: E402
from connectome.runner import SweepConfig, iter_jobs, run_sweep  # noqa: E402
from connectome.wiring import rewire, wiring_fingerprint  # noqa: E402

RUNG3 = "rung3_degree_strength_swap"


def test_seed_rule_matches_runner_and_main_run():
    # native seeds the confirmatory main run recorded for run seed 20261213
    assert rvs.trial_seed(20261213, "standard", 0, "looming_threat", 0) == 452042524
    assert rvs.native_seeds(20261213, "female_fly", 2) == [1902413776, 1711706364]
    cfg = SweepConfig(rungs=("standard", RUNG3), n_draws=2, experiments=("looming_threat", "vinegar"), n_seeds=2,
                      base_seed=7, out_dir=Path("unused"))
    for job in iter_jobs(cfg):
        assert job.seed == rvs.trial_seed(7, job.rung, job.draw_id, job.experiment, job.seed_idx)


def test_rebuilt_draws_match_run_sweep(tmp_path):
    conn = make_synthetic_connectome(150, seed=0)
    rungs = (RUNG3, "rung5_spatial_swap")
    cfg = SweepConfig(rungs=rungs, n_draws=3, experiments=("looming_threat",), n_seeds=1, base_seed=11,
                      out_dir=tmp_path, rewire_kwargs={"radius": 80.0})
    recorded = {(r["rung"], r["draw_id"]): r["wired_fingerprint"] for r in run_sweep(conn, cfg)}
    for rung in rungs:
        hub_seed, seeds = rvs.draw_plan(11, rung, 3)
        hub = rewire(conn, rung, seed=hub_seed, radius=80.0)
        for d, s in enumerate(seeds):
            assert wiring_fingerprint(rewire(hub, rung, seed=s, radius=80.0)) == recorded[(rung, d)]


def test_statistics():
    # the main run's reported intervals: 0/5000 -> [0, 0.07%], 5/5000 -> [0.03, 0.23]%, 94/5000 -> [1.52, 2.30]%
    assert rvs.clopper_pearson(0, 5000) == (0.0, pytest.approx(0.000737, abs=1e-5))
    assert np.round(np.array(rvs.clopper_pearson(5, 5000)) * 100, 2).tolist() == [0.03, 0.23]
    assert np.round(np.array(rvs.clopper_pearson(94, 5000)) * 100, 2).tolist() == [1.52, 2.30]
    assert rvs.sign_flip(np.ones(5)) == 1 / 32
    assert rvs.sign_flip(np.ones(5), two_sided=True) == 2 / 32
    assert rvs.sign_flip(np.ones(20)) == 1 / 10_001
    assert rvs.sign_flip(np.r_[np.ones(4), -np.ones(4)]) > 0.5
    lo, hi = rvs.boot_ci(np.arange(100.0))
    assert lo < 49.5 < hi


def test_task_performance():
    rw = rb.Reward()
    anchors = {"looming_threat": 10.0, "vinegar": 2.0, "female_fly": 0.0}
    hz = pd.DataFrame({"looming_threat": [10.0, 30.0, 0.0], "vinegar": [2.0, 2.5, 0.0], "female_fly": [0.0, 5.0, 5.0]})
    out = rvs.add_metrics(hz, anchors, rw)
    female_miss = 1 - np.log2(3.5 / 0.5)  # 0 Hz against the 3-10 Hz band
    assert out.H1.tolist() == [6.0, 16.25, 0.0]
    assert out.P[0] == pytest.approx((1 + 1 + female_miss) / 3)
    assert out.credit_looming_threat[1] == pytest.approx(1 - np.log2(30.5 / 15.5))  # above 1.5x
    assert out.credit_female_fly[1] == 1.0 and out.P[2] < out.P[0] < out.P[1]
    # efficiency = share of the target reached: 0 Hz female reaches 0.5/3.5 of its 3 Hz floor
    assert out.eff_female_fly[0] == pytest.approx(0.5 / 3.5) and out.eff_vinegar[1] == 1.0
    assert out.eff_looming_threat[1] == pytest.approx(15.5 / 30.5)  # overshoot counts as a miss
    assert out.E[0] == pytest.approx((2 + 0.5 / 3.5) / 3) and out.eff_looming_threat[2] == 2.0 ** -4  # floor


def _fake_main_run(folder: Path, n_draws: int = 99, seed: int = 7) -> dict:
    """A main-run folder in the real format: native at 10/2/0 Hz, shuffles below it (vinegar at rung 3 is not)."""
    rng = np.random.default_rng(0)
    native = {"looming_threat": (10.0, 12.0), "vinegar": (2.0, 2.2), "female_fly": (0.0, 0.0)}
    rows, scores = [], []

    def add(rung, d, values, valid):
        for t, pair in values.items():
            for i, v in enumerate(pair):
                rows.append(dict(draw_id=d, experiment=t, lesion="intact", lesion_mode="outgoing", rung=rung,
                                 seed=rvs.trial_seed(seed, rung, d, t, i), seed_idx=i, roi=t, n_cells=2,
                                 wired_fingerprint="x", valid=valid, delta_rates_hz=v))
        h1 = np.mean([np.mean(values[t]) for t in rvs.H1_TASKS])
        scores.append(dict(rung=rung, draw_id=d, score=h1, valid=valid, wiring=f"{rung}-{d}"))

    add("standard", 0, native, True)
    for rung in rvs.RUNGS:
        for d in range(n_draws):
            vals = {"looming_threat": tuple(rng.uniform(0, 6, 2)), "vinegar": tuple(rng.uniform(0, 1.5, 2)),
                    "female_fly": tuple(rng.uniform(0, 0.5, 2))}
            if rung == RUNG3 and d < 40:  # these shuffles beat native on vinegar but nothing else
                vals.update(vinegar=(3.0, 3.0), looming_threat=(0.0, 0.0))
            add(rung, d, vals, rung not in ("rung1_full_shuffle", "rung2_sign_shuffle"))
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / "trials.csv", index=False)
    pd.DataFrame(scores).to_csv(folder / "scores.csv", index=False)
    (folder / "report.json").write_text(json.dumps({"seed": seed, "radius": 80.0, "n_seeds": 2,
                                                    "h1_tasks": list(rvs.H1_TASKS)}))
    return native


def test_compare_ordering(tmp_path):
    native = _fake_main_run(tmp_path / "main")
    out = tmp_path / "out"
    out.mkdir()
    rows = []
    later = {"looming_threat": 11.0, "vinegar": 2.1, "female_fly": 0.0}  # native on seeds the main run did not use
    for i in range(8):
        for t in (*rvs.TRAINED, *rvs.UNTRAINED):
            if t in rvs.UNTRAINED:
                nat, rl = 5.0, 2.5
            else:
                nat = native[t][i] if i < 2 else later[t]
                rl = {"looming_threat": nat + 3, "vinegar": nat + 0.5, "female_fly": 5.0}[t]
            for model, v in (("native", nat), ("rl", rl)):
                rows.append(dict(model=model, task=t, seed_idx=i, seed=i, delta_hz=v, n_readout=2, passed=True,
                                 reason="ok"))
    pd.DataFrame(rows).to_csv(out / "graphs.csv", index=False)
    pd.DataFrame([dict(rung=RUNG3, draw_id=d, task=t, seed_idx=i, seed=0, delta_hz=1.0 + d, n_readout=2,
                       passed=True, reason="ok", wiring="w", run_valid=True)
                  for d in range(3) for t in rvs.UNTRAINED for i in range(2)]).to_csv(out / f"shuffles_{RUNG3}.csv",
                                                                                         index=False)
    rng = np.random.default_rng(3)  # random weight changes: below RL on every task except vinegar
    pd.DataFrame([dict(draw_id=d, task=t, seed_idx=i, seed=0, n_readout=2, passed=True, reason="ok", deviation=0.1,
                       delta_hz={"looming_threat": rng.uniform(8, 12), "vinegar": rng.uniform(2.0, 3.0),
                                 "female_fly": rng.uniform(0, 1)}[t])
                  for d in range(99) for t in rvs.TRAINED for i in range(2)]).to_csv(out / "reweight_rl.csv", index=False)
    result = rvs.compare(SimpleNamespace(out_dir=out, primary="rl"), rvs.read_main_run(tmp_path / "main"))
    order = pd.read_csv(out / "ordering.csv").set_index(["metric", "rung"])
    assert max(abs(v) for v in result["native_reproduces_main_run"].values()) < 1e-12
    assert (order.loc["H1"].verdict == "random < native < RL").all()
    assert (order.loc["P"].verdict == "random < native < RL").all()
    assert order.loc[("vinegar", RUNG3), "verdict"] == "native < RL, native not above random"
    rn = pd.read_csv(out / "random_vs_native.csv").set_index(["metric", "rung"])
    assert rn.loc[("H1", "rung1_full_shuffle"), "p"] == 1.0 and rn.loc[("H1", "rung5_spatial_swap"), "p"] == 0.01
    nr = pd.read_csv(out / "native_vs_rl.csv").set_index("metric")
    assert nr.loc["E", "p_holm"] == pytest.approx(4 / 256) and np.isnan(nr.loc["H1", "p_holm"])
    w = pd.read_csv(out / "rl_vs_random_weights.csv").set_index("metric")
    assert w.loc["female_fly", "p"] == 0.01 and w.loc["female_fly", "p_holm"] <= 0.05
    assert w.loc["vinegar", "exceedances"] > 0 and not w.loc["vinegar", "reject"]
    sc = pd.read_csv(out / "efficiency_scale.csv").set_index(["condition", "task"])
    assert sc.loc[("rung1_full_shuffle", "overall"), "center"] == 0.0
    assert sc.loc[("rung1_full_shuffle", "overall"), "interval"] == "every draw fails the activity check"
    assert sc.loc[("rl", "overall"), "center"] > sc.loc[("native", "overall"), "center"] \
        > sc.loc[("rung5_spatial_swap", "overall"), "center"]
    assert {"random_weights", "native", "rl"} <= set(sc.index.get_level_values(0))
    un = pd.read_csv(out / "untrained.csv")
    assert set(un.condition) == {"RL", "random"}
    assert un[un.condition == "RL"].retention.round(6).eq(0.5).all() and not un[un.condition == "RL"].in_keep_band.any()
    assert un[un.condition == "RL"].log2_away.round(6).eq(1.0).all()  # half the native response = one octave away
    assert un[un.condition == "random"].share_in_keep_band.between(0, 1).all()
    # the seed check fails if a recorded seed is not the runner's
    trials = pd.read_csv(tmp_path / "main" / "trials.csv")
    trials.loc[0, "seed"] += 1
    trials.to_csv(tmp_path / "main" / "trials.csv", index=False)
    with pytest.raises(RuntimeError, match="seed rule"):
        rvs.compare(SimpleNamespace(out_dir=out, primary="rl"), rvs.read_main_run(tmp_path / "main"))


def test_evaluate_and_shuffles_cli(tmp_path):
    conn = make_synthetic_connectome(150, seed=0)
    main = tmp_path / "main"
    cfg = SweepConfig(rungs=(RUNG3,), n_draws=2, experiments=("looming_threat",), n_seeds=1, base_seed=5,
                      out_dir=tmp_path / "sweep", rewire_kwargs={"radius": 80.0})
    fps = {r["draw_id"]: r["wired_fingerprint"] for r in run_sweep(conn, cfg)}
    main.mkdir()
    pd.DataFrame([dict(rung=RUNG3, draw_id=d, score=0.0, valid=True, wiring=fp) for d, fp in fps.items()]
                 ).to_csv(main / "scores.csv", index=False)
    pd.DataFrame(columns=["draw_id", "experiment", "lesion", "rung", "seed", "seed_idx", "roi", "delta_rates_hz"]
                 ).to_csv(main / "trials.csv", index=False)
    (main / "report.json").write_text(json.dumps({"seed": 5, "radius": 80.0, "n_seeds": 2}))
    blocks = rb.build_blocks(conn, 5)
    gains = np.random.default_rng(1).uniform(-0.3, 0.3, blocks.n)
    model = tmp_path / "toy.json"
    model.write_text(json.dumps({
        "format": "rl_base_weight_gains", "format_version": 2, "name": "toy", "min_block_edges": 5,
        "max_log2_gain": 1.0, "groups": [list(g) for g in rb.GROUPS],
        "graph": {"wiring_fingerprint": wiring_fingerprint(conn)},
        "blocks": [{"pre": a, "post": b, "log2_gain": float(g)} for (a, b), g in zip(blocks.labels, gains)]}))
    script = [sys.executable, str(ROOT / "scripts" / "rl_vs_shuffle.py")]
    common = ["--main-run", str(main), "--synthetic", "--duration-ms", "150", "--out-dir", str(tmp_path / "out")]
    subprocess.run([*script, "evaluate", *common, "--models", str(model), "--n-seeds", "2"], check=True)
    graphs = pd.read_csv(tmp_path / "out" / "graphs.csv")
    assert len(graphs) == 2 * 2 * 7 and set(graphs.model) == {"native", "toy"}
    assert graphs[graphs.model == "native"].passed.all()
    subprocess.run([*script, "reweight", *common, "--models", str(model), "--n-draws", "2"], check=True)
    rw = pd.read_csv(tmp_path / "out" / "reweight_toy.csv")
    assert len(rw) == 2 * 3 * 2 and rw.deviation.round(6).nunique() == 1
    subprocess.run([*script, "shuffles", *common, "--rung", RUNG3, "--draws", "0", "2"], check=True)
    sh = pd.read_csv(tmp_path / "out" / f"shuffles_{RUNG3}.csv")
    assert len(sh) == 2 * 4 * 2 and set(sh.wiring) == set(fps.values())
    # a draw whose fingerprint differs from the main run's stops the run
    pd.DataFrame([dict(rung=RUNG3, draw_id=d, score=0.0, valid=True, wiring="0" * 64) for d in fps]
                 ).to_csv(main / "scores.csv", index=False)
    bad = subprocess.run([*script, "shuffles", *common, "--rung", RUNG3, "--draws", "0", "1"], capture_output=True,
                         text=True)
    assert bad.returncode != 0 and "differs from the main run" in bad.stderr
