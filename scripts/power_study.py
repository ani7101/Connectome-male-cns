"""Power, effect size and confidence intervals for every test run so far.

Reads local copies of the sweep outputs (one folder per run, as written by
scripts/run_dissociation.py) and writes tables to --out:

  mc_tests.csv      Monte Carlo rank tests (H1, lesion DDI, latent DDI, NMF separability) per run and rung:
                    exceedance probability with a Clopper-Pearson CI, standardized effect with a bootstrap CI,
                    the Holm decision and the relevance verdict (significant and upper CI of pi <= 1%).
  mc_power.csv      Power of the five-rung Holm test as a function of the draw count, from the pooled
                    exceedance estimates (point power, power at the 95% upper bound, and assurance).
  native_seeds.csv  Per-seed native lesion statistics: mean, SD, d_z, t and bootstrap CIs, sign-flip p.
  seed_power.csv    Power of the exact sign-flip test as a function of the number of native seeds.
  calibration.csv   Known-null calibration: false-positive rate CI, uniformity effect, power of the checks.
  appendix.csv      Simulated vs recorded gamma KC scores: effect sizes, CIs, power vs number of flies.

  python3 scripts/power_study.py --runs DIR [DIR ...] --native12 DIR --out outputs/power-study
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from math import comb
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from connectome.dissociation import dissociation_index, sign_flip_test  # noqa: E402
from connectome.hypothesis import RUNGS, holm_adjust, test_sim_vs_real_null  # noqa: E402
from connectome.latent import latent_deficits, task_separability  # noqa: E402

ALPHA = 0.05
RELEVANT_PI = 0.01  # Upper 95% bound of the share of shuffles matching the real brain
DRAW_GRID = (19, 100, 200, 500, 1000, 2000, 5000)
SEED_GRID = (2, 3, 4, 5, 6, 8, 10, 12, 16, 20)
FLY_GRID = (3, 4, 5, 6, 8, 10, 12)
RNG = np.random.default_rng(20261213)


def clopper_pearson(k: int, n: int, level: float = .95) -> tuple[float, float]:
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else stats.beta.ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a, k + 1, n - k)
    return float(lo), float(hi)


def load_run(folder: Path) -> dict:
    """Report plus the per-graph tables of one sweep folder (missing tables are skipped)."""
    run = {"name": folder.name, "report": json.loads((folder / "report.json").read_text())}
    for name in ("scores", "ddi_readout", "ddi_latent"):
        path = folder / f"{name}.csv"
        if path.exists():
            run[name] = pd.read_csv(path).set_index(["rung", "draw_id"])
    for name in ("deficits", "latent"):
        path = folder / f"{name}.csv"
        if path.exists():
            run[name] = pd.read_csv(path)
    sep_path = folder / "latent_separability.csv"  # written by run_pipeline.py --nmf
    if sep_path.exists():
        run["separability"] = pd.read_csv(sep_path).set_index(["rung", "draw_id"])
    if "latent" in run:
        z = run["latent"].filter(regex=r"^nmf\d+$").to_numpy()
        meta = run["latent"].drop(columns=[c for c in run["latent"] if c.startswith("nmf")])
        run["separability"] = task_separability(z, meta)
        run["latent_deficits"] = latent_deficits(z, meta)
    return run


def per_graph_tables(run: dict) -> dict[str, tuple[pd.DataFrame, str]]:
    tables = {}
    if "scores" in run:
        tables["H1 response"] = (run["scores"], "score")
    if "ddi_readout" in run:
        tables["lesion DDI"] = (run["ddi_readout"], "ddi")
    if "ddi_latent" in run:
        tables["latent DDI"] = (run["ddi_latent"], "ddi")
    if "separability" in run:
        tables["NMF separability"] = (run["separability"], "score")
    return tables


def mc_row(native: float, null: pd.DataFrame, column: str, n_boot: int = 4000) -> dict:
    """One rung: invalid draws count as exceedances, as in hypothesis.test_wiring_null."""
    valid = null.valid.astype(bool) & np.isfinite(null[column])
    x = null.loc[valid, column].to_numpy(float)
    n, failed = len(null), int((~valid).sum())
    k = int(np.count_nonzero(x >= native)) + failed
    lo, hi = clopper_pearson(k, n)
    row = {"n_draws": n, "invalid": failed, "exceed_incl_invalid": k, "pi_hat": k / n,
           "pi_ci_low": lo, "pi_ci_high": hi, "p_mc": (1 + k) / (n + 1), "native": native}
    if x.size > 2:
        boot = RNG.choice(x, size=(n_boot, x.size), replace=True)
        mean, sd = x.mean(), x.std(ddof=1)
        bm, bs = boot.mean(axis=1), boot.std(axis=1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            glass = (native - bm) / bs
            glass_lo, glass_hi = np.percentile(glass, [2.5, 97.5])
        row.update(null_mean=mean, null_sd=sd, diff=native - mean,
                   diff_ci_low=float(np.percentile(native - bm, 2.5)),
                   diff_ci_high=float(np.percentile(native - bm, 97.5)),
                   glass_delta=(native - mean) / sd if sd > 0 else np.nan,
                   glass_ci_low=float(glass_lo), glass_ci_high=float(glass_hi),
                   null_q95=float(np.percentile(x, 95)), null_q99=float(np.percentile(x, 99)))
    return row


def mc_tests(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for run in runs:
        for test, (table, column) in per_graph_tables(run).items():
            if ("standard", 0) not in table.index:
                continue
            native = table.loc[("standard", 0)]
            native_ok = bool(native.valid) and np.isfinite(native[column])
            rung_rows = {}
            for rung in RUNGS:
                if rung not in table.index.get_level_values("rung"):
                    continue
                row = mc_row(float(native[column]), table.loc[rung], column)
                rung_rows[rung] = row
            holm = holm_adjust({r: v["p_mc"] for r, v in rung_rows.items()}) if len(rung_rows) == 5 else {}
            for rung, row in rung_rows.items():
                p_holm = holm.get(rung, np.nan)
                rows.append({"run": run["name"], "test": test, "rung": rung, "native_valid": native_ok,
                             "p_holm": p_holm, "holm_reject": bool(native_ok and p_holm <= ALPHA),
                             # Pre-registered relevance: Holm-significant and beats >= 99% of shuffles.
                             "relevant": bool(native_ok and p_holm <= ALPHA and row["pi_ci_high"] <= RELEVANT_PI),
                             **row})
    return pd.DataFrame(rows)


def holm_power(pis: dict[str, float], draws: int, sims: int = 20000) -> dict[str, float]:
    """Rejection rate per rung of the five-rung Holm test when each rung's exceedance probability is pi."""
    names = list(RUNGS)
    k = np.column_stack([RNG.binomial(draws, pis[r], size=sims) for r in names])
    p = (1 + k) / (draws + 1)
    order = np.argsort(p, axis=1)
    sorted_p = np.take_along_axis(p, order, axis=1)
    m = len(names)
    adj = np.maximum.accumulate(sorted_p * (m - np.arange(m)), axis=1).clip(max=1)
    reject_sorted = adj <= ALPHA
    reject = np.zeros_like(reject_sorted)
    np.put_along_axis(reject, order, reject_sorted, axis=1)
    return {r: float(reject[:, i].mean()) for i, r in enumerate(names)}


def mc_power(tests: pd.DataFrame, pooled_runs: list[str], label: str) -> pd.DataFrame:
    """Pool independent draws across runs with the same native statistic and project power over draw counts."""
    rows = []
    sub = tests.loc[tests.run.isin(pooled_runs)]
    for test, grp in sub.groupby("test"):
        agg = grp.groupby("rung")[["exceed_incl_invalid", "n_draws"]].sum()
        if set(agg.index) != set(RUNGS):
            continue
        k, n = agg.exceed_incl_invalid, agg.n_draws
        point = (k / n).to_dict()
        upper = {r: clopper_pearson(int(k[r]), int(n[r]))[1] for r in RUNGS}
        for draws in DRAW_GRID:
            p_point, p_upper = holm_power(point, draws), holm_power(upper, draws)
            # Assurance: average power over the Jeffreys posterior of each pi.
            post = [{r: float(RNG.beta(k[r] + .5, n[r] - k[r] + .5)) for r in RUNGS} for _ in range(200)]
            p_assure = pd.DataFrame([holm_power(pi, draws, sims=500) for pi in post]).mean().to_dict()
            for r in RUNGS:
                rows.append({"pool": label, "test": test, "rung": r, "draws": draws, "pooled_k": int(k[r]), "pooled_n": int(n[r]),
                             "pi_hat": point[r], "pi_upper95": upper[r], "power_at_pi_hat": p_point[r],
                             "power_at_pi_upper": p_upper[r], "assurance": p_assure[r],
                             "min_possible_p": 1 / (draws + 1)})
    return pd.DataFrame(rows)


def native_seed_frame(run: dict, latent: bool = False) -> pd.DataFrame | None:
    source = run.get("latent_deficits" if latent else "deficits")
    if source is None:
        return None
    seeds = dissociation_index(source)["per_seed"]
    return seeds.loc[seeds.rung == "standard"].dropna(subset=["ddi"])


def summarize_seeds(values: np.ndarray) -> dict:
    x = np.asarray(values, float)
    n, mean = x.size, float(x.mean())
    out = {"n_seeds": n, "mean": mean}
    if n > 1:
        sd = float(x.std(ddof=1))
        t = stats.t.ppf(.975, n - 1) * sd / np.sqrt(n)
        boot = RNG.choice(x, size=(10000, n), replace=True).mean(axis=1)
        out.update(sd=sd, d_z=mean / sd if sd > 0 else np.nan, t_ci_low=mean - t, t_ci_high=mean + t,
                   boot_ci_low=float(np.percentile(boot, 2.5)), boot_ci_high=float(np.percentile(boot, 97.5)))
    out["sign_flip_p"] = sign_flip_test(x)["p"]
    out["min_possible_p"] = 2.0 ** -n
    return out


def native_seeds(runs: list[dict]) -> pd.DataFrame:
    rows = []
    columns = ["ddi", "a_selectivity", "b_selectivity", "A_vinegar", "A_looming_threat", "B_vinegar",
               "B_looming_threat"]
    for run in runs:
        for latent in (False, True):
            seeds = native_seed_frame(run, latent)
            if seeds is None or seeds.empty:
                continue
            for col in columns:
                rows.append({"run": run["name"], "space": "latent" if latent else "readout_hz", "statistic": col,
                             **summarize_seeds(seeds[col].to_numpy())})
    return pd.DataFrame(rows)


def sign_flip_power(values: np.ndarray, sims: int = 4000) -> list[dict]:
    """Exact sign-flip power vs seed count: bootstrap from observed seeds and a normal fit."""
    x = np.asarray(values, float)
    mean, sd = x.mean(), x.std(ddof=1)
    rows = []
    for n in SEED_GRID:
        signs = np.array(list(product((1.0, -1.0), repeat=n))) if n <= 14 else None
        res = {}
        for label, sample in (("bootstrap", lambda: RNG.choice(x, n)), ("normal", lambda: RNG.normal(mean, sd, n))):
            hits = 0
            reps = sims if n <= 12 else sims // 4
            for _ in range(reps):
                y = sample()
                if signs is not None:
                    p = np.mean((signs * y).mean(axis=1) >= y.mean() - 1e-12)
                else:
                    p = sign_flip_test(y)["p"]
                hits += p <= ALPHA
            res[label] = hits / reps
        rows.append({"n_seeds": n, "min_possible_p": 2.0 ** -n, "power_bootstrap": res["bootstrap"],
                     "power_normal": res["normal"]})
    return rows


def seed_power(native12: dict) -> pd.DataFrame:
    rows = []
    for latent in (False, True):
        seeds = native_seed_frame(native12, latent)
        if seeds is None:
            continue
        for row in sign_flip_power(seeds.ddi.to_numpy()):
            rows.append({"space": "latent" if latent else "readout_hz", "statistic": "ddi", **row})
    return pd.DataFrame(rows)


def native_shift(tests_runs: list[dict], native12: dict) -> pd.DataFrame:
    """Re-rank the 12-seed native DDI (and its CI bounds) among each run's shuffled DDIs."""
    seeds = native_seed_frame(native12)
    s = summarize_seeds(seeds.ddi.to_numpy())
    rows = []
    for run in tests_runs:
        table = run.get("ddi_readout")
        if table is None:
            continue
        for rung in RUNGS[2:]:
            null = table.loc[rung]
            for label, value in (("12-seed mean", s["mean"]), ("12-seed CI low", s["t_ci_low"]),
                                 ("12-seed CI high", s["t_ci_high"])):
                r = mc_row(value, null, "ddi", n_boot=1)
                rows.append({"run": run["name"], "rung": rung, "native_used": label, "native": value,
                             "exceed_incl_invalid": r["exceed_incl_invalid"], "n_draws": r["n_draws"],
                             "p_mc": r["p_mc"], "pi_ci_high": r["pi_ci_high"]})
    return pd.DataFrame(rows)


def calibration(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for run in runs:
        cal = (run["report"].get("intact_wiring") or {}).get("calibration") or run["report"].get("calibration")
        if not cal:
            continue
        for rung, c in cal.items():
            m, rate = c["graphs"], c["rejection_rate"]
            k = int(round(rate * m))
            lo, hi = clopper_pearson(k, m)
            counts = np.asarray(c["rank_counts"], float)
            chi2 = float(((counts - counts.sum() / counts.size) ** 2 / (counts.sum() / counts.size)).sum())
            crit = int(stats.binom.ppf(.99, m, .05)) + 1  # smallest count with excess p < .01
            power = {f"excess_power_fp{int(f * 1000)}": float(stats.binom.sf(crit - 1, m, f)) for f in (.075, .10)}
            rows.append({"run": run["name"], "rung": rung, "graphs": m, "fp_rate": rate, "fp_ci_low": lo,
                         "fp_ci_high": hi, "uniformity_p": c["uniformity_p"], "cohen_w": np.sqrt(chi2 / counts.sum()),
                         "excess_p": c["excess_p"], "passed": c["passed"], **power})
    # Chance that a correct method fails at least one of the ten checks (5 rungs x 2 tests at .01).
    rows.append({"run": "any", "rung": "family", "note": "P(>=1 of 10 checks fails | correct method)",
                 "fp_rate": 1 - .99 ** 10})
    return pd.DataFrame(rows)


def appendix(report_paths: list[Path]) -> pd.DataFrame:
    rows = []
    for path in report_paths:
        a = json.loads(path.read_text())
        if "wiring_report" in a:
            a = a["wiring_report"]["appendix"]
        sim, real = np.asarray(a["model_scores"], float), np.asarray(a["fly_scores"], float)
        n1, n2 = sim.size, real.size
        diff = sim.mean() - real.mean()
        pooled = np.sqrt(((n1 - 1) * sim.var(ddof=1) + (n2 - 1) * real.var(ddof=1)) / (n1 + n2 - 2))
        g = diff / pooled * (1 - 3 / (4 * (n1 + n2) - 9))
        se_g = np.sqrt((n1 + n2) / (n1 * n2) + g ** 2 / (2 * (n1 + n2)))
        cliff = 2 * a["u"] / (n1 * n2) - 1
        boot_cliff, boot_diff = [], []
        for _ in range(5000):
            s, r = RNG.choice(sim, n1), RNG.choice(real, n2)
            boot_cliff.append(np.mean(np.sign(s[:, None] - r[None, :])))
            boot_diff.append(s.mean() - r.mean())
        welch = stats.ttest_ind(sim, real, equal_var=False)
        r_lo, r_hi = np.tanh(np.arctanh(a["shape_r"]) + np.array([-1, 1]) * 1.96 / np.sqrt(len(a["time_s"]) - 3))
        base = {"source": path.parent.name + "/" + path.name, "n_sim": n1, "n_real": n2,
                "sim_mean": sim.mean(), "sim_sd": sim.std(ddof=1), "real_mean": real.mean(),
                "real_sd": real.std(ddof=1), "mean_diff": diff,
                "diff_boot_ci_low": np.percentile(boot_diff, 2.5), "diff_boot_ci_high": np.percentile(boot_diff, 97.5),
                "hedges_g": g, "g_ci_low": g - 1.96 * se_g, "g_ci_high": g + 1.96 * se_g,
                "cliffs_delta": cliff, "cliff_boot_ci_low": np.percentile(boot_cliff, 2.5),
                "cliff_boot_ci_high": np.percentile(boot_cliff, 97.5), "welch_p": welch.pvalue,
                "wasserstein": a["wasserstein"], "permutation_p": a["permutation_p"],
                "min_possible_perm_p": 1 / comb(n1 + n2, n2),
                "ks_p": a["ks_p"], "u_p": a["u_p"], "shape_r": a["shape_r"], "shape_r_ci_low": r_lo,
                "shape_r_ci_high": r_hi, "omit_fly_p": json.dumps(a.get("omit_fly_p", {}))}
        rows.append({"kind": "observed", **base})
        # Power vs number of recorded flies: resample flies (bootstrap) or draw from a normal fit.
        for n_real in FLY_GRID:
            hits = {"bootstrap": 0, "normal": 0}
            reps = 300
            for _ in range(reps):
                for label in hits:
                    r = (RNG.choice(real, n_real) if label == "bootstrap"
                         else RNG.normal(real.mean(), real.std(ddof=1), n_real))
                    hits[label] += test_sim_vs_real_null(sim, r, n_perm=999, seed=int(RNG.integers(2**31)))[
                        "permutation_p"] <= ALPHA
            rows.append({"kind": "power", "source": base["source"], "n_real": n_real,
                         "power_bootstrap": hits["bootstrap"] / reps, "power_normal": hits["normal"] / reps})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="Sweep folders with report.json")
    parser.add_argument("--pool", nargs="+", default=None,
                        help="Run names pooled for power (same native statistic); the last --runs folder is also used alone")
    parser.add_argument("--native12", type=Path, required=True)
    parser.add_argument("--appendix", nargs="*", type=Path, default=[])
    parser.add_argument("--out", type=Path, default=Path("outputs/power-study"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    runs = [load_run(p) for p in args.runs]
    native12 = load_run(args.native12)
    tests = mc_tests(runs)
    tests.to_csv(args.out / "mc_tests.csv", index=False)
    pools = [("pooled", args.pool or [r["name"] for r in runs]), ("last run", [runs[-1]["name"]])]
    pd.concat([mc_power(tests, names, label) for label, names in pools]).to_csv(args.out / "mc_power.csv", index=False)
    native_seeds(runs + [native12]).to_csv(args.out / "native_seeds.csv", index=False)
    seed_power(native12).to_csv(args.out / "seed_power.csv", index=False)
    native_shift(runs, native12).to_csv(args.out / "native_shift.csv", index=False)
    calibration(runs).to_csv(args.out / "calibration.csv", index=False)
    if args.appendix:
        appendix(args.appendix).to_csv(args.out / "appendix.csv", index=False)
    print("Wrote", sorted(p.name for p in args.out.glob("*.csv")))


if __name__ == "__main__":
    main()
