"""Write LaTeX tables for the report appendix directly from the result CSVs.

Run from the repository root (or the project folder):  python3 report/scripts/make_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
_REPO = (ROOT / "outputs/power-study").exists()
PS = ROOT / "outputs/power-study" if _REPO else ROOT / "Connectome-male-cns/outputs/power-study"
DATA = PS / "data"
RLD = (ROOT / "docs/rl-base/vs-shuffle") if _REPO else ROOT / "Connectome-male-cns-rl/docs/rl-base/vs-shuffle"
OUT = ROOT / "report/tables"
OUT.mkdir(parents=True, exist_ok=True)
RUNG = {"rung1_full_shuffle": "1", "rung2_sign_shuffle": "2", "rung3_degree_strength_swap": "3",
        "rung4_region_swap": "4", "rung5_spatial_swap": "5"}
RUN = {"rehearsal-4draws": "Rehearsal (4)", "full-100-original-guard": "100, orig.\\ guard",
       "full-100-reanalysis": "100, re-analysis", "full-1000": "1,000", "confirm-h1": "Conf.\\ A (5,000)",
       "confirm-lesion": "Conf.\\ B (1,000)"}


def pct(x):
    return "--" if pd.isna(x) else (f"{100*x:.2f}" if x < 0.1 else f"{100*x:.1f}")


def num(x, d=3):
    if pd.isna(x):
        return "--"
    if x != 0 and abs(x) < 10 ** (-d):
        return f"{x:.1e}"
    return f"{x:.{d}g}"


def mc_table():
    a = pd.read_csv(PS / "mc_tests.csv")
    b = pd.read_csv(PS / "confirm/mc_tests.csv")
    t = pd.concat([a, b[b.run.isin(["confirm-h1", "confirm-lesion"])]])
    t["holm_reject"] = t.native_valid.astype(str).eq("True") & (t.p_holm <= 0.05)
    t["relevant"] = t.holm_reject & (t.pi_ci_high <= 0.01)
    t = t[t.rung.isin(list(RUNG)[2:]) & t.run.isin(["full-100-reanalysis", "full-1000", "confirm-h1", "confirm-lesion"])]
    order = ["H1 response", "NMF separability", "lesion DDI", "latent DDI"]
    lines = [r"\begin{longtable}{llrrrrrrcc}",
             r"\caption{All Monte Carlo rank tests at rungs 3--5. $k$: shuffles $\ge$ native plus invalid draws; $\hat\pi$ and its Clopper--Pearson 95\% CI in percent; Glass's $\Delta$ with bootstrap 95\% CI; Holm: Holm-adjusted $p$ over the five rungs; Rej.: Holm rejection at $\alpha=0.05$; Rel.: relevant (rejection and upper CI of $\pi \le 1\%$). Rungs 1--2 have no valid draws ($p=1$) in every run.}\label{tab:mc}\\",
             r"\toprule Test & Run & Rung & $n$ & $k$ & $\hat\pi$ (\%) [95\% CI] & Native & Glass's $\Delta$ [95\% CI] & Holm & Rej./Rel.\\ \midrule\endfirsthead",
             r"\toprule Test & Run & Rung & $n$ & $k$ & $\hat\pi$ (\%) [95\% CI] & Native & Glass's $\Delta$ [95\% CI] & Holm & Rej./Rel.\\ \midrule\endhead",
             r"\bottomrule\endfoot"]
    for test in order:
        for run in ["full-100-reanalysis", "full-1000", "confirm-h1", "confirm-lesion"]:
            for rung in list(RUNG)[2:]:
                r = t[(t.test == test) & (t.run == run) & (t.rung == rung)]
                if r.empty:
                    continue
                r = r.iloc[0]
                g = "--" if pd.isna(r.get("glass_delta")) else f"{r.glass_delta:.2f} [{r.glass_ci_low:.2f}, {r.glass_ci_high:.2f}]"
                rr = ("\\checkmark" if str(r.holm_reject) == "True" else "--") + "/" + ("\\checkmark" if str(r.relevant) == "True" else "--")
                lines.append(f"{test} & {RUN[run]} & {RUNG[rung]} & {int(r.n_draws)} & {int(r.exceed_incl_invalid)} & "
                             f"{pct(r.pi_hat)} [{pct(r.pi_ci_low)}, {pct(r.pi_ci_high)}] & {r.native:.3g} & {g} & {num(r.p_holm)} & {rr}\\\\")
            lines.append(r"\addlinespace[2pt]")
    lines.append(r"\end{longtable}")
    (OUT / "mc_tests.tex").write_text("\n".join(lines))


def native_table():
    s = pd.read_csv(PS / "confirm/native_seeds.csv")
    s = s[s.run == "confirm-native32"]
    old = pd.read_csv(PS / "native_seeds.csv")
    old = old[old.run == "native-12seeds"]
    lab = {"ddi": "DDI", "a_selectivity": "A selectivity", "b_selectivity": "B selectivity", "A_vinegar": "$d'(A,\\text{vinegar})$",
           "A_looming_threat": "$d'(A,\\text{looming})$", "B_vinegar": "$d'(B,\\text{vinegar})$", "B_looming_threat": "$d'(B,\\text{looming})$"}
    lines = [r"\begin{table}[ht]\centering\small",
             r"\caption{Native lesion statistics per seed (readout space, Hz). Mean, $t$-based 95\% CI, standardized effect $d_z$ and one-sided sign-flip $p$. Confirmatory run C (32 seeds, seed 20261213) and the earlier 12-seed run (seed 0).}\label{tab:native}",
             r"\begin{tabular}{lrrrrrrrr}\toprule",
             r" & \multicolumn{4}{c}{Run C, 32 seeds} & \multicolumn{4}{c}{12 seeds}\\\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             r"Statistic & Mean & 95\% CI & $d_z$ & $p$ & Mean & 95\% CI & $d_z$ & $p$\\\midrule"]
    for k, v in lab.items():
        a = s[(s.space == "readout_hz") & (s.statistic == k)].iloc[0]
        b = old[(old.space == "readout_hz") & (old.statistic == k)]
        b = b.iloc[0] if not b.empty else None
        fa = f"{a['mean']:.2f} & [{a.t_ci_low:.2f}, {a.t_ci_high:.2f}] & {a.d_z:.2f} & {num(a.sign_flip_p, 2)}"
        fb = "-- & -- & -- & --" if b is None else f"{b['mean']:.2f} & [{b.t_ci_low:.2f}, {b.t_ci_high:.2f}] & {b.d_z:.2f} & {num(b.sign_flip_p, 2)}"
        lines.append(f"{v} & {fa} & {fb}\\\\")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    (OUT / "native.tex").write_text("\n".join(lines))


def calibration_table():
    c = pd.read_csv(PS / "confirm/calibration.csv")
    c = c[c.run == "confirm-h1"]
    lines = [r"\begin{table}[ht]\centering\small",
             r"\caption{Known-null calibration used by every confirmatory run (500 structureless graphs, 19 draws each, production swap budget, calibration seed 0). FPR: share of null graphs rejected at $\alpha=0.05$ with Clopper--Pearson CI; uniformity: $\chi^2$ test of the 5 rank bins; excess: one-sided binomial test of FPR $>5\%$; power: probability that the excess test flags a method whose true FPR is 7.5\% or 10\%.}\label{tab:cal}",
             r"\begin{tabular}{lrrrrrrc}\toprule Rung & FPR (\%) & 95\% CI & Uniformity $p$ & Cohen's $w$ & Excess $p$ & Power (7.5\% / 10\%) & Pass\\\midrule"]
    for _, r in c.iterrows():
        lines.append(f"{RUNG[r.rung]} & {100*r.fp_rate:.1f} & [{100*r.fp_ci_low:.1f}, {100*r.fp_ci_high:.1f}] & {r.uniformity_p:.2f} & {r.cohen_w:.3f} & {r.excess_p:.3f} & {r.excess_power_fp75:.2f} / {r.excess_power_fp100:.2f} & {'\\checkmark' if r.passed else '$\\times$'}\\\\")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    (OUT / "calibration.tex").write_text("\n".join(lines))


def rl_table():
    o = pd.read_csv(RLD / "ordering.csv")
    lab = {"P": "Task performance $P$", "H1": "H1 (Hz)", "looming_threat": "Looming (Hz)", "vinegar": "Vinegar (Hz)", "female_fly": "Female fly (Hz)"}
    lines = [r"\begin{table}[ht]\centering\small",
             r"\caption{Random $<$ native $<$ RL. Shuffles: confirmatory run A (5,000 draws per rung); native and RL (\texttt{pilot\_top1}): 32 seeds. $\pi_{\text{nat}}$: share of shuffles $\ge$ native (Holm $p$); $\pi_{\text{RL}}$: share of shuffles $\ge$ RL (descriptive); RL$-$native: paired difference with sign-flip $p$.}\label{tab:rlorder}",
             r"\resizebox{\linewidth}{!}{\begin{tabular}{llrrrrrrl}\toprule Metric & Rung & Native & Shuffle mean & $\pi_{\text{nat}}$ (\%) & Holm $p$ & RL & $\pi_{\text{RL}}$ (\%) & Verdict\\\midrule"]
    for _, r in o.iterrows():
        m = lab.get(r.metric, r.metric)
        lines.append(f"{m} & {RUNG.get(r.rung, r.rung)} & {r.native:.3g} & {r.random_mean:.3g} & {pct(r.pi_native)} & {num(r.p_holm_native)} & {r.rl:.3g} & {pct(r.pi_rl)} & {r.verdict.replace('<', '$<$')}\\\\")
    lines += [r"\bottomrule\end{tabular}}\end{table}"]
    (OUT / "rl_ordering.tex").write_text("\n".join(lines))
    print(o[["metric", "rung", "verdict"]].to_string())


def runs_table():
    rows = []
    for folder, lab in [("full-100-original-guard", "100 draws, original guard"), ("full-100-reanalysis", "100 draws, re-analysis"),
                        ("full-1000", "1,000 draws"), ("confirm-lesion", "Confirmatory B")]:
        r = json.load(open(DATA / folder / "report.json"))
        gf = r.get("guard_failures", {})
        rows.append((lab, r.get("n_draws"), r.get("n_seeds"), ", ".join(r.get("tasks", [])),
                     " / ".join(str(gf.get(k, {}).get("failed", "--")) for k in RUNG)))
    print(rows)


if __name__ == "__main__":
    mc_table(); native_table(); calibration_table(); rl_table(); runs_table()
    print("tables written to", OUT)
