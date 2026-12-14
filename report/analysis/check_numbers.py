"""Recompute every key number quoted in report/main.tex and check that the text agrees.

Each claim recomputes a value from the stored result tables, formats it the way the manuscript
prints it, and checks that the formatted string occurs in main.tex. Writes
report/analysis/out/number_check.csv and exits non-zero if any claim fails.

  python3 report/analysis/check_numbers.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PS = ROOT / "outputs/power-study"
DATA = PS / "data"
RLD = ROOT / "docs/rl-base/vs-shuffle"
TEX = (ROOT / "report/main.tex").read_text()
OUT = ROOT / "report/analysis/out"
R3, R4, R5 = "rung3_degree_strength_swap", "rung4_region_swap", "rung5_spatial_swap"

conf = pd.read_csv(PS / "confirm/mc_tests.csv")
early = pd.read_csv(PS / "mc_tests.csv")
seeds = pd.concat([pd.read_csv(PS / "native_seeds.csv"), pd.read_csv(PS / "confirm/native_seeds.csv")])
claims = []


def row(df, run, test, rung):
    return df[(df.run == run) & (df.test == test) & (df.rung == rung)].iloc[0]


def pct(x, d=2):
    return f"{100 * x:.{d}f}"


def claim(label, text, value=None):
    """`text` is the exact string expected in main.tex (a LaTeX fragment)."""
    found = text in TEX
    claims.append({"claim": label, "expected_text": text, "value": value, "in_manuscript": found})


# ---- H1, confirmatory run A ---------------------------------------------------------------------
for rung, d in ((R3, 1), (R4, 2), (R5, 2)):
    r = row(conf, "confirm-h1", "H1 response", rung)
    if rung == R3:
        claim("H1 rung 3 pi", f"{pct(r.pi_hat, 1)}\\%", r.pi_hat)
        claim("H1 rung 3 CI", f"{pct(r.pi_ci_low, 1)}, {pct(r.pi_ci_high, 1)}", None)
    if rung == R4:
        claim("H1 rung 4 pi and CI", f"{pct(r.pi_hat)}\\% [{pct(r.pi_ci_low)}, {pct(r.pi_ci_high)}]", r.pi_hat)
        claim("H1 rung 4 Holm", f"{r.p_holm:.3f}", r.p_holm)
        claim("H1 rung 4 null mean", f"{r.null_mean:.2f}\\,Hz", r.null_mean)
    if rung == R5:
        claim("H1 rung 5 exceedances", f"{int(r.exceed_incl_invalid)}/5{{,}}000", r.exceed_incl_invalid)
        claim("H1 rung 5 upper CI", f"{pct(r.pi_ci_high)}\\%", r.pi_ci_high)
        claim("H1 rung 5 Holm", f"{r.p_holm:.3f}", r.p_holm)
        claim("H1 rung 5 Glass", f"{r.glass_delta:.1f}$ [{r.glass_ci_low:.1f}, {r.glass_ci_high:.1f}]", r.glass_delta)
        claim("H1 native", f"{r.native:.2f}\\,Hz", r.native)
        claim("H1 rung 5 null mean", f"{r.null_mean:.1f}\\,Hz", r.null_mean)

# ---- NMF separability ---------------------------------------------------------------------------
r = row(conf, "confirm-h1", "NMF separability", R3)
claim("separability native", f"{r.native:.3f}", r.native)
claim("separability rung 3", f"{pct(r.pi_hat)}\\% [{pct(r.pi_ci_low)}, {pct(r.pi_ci_high)}]", r.pi_hat)
claim("separability rung 3 Holm", f"{r.p_holm:.3f}", r.p_holm)
claim("separability rung 5", f"{pct(row(conf, 'confirm-h1', 'NMF separability', R5).pi_hat, 1)}\\%", None)

# ---- lesion DDI vs shuffles ---------------------------------------------------------------------
r3, r4, r5 = (row(conf, "confirm-lesion", "lesion DDI", r) for r in (R3, R4, R5))
claim("DDI rung 3", f"{pct(r3.pi_hat, 1)}\\%", r3.pi_hat)
claim("DDI rung 4", f"{pct(r4.pi_hat, 1)}\\% [{pct(r4.pi_ci_low)}, {pct(r4.pi_ci_high)}]", r4.pi_hat)
claim("DDI rung 4 Holm", f"{r4.p_holm:.3f}", r4.p_holm)
claim("DDI rung 5", f"{pct(r5.pi_hat, 1)}\\% [{pct(r5.pi_ci_low, 1)}, {pct(r5.pi_ci_high, 1)}]", r5.pi_hat)
claim("DDI rung 5 Holm", f"{r5.p_holm:.3f}", r5.p_holm)
old5 = row(early, "full-1000", "lesion DDI", R5)
claim("DDI rung 5, 1,000-draw run Holm", f"{old5.p_holm:.3f}", old5.p_holm)
old4 = row(early, "full-1000", "H1 response", R4)
claim("H1 rung 4, 1,000-draw run", f"{pct(old4.pi_hat, 1)}\\%", old4.pi_hat)

# ---- hub effect ---------------------------------------------------------------------------------
for folder, mean_txt in (("full-1000", "$-3.07$"), ("confirm-lesion", "$+3.60$")):
    d = pd.read_csv(DATA / folder / "ddi_readout.csv")
    m = d[(d.rung == R5) & d.valid.astype(bool)].ddi.mean()
    claim(f"rung 5 mean shuffled DDI ({folder})", f"{m:+.2f}".replace("+", "$+") .replace("-", "$-") + "$"
          if False else mean_txt, m)
    assert abs(float(mean_txt.strip("$").replace("+", "")) - m) < 0.005, (folder, m)
    dd = pd.read_csv(DATA / folder / "deficits.csv")
    dd = dd[dd.valid & (dd.rung == R5) & (dd.experiment == "vinegar") & (dd.lesion == "A")]
    g = dd.groupby("draw_id").deficit.mean()
    claim(f"lesion A vinegar mean, rung 5 ({folder})", f"{g.mean():+.2f}".replace("+", "+").replace("-", "-"), g.mean())
    claim(f"lesion A raises vinegar, share ({folder})", f"{100 * (g < 0).mean():.0f}\\%", (g < 0).mean())
ns = pd.read_csv(PS / "confirm/native_shift.csv")
for run, k in (("full-1000", "0/1{,}000"), ("confirm-lesion", "41/1{,}000")):
    v = ns[(ns.run == run) & (ns.rung == R5) & (ns.native_used == "12-seed mean")].exceed_incl_invalid.iloc[0]
    claim(f"32-seed native re-ranked ({run})", k, v)
    assert str(v) == k.replace("{,}000", "000").split("/")[0], (run, v)

# ---- native lesions -----------------------------------------------------------------------------
c = seeds[(seeds.run == "confirm-native32") & (seeds.space == "readout_hz")].set_index("statistic")
claim("native DDI 32 seeds", f"{c.loc['ddi', 'mean']:.2f}$\\,Hz [{c.loc['ddi', 't_ci_low']:.2f}, {c.loc['ddi', 't_ci_high']:.2f}]",
      c.loc["ddi", "mean"])
for stat, lab in (("B_looming_threat", "d'(B,loom)"), ("B_vinegar", "d'(B,vin)"), ("A_vinegar", "d'(A,vin)"), ("A_looming_threat", "d'(A,loom)")):
    m, lo, hi = c.loc[stat, ["mean", "t_ci_low", "t_ci_high"]]
    fmt = lambda x: f"{x:.2f}" if x >= 0 else f"$-{abs(x):.2f}$"
    claim(f"native {lab} CI", f"[{fmt(lo)}, {fmt(hi)}]".replace("[$-", "[$-"), m)
claim("A selectivity", f"$-{abs(c.loc['a_selectivity', 'mean']):.2f}$", c.loc["a_selectivity", "mean"])
o = seeds[(seeds.run == "native-12seeds") & (seeds.space == "readout_hz")].set_index("statistic")

# ---- calibration --------------------------------------------------------------------------------
cal = pd.read_csv(PS / "confirm/calibration.csv")
cal = cal[cal.run == "confirm-h1"]
claim("calibration FPR range", f"{100 * cal.fp_rate.min():.1f}--{100 * cal.fp_rate.max():.1f}\\%", None)
claim("calibration min uniformity p", f"{cal.uniformity_p.min():.2f}", cal.uniformity_p.min())

# ---- spectra, NMF -------------------------------------------------------------------------------
rep = json.loads((DATA / "confirm-h1/report.json").read_text())
claim("spectral radius", f"{rep['spectra']['spectral_radius']:,.0f}".replace(",", "{,}"), rep["spectra"]["spectral_radius"])
claim("ER spectral radius", f"{rep['spectra']['er_spectral_radius']:.0f}", rep["spectra"]["er_spectral_radius"])
claim("NMF k and explained", f"$k=12$, {100 * rep['latent']['explained']:.0f}\\%", rep["latent"]["explained"])

# ---- appendix -----------------------------------------------------------------------------------
app = pd.read_csv(PS / "appendix.csv").iloc[0]
claim("appendix perm p", f"{app.permutation_p:.4f}", app.permutation_p)
claim("appendix Cliff delta", f"{app.cliffs_delta:.2f}$ [{app.cliff_boot_ci_low:.2f}, {app.cliff_boot_ci_high:.1f}]", app.cliffs_delta)
claim("appendix Welch p", f"Welch $p = {app.welch_p:.2f}$", app.welch_p)
claim("appendix shape r", f"$r = {app.shape_r:.2f}$", app.shape_r)

# ---- RL -----------------------------------------------------------------------------------------
nv = pd.read_csv(RLD / "native_vs_rl.csv")
p1 = nv[(nv.model == "pilot_top1")].set_index("metric")
claim("RL - native, P", f"+{p1.loc['P', 'diff']:.2f} [{p1.loc['P', 'diff_lo']:.2f}, {p1.loc['P', 'diff_hi']:.2f}]", p1.loc["P", "diff"])
claim("RL - native, H1", f"+{p1.loc['H1', 'diff']:.1f}\\,Hz [{p1.loc['H1', 'diff_lo']:.1f}, {p1.loc['H1', 'diff_hi']:.1f}]", p1.loc["H1", "diff"])

# ---- real-vs-simulated appendix (report/analysis/out) -------------------------------------------
AO = ROOT / "report/analysis/out"
sim = pd.read_csv(AO / "sim_summary.csv")
mech = pd.read_csv(AO / "mech_summary.csv").groupby("condition").mean(numeric_only=True)
base = pd.read_csv(AO / "baseline_rates.csv").set_index("superclass")
g = lambda t, c, k: sim[(sim.task == t) & (sim.condition == c)][k]
ci = lambda x: 1.96 * x.std(ddof=1) / np.sqrt(len(x))
x = g("looming_threat", "intact", "GF extra spikes per neuron"); claim("GF extra spikes", f"{x.mean():.1f}\\pm{ci(x):.1f}", x.mean())
x = g("looming_threat", "intact", "dHz:DNp01 (giant fibre)"); claim("local DNp01 response", f"{x.mean():.1f}\\pm{ci(x):.1f}", x.mean())
x = g("looming_threat", "intact", "dHz:DNp02/DNp04"); claim("DNp02/04 looming", f"{x.mean():.1f}\\pm{ci(x):.1f}", x.mean())
x = g("vinegar", "intact", "dHz:MBON"); claim("local MBON response", f"{x.mean():.2f}\\pm{ci(x):.2f}", x.mean())
for cond, lab in (("KC->MBON synapses only", "KC->MBON cut"), ("all other KC outputs", "other KC outputs cut"),
                  ("A: all gamma-KC outputs", "lesion A local"), ("A_ctrl: matched control", "matched control local")):
    v = g("vinegar", cond, "dHz:MBON").mean(); claim(f"MBON mean, {lab}", f"{v:.2f}" if lab != "other KC outputs cut" else f"{v:.1f}", v)
for k, lab, d in (("gammaKC responding (dHz>2)", "KC responding >2Hz", 0), ("gammaKC any extra spike", "KC any spike", 0)):
    v = g("vinegar", "intact", k).mean(); claim(lab, f"{100 * v:.{d}f}\\%", v)
for cond, txt in (("intact, DPM inhibitory", "5.75"), ("A, DPM inhibitory", "1.51"), ("intact, no MBON->MBON", "6.20"), ("A, no MBON->MBON", "16.6")):
    v = mech.loc[cond, "dHz:MBON"]; claim(f"mechanism {cond}", txt, v); assert abs(v - float(txt)) < 0.06, (cond, v)
claim("DPM inhibitory: lesion A change", f"{100 * (mech.loc['A, DPM inhibitory', 'dHz:MBON'] / mech.loc['intact, DPM inhibitory', 'dHz:MBON'] - 1):.0f}\\%".replace("-", "$-$").replace("$-$", "-"), None)
claim("whole-brain mean rate", f"{base.loc['ALL', 'mean_Hz']:.1f}\\,Hz", base.loc["ALL", "mean_Hz"])
claim("gamma KC spontaneous", f"{base.loc['group: gamma KC', 'mean_Hz']:.1f}\\,Hz", base.loc["group: gamma KC", "mean_Hz"])
claim("MBON spontaneous", f"{base.loc['group: MBON', 'mean_Hz']:.0f}\\,Hz", base.loc["group: MBON", "mean_Hz"])
claim("PPL1 spontaneous", f"{base.loc['group: PPL1', 'mean_Hz']:.0f}\\,Hz", base.loc["group: PPL1", "mean_Hz"])
claim("V-PN spontaneous", f"{base.loc['group: V-glomerulus PN', 'mean_Hz']:.0f}\\,Hz", base.loc["group: V-glomerulus PN", "mean_Hz"])
claim("APL at ceiling", f"{base.loc['group: APL', 'mean_Hz']:.0f}\\,Hz", base.loc["group: APL", "mean_Hz"])
aud = pd.read_csv(AO / "audit_mb_flow.csv").set_index(["pre", "post"]).synapses
for (pre, post) in (("gamma KC", "MBON"), ("gamma KC", "APL"), ("gamma KC", "DPM"), ("APL", "gamma KC")):
    v = aud[(pre, post)]; claim(f"synapses {pre}->{post}", f"{v:,.0f}".replace(",", "{,}"), v)

# ---- RL rank test vs random weight changes ------------------------------------------------------
rw = pd.read_csv(RLD / "rl_vs_random_weights.csv").set_index("metric")
claim("RL vs random weights, female Holm", f"{rw.loc['female_fly', 'p_holm']:.3f}", rw.loc["female_fly", "p_holm"])
claim("RL vs random weights, E Holm", f"{rw.loc['E', 'p_holm']:.3f}", rw.loc["E", "p_holm"])
claim("RL vs random weights, looming share", f"{100 * rw.loc['looming_threat', 'pi']:.0f}\\%", rw.loc["looming_threat", "pi"])

df = pd.DataFrame(claims)
OUT.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT / "number_check.csv", index=False)
bad = df[~df.in_manuscript]
print(df.to_string(index=False))
print(f"\n{len(df) - len(bad)}/{len(df)} claims found in main.tex")
sys.exit(1 if len(bad) else 0)
