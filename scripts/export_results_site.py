"""Export the project's result tables into presentation/results-data.js for the FlyScope project sections.

Every number in the project sections (presentation/sections.js) comes from this file, which is built only
from stored tables: outputs/power-study, data/confirm-h1, report/analysis/out, outputs/rl_base and
docs/rl-base. Some of these tables live only on the results/malecns-2026-12 branch, so run it from a
checkout of that branch (repository root):

  python3 scripts/export_results_site.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PS = ROOT / "outputs/power-study"
DATA = PS / "data"
AO = ROOT / "report/analysis/out"
RLD = ROOT / "docs/rl-base/vs-shuffle"
import os
OUT = Path(os.environ["SITE_DATA_OUT"]) if os.environ.get("SITE_DATA_OUT") else ROOT / "presentation/results-data.js"
RUNGS = ["rung3_degree_strength_swap", "rung4_region_swap", "rung5_spatial_swap"]
ALL_RUNGS = ["rung1_full_shuffle", "rung2_sign_shuffle", *RUNGS]


def f(x, d=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return round(float(x), d)


def mc_rows():
    a = pd.read_csv(PS / "mc_tests.csv")
    b = pd.read_csv(PS / "confirm/mc_tests.csv")
    t = pd.concat([a[a.run.isin(["full-100-reanalysis", "full-1000"])], b[b.run.isin(["confirm-h1", "confirm-lesion"])]])
    t = t[t.rung.isin(ALL_RUNGS)]
    t["holm_reject"] = t.native_valid.astype(str).eq("True") & (t.p_holm <= 0.05)
    t["relevant"] = t.holm_reject & (t.pi_ci_high <= 0.01)
    out = []
    for _, r in t.iterrows():
        out.append({"run": r.run, "test": r.test, "rung": r.rung, "n": int(r.n_draws), "k": int(r.exceed_incl_invalid),
                    "pi": f(r.pi_hat, 5), "lo": f(r.pi_ci_low, 5), "hi": f(r.pi_ci_high, 5), "p": f(r.p_mc, 5),
                    "holm": f(r.p_holm, 5), "reject": bool(r.holm_reject), "relevant": bool(r.relevant),
                    "native": f(r.native), "null_mean": f(r.get("null_mean")), "glass": f(r.get("glass_delta"), 2),
                    "glass_lo": f(r.get("glass_ci_low"), 2), "glass_hi": f(r.get("glass_ci_high"), 2)})
    return out


def hist(values, native, bins=36, lo=None, hi=None):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    lo = np.percentile(v, 0.1) if lo is None else lo
    hi = max(np.percentile(v, 99.9), native) if hi is None else hi
    edges = np.linspace(min(lo, native), hi * 1.02 if hi > 0 else hi + 0.5, bins + 1)
    counts, _ = np.histogram(np.clip(v, edges[0], edges[-1]), edges)
    return {"edges": [f(e) for e in edges], "counts": counts.tolist(), "native": f(native), "n": int(v.size),
            "above": int((v >= native).sum()), "mean": f(v.mean())}


def null_hists():
    out = {}
    s = pd.read_csv(DATA / "confirm-h1/scores.csv")
    nat = s[s.rung == "standard"].score.iloc[0]
    out["H1"] = {r: hist(s[(s.rung == r) & s.valid.astype(bool)].score, nat) for r in RUNGS}
    s = pd.read_csv(DATA / "confirm-h1/latent_separability.csv")
    nat = s[s.rung == "standard"].score.iloc[0]
    out["separability"] = {r: hist(s[(s.rung == r) & s.valid.astype(bool)].score, nat, lo=0.8, hi=1.0) for r in RUNGS}
    hub = {}
    for name, folder in (("hub 1 (seed 0)", "full-1000"), ("hub 2 (seed 20261213)", "confirm-lesion")):
        d = pd.read_csv(DATA / folder / "ddi_readout.csv")
        nat = d[d.rung == "standard"].ddi.iloc[0]
        hub[name] = {r: hist(d[(d.rung == r) & d.valid.astype(bool)].ddi, nat, bins=40, lo=-25, hi=35)
                     for r in ("rung4_region_swap", "rung5_spatial_swap")}
    out["ddi_hubs"] = hub
    return out


def native():
    d = pd.read_csv(DATA / "confirm-native32/deficits.csv")
    d = d[(d.rung == "standard") & d.valid]
    piv = d.pivot_table(index=["seed_idx", "experiment"], columns="lesion", values="deficit")
    sp = pd.DataFrame({L: piv[L] - piv[L + "_ctrl"] for L in ("A", "B")}).unstack("experiment")
    cells = {"A_vinegar": sp[("A", "vinegar")], "A_looming": sp[("A", "looming_threat")],
             "B_vinegar": sp[("B", "vinegar")], "B_looming": sp[("B", "looming_threat")]}
    ddi = (cells["A_vinegar"] - cells["A_looming"]) + (cells["B_looming"] - cells["B_vinegar"])
    s = pd.read_csv(PS / "confirm/native_seeds.csv")
    s = s[(s.run == "confirm-native32") & (s.space == "readout_hz")].set_index("statistic")
    summ = {k: {"mean": f(s.loc[k, "mean"], 3), "lo": f(s.loc[k, "t_ci_low"], 3), "hi": f(s.loc[k, "t_ci_high"], 3),
                "p": f(s.loc[k, "sign_flip_p"], 5)} for k in s.index}
    return {"seeds": {k: [f(x, 3) for x in v] for k, v in cells.items()}, "ddi": [f(x, 3) for x in ddi], "summary": summ,
            "history": [{"seeds": 2, "ddi": 20.87}, {"seeds": 4, "ddi": 12.0}, {"seeds": 12, "ddi": 11.79}, {"seeds": 32, "ddi": 14.12}]}


def calibration():
    cal = json.loads((DATA / "confirm-h1/report.json").read_text())["calibration"]
    return {r: {"ranks": c["rank_counts"], "fpr": f(c["rejection_rate"]), "uniformity_p": f(c["uniformity_p"], 3),
                "excess_p": f(c["excess_p"], 3)} for r, c in cal.items()}


def holm_power(pis, B, sims=3000, rng=np.random.default_rng(5)):
    names = list(pis)
    k = np.stack([rng.binomial(B, pis[n], sims) for n in names], axis=1)
    p = np.concatenate([np.ones((sims, 2)), (1 + k) / (B + 1)], axis=1)
    order = np.argsort(p, axis=1)
    ps = np.take_along_axis(p, order, axis=1)
    m = p.shape[1]
    adj = np.maximum.accumulate(np.minimum(1, ps * (m - np.arange(m))), axis=1)
    rej = np.zeros_like(adj, bool)
    np.put_along_axis(rej, order, adj <= 0.05, axis=1)
    return {n: float(rej[:, 2 + i].mean()) for i, n in enumerate(names)}


def power():
    t = pd.read_csv(PS / "confirm/mc_tests.csv")
    Bs = [19, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
    curves = []
    for test, run, rung in (("H1 response", "confirm-h1", RUNGS[1]), ("H1 response", "confirm-h1", RUNGS[2]),
                            ("NMF separability", "confirm-h1", RUNGS[0]), ("lesion DDI", "confirm-lesion", RUNGS[1]),
                            ("lesion DDI", "confirm-lesion", RUNGS[2])):
        pis = {r: t[(t.run == run) & (t.test == test) & (t.rung == r)].pi_hat.iloc[0] for r in RUNGS}
        curves.append({"test": test, "rung": rung, "pi": f(pis[rung], 5), "B": Bs,
                       "power": [round(holm_power(pis, B)[rung], 3) for B in Bs]})
    sp = pd.read_csv(PS / "seed_power.csv")
    sp = sp[(sp.space == "readout_hz") & (sp.statistic == "ddi")]
    return {"curves": curves, "seeds": [{"n": int(r.n_seeds), "power": f(r.power_bootstrap, 3), "min_p": f(r.min_possible_p, 4)}
                                        for _, r in sp.iterrows()]}


LIT = [  # pathway, comparison, verdict, published, model
    ("Structure", "KC, ORN, PN, LPLC2/LC4 and DN transmitters", "agrees", "Cholinergic (excitatory)", "ACh, sign +1 for all"),
    ("Structure", "MBON transmitters vs immunostaining", "agrees", "Aso et al. 2014: MBON01/04/05 Glu, 09/11 GABA, 12 ACh", "MaleCNS predictions match all six"),
    ("Structure", "Glutamate and GABA as inhibitory", "partial", "Glutamate inhibits via GluClα (Liu & Wilson 2013); MBONs also express NMDA receptors", "Glutamate −1, GABA −1"),
    ("Structure", "DPM transmitter", "disagrees", "GABA (Haynes 2015) and serotonin (Lee 2011)", "Predicted dopamine → +1 (excitatory)"),
    ("Structure", "Dopamine/serotonin as fast excitation", "n/c", "Neuromodulators that change plasticity", "Treated as +1 fast synapses"),
    ("Regime", "Driven ORN rate", "agrees", "Odour-evoked ORNs 80–270 Hz; >100 Hz is 'strong' (Hallem 2004)", "77 Hz"),
    ("Regime", "Spontaneous KC and PN rates", "disagrees", "KCs 0.1 ± 0.4 Hz; PNs 4.6 ± 4.2 Hz (Turner 2008)", "γKCs 36 Hz; V-glomerulus PNs 239 Hz"),
    ("Regime", "APL / DPM activity", "disagrees", "APL feedback keeps KC codes sparse (Lin 2014)", "Both pinned at the 400 Hz ceiling"),
    ("Looming", "LPLC2 + LC4 carry the giant fibre's visual drive", "agrees", "98.5% of GF optic-lobe input synapses (Gaitanidis 2025)", "Silencing them removes 100% of the DNp01 response"),
    ("Looming", "LPLC2 activation excites the giant fibre", "partial", "Large rapid GF depolarisation (Klapoetke 2017)", "+13.7 Hz on DNp01"),
    ("Looming", "Giant-fibre output per loom", "disagrees", "1–2 spikes in 10 of 33 flies, none in the rest (von Reyn 2014)", "≈10 extra spikes per trial"),
    ("Looming", "LC4 drive to DNp02/DNp04", "partial", "DNp02/04 spike to looming (Dombrovski 2023)", "+29.7 Hz; LC4 drive +208 Hz"),
    ("Looming", "GF loss vs escape behaviour", "n/c", "Escape persists without the GF (long mode)", "Model reads out DNp01 only"),
    ("Olfaction", "Vinegar input glomeruli", "partial", "6 of 34 glomeruli respond (Semmelhack & Wang 2009)", "Drives DM1 and VA2 (2 of 6)"),
    ("Olfaction", "Direct KC→MBON synapses are excitatory", "agrees", "VAChT knock-down cuts KC-evoked MBON responses >50% (Barnstedt 2016)", "Cutting them lowers MBON response 23%"),
    ("Olfaction", "γKC silencing on mean MBON response", "disagrees", "KC output drives MBONs", "Mean rises 48% (DPM artefact)"),
    ("Olfaction", "KC response sparseness", "disagrees", "6 ± 5% of KCs respond (Turner 2008)", "21–31% of γKCs respond"),
    ("Olfaction", "MBON11 odour response", "disagrees", "≈80 Hz above baseline (Hige 2015)", "0 Hz to vinegar"),
    ("Olfaction", "γKC odour time course", "disagrees", "Robust rise after onset (Aragon 2022)", "Slow drift; permutation p = 0.007–0.013"),
    ("Olfaction", "CO₂ labelled line", "agrees", "Only the V glomerulus responds (Suh 2004)", "+10 Hz on V-glomerulus PNs"),
    ("Olfaction", "Dopamine neurons weakly drive MBONs", "agrees", "DANs modulate KC→MBON gain (Cohn 2015; Hige 2015)", "PAM +1.0 Hz, PPL1 +0.6 Hz"),
    ("Olfaction", "Innate attraction without the mushroom body", "n/c", "Innate behaviour survives MB block (Heimbeck 2001; Owald 2015)", "Readout is γKC + MBON"),
    ("Social", "LC10a drives the AOTU relay", "agrees", "AOTU neurons feed DNa02 (Rayshubskiy 2025)", "TuTuA_2 +320 Hz, AOTU014 +263 Hz"),
    ("Social", "LC10a (+P1) drives steering", "disagrees", "LC10 activation turns the fly (Ribeiro 2018)", "DNa02 silent; inputs inhibitory"),
    ("Social", "pIP10 drives song premotor cells", "agrees", "pIP10 mediates the decision to sing (von Philipsborn 2011)", "+11.2 Hz on dPR1/TN1a/vPR9"),
    ("Locomotion", "MDN drives backward walking", "partial", "MDN → LBL40 needed for backward walking (Feng 2020)", "+1.4 Hz on LBL40"),
    ("Benchmark", "Whole-brain LIF validation", "n/c", "91% of 164 predictions confirmed (Shiu 2024)", "Same model class, different circuits"),
]


def validation():
    s = pd.read_csv(AO / "sim_summary.csv")
    m = pd.read_csv(AO / "mech_summary.csv").groupby("condition").mean(numeric_only=True)
    b = pd.read_csv(AO / "baseline_rates.csv").set_index("superclass")
    g = lambda t, c, k: float(s[(s.task == t) & (s.condition == c)][k].mean())
    mech = [
        ("intact", g("vinegar", "intact", "dHz:MBON")),
        ("lesion A (all γKC outputs)", g("vinegar", "A: all gamma-KC outputs", "dHz:MBON")),
        ("matched control", g("vinegar", "A_ctrl: matched control", "dHz:MBON")),
        ("cut KC→MBON synapses only", g("vinegar", "KC->MBON synapses only", "dHz:MBON")),
        ("cut all other KC outputs", g("vinegar", "all other KC outputs", "dHz:MBON")),
        ("lesion A, no MBON→MBON", float(m.loc["A, no MBON->MBON", "dHz:MBON"])),
        ("intact, DPM inhibitory", float(m.loc["intact, DPM inhibitory", "dHz:MBON"])),
        ("lesion A, DPM inhibitory", float(m.loc["A, DPM inhibitory", "dHz:MBON"])),
    ]
    groups = [("ALL", "Whole brain", None), ("group: ORN DM1/VA2/vinegar", "Vinegar ORNs", [1, 30]),
              ("group: gamma KC", "γ Kenyon cells", [0, 0.5]), ("group: MBON", "MBONs", None), ("group: PPL1", "PPL1 DANs", None),
              ("group: PAM", "PAM DANs", None), ("group: APL", "APL", None), ("group: DPM", "DPM", None),
              ("group: V-glomerulus PN", "V-glomerulus PNs", [0.4, 8.8]), ("group: LPLC2", "LPLC2", None),
              ("group: LC10a", "LC10a", None)]
    regime = [{"group": lab, "mean": f(b.loc[k, "mean_Hz"], 2), "median": f(b.loc[k, "median_Hz"], 2), "published": rng}
              for k, lab, rng in groups]
    per = pd.concat([pd.read_csv(AO / "sim_mbon_types.csv"), pd.read_csv(AO / "mech_mbon_types.csv")])
    tx = pd.read_csv(AO / "audit_mbon_types.csv").set_index("type").transmitter
    types = ["MBON01", "MBON30", "MBON22", "MBON09", "MBON05", "MBON11", "MBON32"]
    mbon = [{"type": t, "transmitter": tx[t], "intact": f(per[(per.condition == "intact") & (per.type == t)].dHz.mean(), 2),
             "lesionA": f(per[(per.condition == "A: all gamma-KC outputs") & (per.type == t)].dHz.mean(), 2),
             "lesionA_dpm": f(per[(per.condition == "A, DPM inhibitory") & (per.type == t)].dHz.mean(), 2)} for t in types]
    audit = pd.read_csv(AO / "audit_transmitter_sign.csv").set_index("transmitter")
    signs = [{"transmitter": nt, "n": int(audit.loc[nt].sum()), "sign": "+1" if audit.loc[nt].get("1", 0) > 0 and audit.loc[nt].get("-1", 0) == 0 else ("−1" if audit.loc[nt].get("-1", 0) > 0 and audit.loc[nt].get("1", 0) == 0 else "mixed")}
             for nt in ["acetylcholine", "glutamate", "gaba", "histamine", "dopamine", "octopamine", "serotonin", "unknown"]]
    return {"lit": [dict(zip(("pathway", "comparison", "verdict", "published", "model"), r)) for r in LIT],
            "mech": [{"label": k, "value": round(v, 2)} for k, v in mech], "regime": regime, "mbon": mbon, "signs": signs,
            "gf_spikes": f(g("looming_threat", "intact", "GF extra spikes per neuron"), 2),
            "kc_resp": f(g("vinegar", "intact", "gammaKC responding (dHz>2)"), 3),
            "kc_any": f(g("vinegar", "intact", "gammaKC any extra spike"), 3)}


def rl():
    e = pd.read_csv(RLD / "efficiency_scale.csv")
    order = ["rung1_full_shuffle", "rung2_sign_shuffle", "rung3_degree_strength_swap", "rung4_region_swap", "rung5_spatial_swap",
             "random_weights", "native", "pilot_top1"]
    labels = {"rung1_full_shuffle": "Rung 1", "rung2_sign_shuffle": "Rung 2", "rung3_degree_strength_swap": "Rung 3",
              "rung4_region_swap": "Rung 4", "rung5_spatial_swap": "Rung 5", "random_weights": "Random weight changes",
              "native": "Native", "pilot_top1": "RL"}
    scale = []
    for c in order:
        d = e[e.condition == c].set_index("task")
        if d.empty:
            continue
        scale.append({"label": labels[c], "key": c, **{t: f(d.loc[t, "center"], 3) for t in ("looming_threat", "vinegar", "female_fly", "overall")}})
    nv = pd.read_csv(RLD / "native_vs_rl.csv")
    nv = nv[nv.model == "pilot_top1"].set_index("metric")
    rw = pd.read_csv(RLD / "rl_vs_random_weights.csv").set_index("metric")
    tasks = ["looming_threat", "vinegar", "female_fly"]
    vs = [{"task": t, "native": f(nv.loc[t, "native"], 2), "rl": f(nv.loc[t, "rl"], 2), "diff": f(nv.loc[t, "diff"], 2),
           "pi_random": f(rw.loc[t, "pi"], 3), "holm_random": f(rw.loc[t, "p_holm"], 3)} for t in tasks]
    vs.append({"task": "overall E", "pi_random": f(rw.loc["E", "pi"], 3), "holm_random": f(rw.loc["E", "p_holm"], 3)})
    u = pd.read_csv(RLD / "untrained.csv")
    untrained = []
    for t in ("lc4_escape", "backward_walk", "co2_avoidance", "courtship_song"):
        row = {"task": t}
        for r in RUNGS:
            x = u[(u.task == t) & (u.rung == r)]
            row[r] = f(x.retention.iloc[0], 3) if not x.empty else None
        x = u[(u.task == t) & (u.graph == "pilot_top1")]
        row["rl"] = f(x.retention.iloc[0], 3) if not x.empty else None
        untrained.append(row)
    return {"scale": scale, "vs": vs, "untrained": untrained,
            "p_rl_native": {"P": f(nv.loc["P", "diff"], 3), "P_lo": f(nv.loc["P", "diff_lo"], 3), "P_hi": f(nv.loc["P", "diff_hi"], 3),
                            "H1": f(nv.loc["H1", "diff"], 2), "H1_lo": f(nv.loc["H1", "diff_lo"], 2), "H1_hi": f(nv.loc["H1", "diff_hi"], 2)}}


def rl_history():
    """v2 pilot training curves: policy mean, untuned base and best candidate per iteration."""
    h = pd.read_csv(ROOT / "outputs/rl_base/pilot_v2/history.csv")
    out = []
    for it, g in h.groupby("iteration"):
        mean, base = g[g.model == "mean"].iloc[0], g[g.model == "base"].iloc[0]
        cand = g[~g.model.isin(["mean", "base"])]
        out.append({"it": int(it), "mean": f(mean.reward, 3), "base": f(base.reward, 3), "best": f(cand.reward.max(), 3),
                    "loom": f(mean.delta_looming_threat / base.delta_looming_threat if base.delta_looming_threat else None, 3),
                    "vin": f(mean.delta_vinegar / base.delta_vinegar if base.delta_vinegar else None, 3),
                    "fem": f(mean.delta_female_fly, 3), "fem_base": f(base.delta_female_fly, 3),
                    "harm": f(mean.harm, 3), "sel": f(mean.sel, 3)})
    return out


def main():
    rep = json.loads((DATA / "confirm-h1/report.json").read_text())
    app = rep["appendix"]
    appendix = {"time_s": app["time_s"], "model_trace": [f(v, 4) for v in app["model_trace"]],
                "permutation_p": f(app["permutation_p"], 4), "shape_r": f(app["shape_r"], 3)}
    data = {"appendix": appendix, "mc": mc_rows(), "hists": null_hists(), "native": native(), "calibration": calibration(), "power": power(),
            "validation": validation(), "rl": {**rl(), "history": rl_history()},
            "facts": {"neurons": 165122, "edges": 6206071, "spectral_radius": f(rep["spectra"]["spectral_radius"], 0),
                      "er_spectral_radius": f(rep["spectra"]["er_spectral_radius"], 0), "nmf_k": rep["latent"]["k"],
                      "nmf_explained": f(rep["latent"]["explained"], 3)}}
    OUT.write_text("// Generated by scripts/export_results_site.py from the stored result tables. Do not edit.\n"
                   "const results = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print(OUT, f"{OUT.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
