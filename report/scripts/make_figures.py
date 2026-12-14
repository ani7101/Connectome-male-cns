"""Build every figure of the project report from the result tables.

Inputs (read-only):
  PS  = Connectome-male-cns/outputs/power-study   (power-study tables and per-run data)
  RL  = Connectome-male-cns-rl/docs/rl-base       (RL figures, copied as-is)
Output: report/figures/*.pdf (+ figures/rl/*.png)

Run from the repository root (or the project folder):  python3 report/scripts/make_figures.py
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
# Works from the repository (report/ next to outputs/ and docs/) or from the project folder
# that holds the Connectome-male-cns and Connectome-male-cns-rl checkouts side by side.
_REPO = (ROOT / "outputs/power-study").exists()
PS = ROOT / "outputs/power-study" if _REPO else ROOT / "Connectome-male-cns/outputs/power-study"
DATA = PS / "data"
RLD = ROOT / "docs/rl-base" if _REPO else ROOT / "Connectome-male-cns-rl/docs/rl-base"
OUT = ROOT / "report/figures"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "rl").mkdir(exist_ok=True)
import os
PREVIEW = Path(os.environ["FIG_PREVIEW"]) if os.environ.get("FIG_PREVIEW") else None

# Palette: one hue per rung, neutral grey for shuffles, accent for the native brain.
C = {"rung1": "#9aa5b1", "rung2": "#7b8794", "rung3": "#4c78a8", "rung4": "#f58518",
     "rung5": "#54a24b", "native": "#d62728", "rl": "#1f77b4", "grey": "#8c8c8c", "light": "#e9eef3"}
RUNGS = ["rung3_degree_strength_swap", "rung4_region_swap", "rung5_spatial_swap"]
RUNG_LABEL = {"rung1_full_shuffle": "Rung 1", "rung2_sign_shuffle": "Rung 2",
              "rung3_degree_strength_swap": "Rung 3", "rung4_region_swap": "Rung 4",
              "rung5_spatial_swap": "Rung 5"}
RUNG_COLOR = {"rung3_degree_strength_swap": C["rung3"], "rung4_region_swap": C["rung4"],
              "rung5_spatial_swap": C["rung5"]}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    if PREVIEW:
        fig.savefig(PREVIEW / f"{name}.png", dpi=110)
    plt.close(fig)
    print("wrote", name)


def panel(ax, letter):
    ax.text(-0.12, 1.06, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")


def clopper(k, n):
    lo = 0.0 if k == 0 else stats.beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(0.975, k + 1, n - k)
    return lo, hi


# ----------------------------------------------------------------------------------------------
# Figure 1. Pipeline schematic
# ----------------------------------------------------------------------------------------------
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.set_xlim(0, 100), ax.set_ylim(0, 36), ax.axis("off")
    boxes = [
        (1, "MaleCNS\nconnectome", "165,122 neurons\n6.2 M edges\n(≥5 synapses)\nsigned by NT", "#dbe7f3"),
        (17.5, "Wiring", "native, or a\ndraw from\nrungs 1–5\n(Besag–Clifford)", "#fde6cf"),
        (34, "Lesion", "intact\nA (γ KC)\nB (LPLC2/LC4)\n+ matched controls", "#f6d5d5"),
        (50.5, "Paired LIF\nsimulation", "stimulus vs\nblank, same\nseed; 1 s,\n0.5 ms steps", "#dcefd8"),
        (67, "Readouts", "Δrate (Hz) on\nregistered\ncells; activity\nguard", "#ece3f3"),
        (83.5, "Statistics", "rank test,\nHolm, sign-flip,\nNMF, power\nand CIs", "#f2f2f2"),
    ]
    for x, title, body, col in boxes:
        ax.add_patch(FancyBboxPatch((x, 6), 15, 24, boxstyle="round,pad=0.4,rounding_size=1.5",
                                    fc=col, ec="#555555", lw=0.8))
        ax.text(x + 7.5, 25.5, title, ha="center", va="center", fontsize=8.5, fontweight="bold")
        ax.text(x + 7.5, 13.5, body, ha="center", va="center", fontsize=5.9, color="#333333")
    for x in (16.2, 32.7, 49.2, 65.7, 82.2):
        ax.add_patch(FancyArrowPatch((x, 18), (x + 1.6, 18), arrowstyle="-|>", mutation_scale=9, lw=1, color="#333333"))
    ax.text(50, 1.5, "repeated for every (rung, draw, lesion, task, seed): up to 200,040 paired simulations per run",
            ha="center", fontsize=7, style="italic", color="#444444")
    save(fig, "fig01_pipeline")


# ----------------------------------------------------------------------------------------------
# Figure 2. The randomization ladder on a toy network
# ----------------------------------------------------------------------------------------------
def toy_graph(rng):
    """12 neurons in 3 regions laid out in space; signs E/I; integer weights."""
    pos = np.array([[0.15, 0.80], [0.30, 0.92], [0.22, 0.62], [0.38, 0.72],   # region a
                    [0.62, 0.86], [0.78, 0.94], [0.70, 0.68], [0.86, 0.74],   # region b
                    [0.40, 0.22], [0.55, 0.12], [0.62, 0.34], [0.30, 0.38]])  # region c
    region = np.array([0] * 4 + [1] * 4 + [2] * 4)
    sign = np.array([1, 1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1])
    edges = [(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 0, 1), (3, 4, 2), (3, 6, 1), (4, 5, 1), (5, 7, 2),
             (6, 7, 1), (7, 10, 2), (6, 10, 1), (10, 9, 2), (9, 8, 1), (8, 11, 1), (11, 2, 2), (2, 11, 1),
             (4, 6, 2), (1, 4, 1)]
    return pos, region, sign, edges


def rewire_toy(kind, pos, region, sign, edges, rng, radius=0.33, n_try=4000):
    E = [list(e) for e in edges]
    occ = {(a, b) for a, b, _ in E}
    n = len(pos)
    if kind in ("rung1", "rung2"):
        out, used = [], set()
        for a, b, w in E:
            while True:
                pre = rng.integers(n) if kind == "rung1" else rng.choice(np.flatnonzero(sign == sign[a]))
                post = rng.integers(n)
                if pre != post and (pre, post) not in used:
                    used.add((pre, post)); out.append((int(pre), int(post), w)); break
        return out
    for _ in range(n_try):
        i, j = rng.choice(len(E), 2, replace=False)
        (a, b, w1), (c, d, w2) = E[i], E[j]
        if w1 != w2 or len({a, b, c, d}) < 4 or (a, d) in occ or (c, b) in occ:
            continue
        if kind in ("rung4", "rung5") and not (region[b] == region[d]):
            continue
        if kind == "rung5" and (np.linalg.norm(pos[a] - pos[d]) > radius or np.linalg.norm(pos[c] - pos[b]) > radius):
            continue
        occ -= {(a, b), (c, d)}; occ |= {(a, d), (c, b)}
        E[i], E[j] = [a, d, w1], [c, b, w2]
    return [tuple(e) for e in E]


def draw_toy(ax, pos, region, sign, edges, base_edges, title, subtitle):
    rc = ["#c6dbef", "#fdd0a2", "#c7e9c0"]
    for k, (cx, cy, w, h) in enumerate([(0.06, 0.52, 0.42, 0.48), (0.53, 0.58, 0.42, 0.44), (0.2, 0.02, 0.52, 0.44)]):
        ax.add_patch(FancyBboxPatch((cx, cy), w, h, boxstyle="round,pad=0.01,rounding_size=0.04", fc=rc[k], ec="none", alpha=0.55))
    base = {(a, b) for a, b, _ in base_edges}
    for a, b, w in edges:
        new = (a, b) not in base
        col = "#e6550d" if new else "#525252"
        ax.add_patch(FancyArrowPatch(pos[a], pos[b], arrowstyle="-|>", mutation_scale=6, lw=0.6 + 0.5 * w,
                                     color=col, shrinkA=5, shrinkB=5, connectionstyle="arc3,rad=0.12", alpha=0.9))
    for i, (x, y) in enumerate(pos):
        ax.add_patch(Circle((x, y), 0.032, fc="white" if sign[i] > 0 else "#333333", ec="#333333", lw=0.8, zorder=5))
    ax.set_xlim(0, 1.02), ax.set_ylim(0, 1.04), ax.set_aspect("equal"), ax.axis("off")
    ax.set_title(title, fontsize=9, fontweight="bold", pad=2)
    ax.text(0.5, -0.06, subtitle, ha="center", va="top", fontsize=6.6, transform=ax.transAxes, color="#333333")


def fig_rungs():
    rng = np.random.default_rng(3)
    pos, region, sign, edges = toy_graph(rng)
    fig = plt.figure(figsize=(7.2, 6.4))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.95], hspace=0.62, wspace=0.08)
    specs = [("native", "Native", "observed MaleCNS wiring"),
             ("rung1", "Rung 1 · full shuffle", "keeps edge count + weight multiset"),
             ("rung2", "Rung 2 · sign shuffle", "+ each sign class keeps its synapses"),
             ("rung3", "Rung 3 · degree/strength swap", "+ every neuron's in/out degree & strength"),
             ("rung4", "Rung 4 · region swap", "+ region→region connection counts"),
             ("rung5", "Rung 5 · spatial swap", "+ new partners within radius R")]
    for k, (kind, title, sub) in enumerate(specs):
        ax = fig.add_subplot(gs[k // 3, k % 3])
        e = edges if kind == "native" else rewire_toy(kind, pos, region, sign, edges, np.random.default_rng(11 + k))
        draw_toy(ax, pos, region, sign, e, edges, title, sub)
        if k == 0:
            panel(ax, "a")
            fig.text(0.5, 0.965, "Toy network: shaded = regions a, b, c;  ○ excitatory, ● inhibitory neuron;  arrow width = weight;  orange = edge moved by the shuffle", ha="center", fontsize=6.8)
    # Panel b: what each rung preserves
    ax = fig.add_subplot(gs[2, :])
    props = ["Edge count &\nweight multiset", "E/I synapse\nbudget", "In/out degree\nper neuron", "In/out strength\nper neuron",
             "Region→region\nweights", "Edge length ≤ R\n(local geometry)", "Specific\npartners"]
    keep = np.array([[1, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0],
                     [1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1]])
    rows = ["Rung 1", "Rung 2", "Rung 3", "Rung 4", "Rung 5", "Native"]
    cmap = matplotlib.colors.ListedColormap(["#f3f3f3", "#4c78a8"])
    ax.imshow(keep, cmap=cmap, aspect="auto", vmin=0, vmax=1)
    for i in range(keep.shape[0]):
        for j in range(keep.shape[1]):
            ax.text(j, i, "✓" if keep[i, j] else "–", ha="center", va="center", color="white" if keep[i, j] else "#999999", fontsize=8)
    ax.set_xticks(range(len(props)), props, fontsize=6.8), ax.set_yticks(range(len(rows)), rows)
    ax.xaxis.tick_top(), ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("What each null keeps fixed (each rung inherits every constraint of the rung above)", fontsize=8.5, pad=34)
    panel(ax, "b")
    save(fig, "fig02_rungs")


# ----------------------------------------------------------------------------------------------
# Figure 3. Besag–Clifford hub sampling, single vs multi-hub
# ----------------------------------------------------------------------------------------------
def fig_hub_schematic():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    rng = np.random.default_rng(4)
    for ax, multi in zip(axes, (False, True)):
        ax.set_xlim(-1.2, 1.2), ax.set_ylim(-1.15, 1.15), ax.set_aspect("equal"), ax.axis("off")
        ax.add_patch(Circle((0, 0), 1.05, fc="#f7f7f7", ec="#bbbbbb", lw=0.8, ls="--"))
        ax.text(0, 1.1, "space of graphs that keep the rung's invariants", ha="center", fontsize=6.8, color="#666666")
        ax.scatter([0], [0], s=60, c=C["native"], zorder=6)
        ax.text(0.05, -0.12, "observed", fontsize=7, color=C["native"])
        hubs = [(0.55, 0.35)] if not multi else [(np.cos(t) * 0.62, np.sin(t) * 0.62) for t in np.linspace(0.3, 2 * np.pi + 0.3, 7)[:-1]]
        for h in hubs:
            ax.add_patch(FancyArrowPatch((0, 0), h, arrowstyle="-|>", mutation_scale=7, lw=0.9, color="#555555", shrinkA=4, shrinkB=4))
            ax.scatter(*h, s=34, marker="s", c="#333333", zorder=6)
            n = 40 if not multi else 9
            spread = 0.25 if not multi else 0.16
            pts = np.array(h) + rng.normal(0, spread, (n, 2))
            for p in pts:
                ax.plot([h[0], p[0]], [h[1], p[1]], lw=0.3, color="#9ecae1", zorder=2)
            ax.scatter(pts[:, 0], pts[:, 1], s=5, c=C["rung3"], zorder=3)
        ax.set_title("a  Single hub (all runs so far)" if not multi else "b  Multi-hub (proposed)", loc="left", fontsize=9, fontweight="bold")
        msg = ("one backward chain → hub ■;\nall B draws run forward from it.\nValid p, but the null reflects one hub."
               if not multi else "H independent hubs × B/H draws.\nHub-to-hub spread of π is measured;\np combined as 2 × mean (valid under dependence).")
        ax.text(0, -1.13, msg, ha="center", va="top", fontsize=6.6)
    save(fig, "fig03_hub_schematic")


# ----------------------------------------------------------------------------------------------
# Figure 4. H1 null distributions per rung (confirmatory run A, 5,000 draws)
# ----------------------------------------------------------------------------------------------
def null_panel(ax, null, native, color, title, xlabel, note):
    x = null[np.isfinite(null)]
    lo, hi = np.percentile(x, 0.2), max(np.percentile(x, 99.8), native * 1.08)
    bins = np.linspace(min(lo, native * 0.9 if native < 0 else lo), hi, 60)
    ax.hist(np.clip(x, bins[0], bins[-1]), bins=bins, color=color, alpha=0.8, lw=0)
    ax.axvline(native, color=C["native"], lw=1.6)
    ax.set_yscale("log"), ax.set_title(title), ax.set_xlabel(xlabel)
    ax.text(0.97, 0.95, note, transform=ax.transAxes, ha="right", va="top", fontsize=7,
            bbox=dict(fc="white", ec="#cccccc", lw=0.5, boxstyle="round,pad=0.25"))


def fig_h1():
    s = pd.read_csv(DATA / "confirm-h1/scores.csv")
    native = s[s.rung == "standard"].score.iloc[0]
    t = pd.read_csv(PS / "confirm/mc_tests.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for ax, r, L in zip(axes, RUNGS, "abc"):
        x = s[(s.rung == r) & s.valid.astype(bool)].score.to_numpy()
        row = t[(t.run == "confirm-h1") & (t.test == "H1 response") & (t.rung == r)].iloc[0]
        note = f"π = {100*row.pi_hat:.2f}% [{100*row.pi_ci_low:.2f}, {100*row.pi_ci_high:.2f}]\nHolm p = {row.p_holm:.3g}\nGlass Δ = {row.glass_delta:.1f}"
        null_panel(ax, x, native, RUNG_COLOR[r], RUNG_LABEL[r], "H1 score (Hz)", note)
        panel(ax, L)
    axes[0].set_ylabel("shuffled graphs (log)")
    axes[0].text(native + 0.8, 3, "native\n7.18 Hz", color=C["native"], fontsize=7, va="center")
    save(fig, "fig04_h1_nulls")


# ----------------------------------------------------------------------------------------------
# Figure 5. NMF separability null distributions
# ----------------------------------------------------------------------------------------------
def fig_sep():
    s = pd.read_csv(DATA / "confirm-h1/latent_separability.csv")
    native = s[s.rung == "standard"].score.iloc[0]
    t = pd.read_csv(PS / "confirm/mc_tests.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for ax, r, L in zip(axes, RUNGS, "abc"):
        x = s[(s.rung == r) & s.valid.astype(bool)].score.to_numpy()
        row = t[(t.run == "confirm-h1") & (t.test == "NMF separability") & (t.rung == r)].iloc[0]
        note = f"π = {100*row.pi_hat:.2f}% [{100*row.pi_ci_low:.2f}, {100*row.pi_ci_high:.2f}]\nHolm p = {row.p_holm:.3g}"
        bins = np.linspace(min(x.min(), 0.8), 1.0, 60)
        ax.hist(x, bins=bins, color=RUNG_COLOR[r], alpha=0.8, lw=0)
        ax.axvline(native, color=C["native"], lw=1.6)
        ax.set_yscale("log"), ax.set_title(RUNG_LABEL[r]), ax.set_xlabel("separability")
        ax.text(0.03, 0.95, note, transform=ax.transAxes, ha="left", va="top", fontsize=7,
                bbox=dict(fc="white", ec="#cccccc", lw=0.5, boxstyle="round,pad=0.25"))
        panel(ax, L)
    axes[0].set_ylabel("shuffled graphs (log)")
    fig.text(0.5, -0.06, "task separability = mean pairwise cosine distance between task centroids in NMF latent space (native = red line, 0.994)", ha="center", fontsize=7)
    save(fig, "fig05_separability")


# ----------------------------------------------------------------------------------------------
# Figure 6. Forest plot of π with Clopper–Pearson CIs, all runs
# ----------------------------------------------------------------------------------------------
def fig_forest():
    a = pd.read_csv(PS / "mc_tests.csv")
    b = pd.read_csv(PS / "confirm/mc_tests.csv")
    t = pd.concat([a[a.run.isin(["full-100-reanalysis", "full-1000"])], b[b.run.isin(["confirm-h1", "confirm-lesion"])]])
    t["holm_reject"] = t.native_valid.astype(str).eq("True") & (t.p_holm <= 0.05)
    t["relevant"] = t.holm_reject & (t.pi_ci_high <= 0.01)
    t = t[t.rung.isin(RUNGS)]
    sel = [("H1 response", ["full-100-reanalysis", "full-1000", "confirm-h1"]),
           ("NMF separability", ["full-100-reanalysis", "full-1000", "confirm-h1"]),
           ("lesion DDI", ["full-100-reanalysis", "full-1000", "confirm-lesion"]),
           ("latent DDI", ["full-100-reanalysis", "full-1000", "confirm-lesion"])]
    run_lab = {"full-100-reanalysis": "100 draws (seed 0)", "full-1000": "1,000 draws (seed 0)",
               "confirm-h1": "confirmatory (seed 20261213)", "confirm-lesion": "confirmatory (seed 20261213)"}
    run_mk = {"full-100-reanalysis": "o", "full-1000": "s", "confirm-h1": "D", "confirm-lesion": "D"}
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 3.3), sharey=True)
    floor = 3e-4
    for ax, (test, runs) in zip(axes, sel):
        y = 0
        yt, yl = [], []
        for r in RUNGS:
            for run in runs:
                row = t[(t.test == test) & (t.rung == r) & (t.run == run)]
                if row.empty:
                    continue
                row = row.iloc[0]
                pi, lo, hi = max(row.pi_hat, floor), max(row.pi_ci_low, floor), max(row.pi_ci_high, floor)
                col = RUNG_COLOR[r]
                ax.plot([lo, hi], [y, y], color=col, lw=1.4)
                ax.scatter(pi, y, marker=run_mk[run], s=22, color=col if row.holm_reject else "white", edgecolor=col, zorder=4, lw=1)
                y -= 1
            yt.append(y + len(runs) / 2 + 0.5), yl.append(RUNG_LABEL[r])
            y -= 0.8
        ax.set_xscale("log"), ax.set_xlim(floor * 0.8, 1.1)
        ax.axvspan(floor * 0.8, 0.01, color="#e5f5e0", zorder=0)
        for cut in (0.01, 0.0125, 0.0167):
            ax.axvline(cut, color="#999999", lw=0.5, ls=":")
        ax.set_title(test, fontsize=8.5)
        ax.set_xticks([1e-3, 1e-2, 1e-1, 1], ["0.1%", "1%", "10%", "100%"])
        ax.set_yticks(yt, yl)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker=m, ls="", color="k", mfc="white", label=l) for m, l in
         [("o", "100 draws, seed 0"), ("s", "1,000 draws, seed 0"), ("D", "confirmatory, seed 20261213")]]
    h += [Line2D([], [], marker="o", ls="", color="k", label="filled = Holm-significant")]
    fig.supxlabel("π = share of shuffled graphs scoring ≥ native (Clopper–Pearson 95% CI)", fontsize=8, y=-0.02)
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.11))
    fig.text(0.5, 1.0, "Green band: relevance region (upper CI ≤ 1%). Dotted lines: working Holm cut-offs 1%, 1.25%, 1.67%. π = 0 drawn at 0.03%.",
             ha="center", fontsize=7, color="#444444")
    save(fig, "fig06_forest")


# ----------------------------------------------------------------------------------------------
# Figure 7. Native lesion experiment (32 seeds)
# ----------------------------------------------------------------------------------------------
def native_specific(folder):
    d = pd.read_csv(DATA / folder / "deficits.csv")
    d = d[(d.rung == "standard") & d.valid]
    piv = d.pivot_table(index=["seed_idx", "experiment"], columns="lesion", values="deficit")
    out = pd.DataFrame({L: piv[L] - piv[L + "_ctrl"] for L in ("A", "B")}).unstack("experiment")
    return out


def fig_native():
    sp = native_specific("confirm-native32")
    cells = [("A", "vinegar"), ("A", "looming_threat"), ("B", "vinegar"), ("B", "looming_threat")]
    ddi = (sp[("A", "vinegar")] - sp[("A", "looming_threat")]) + (sp[("B", "looming_threat")] - sp[("B", "vinegar")])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1.6, 1, 1.1]))
    ax = axes[0]
    rng = np.random.default_rng(0)
    labs = ["A→vinegar", "A→looming", "B→vinegar", "B→looming"]
    cols = ["#9467bd", "#9467bd", "#2ca02c", "#2ca02c"]
    for i, c in enumerate(cells):
        v = sp[c].to_numpy()
        m = v.mean(); se = v.std(ddof=1) / np.sqrt(len(v)); tq = stats.t.ppf(0.975, len(v) - 1)
        ax.bar(i, m, color=cols[i], alpha=0.35, width=0.65)
        ax.errorbar(i, m, yerr=tq * se, color="k", capsize=3, lw=1)
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=5, color=cols[i], zorder=3)
        ax.text(i, max(m + tq * se, v.max()) + 0.8, f"{m:.2f}", ha="center", fontsize=7)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(4), labs, fontsize=7.5), ax.set_ylabel("control-subtracted deficit d′ (Hz)")
    ax.set_title("Specific deficits (32 seeds)", fontsize=8.5)
    panel(ax, "a")
    ax = axes[1]
    a_sel = sp[("A", "vinegar")] - sp[("A", "looming_threat")]
    b_sel = sp[("B", "looming_threat")] - sp[("B", "vinegar")]
    for i, (v, lab, col) in enumerate([(a_sel, "A selectivity", "#9467bd"), (b_sel, "B selectivity", "#2ca02c"), (ddi, "DDI", C["native"])]):
        v = v.to_numpy(); m = v.mean(); h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        ax.errorbar(i, m, yerr=h, fmt="o", color=col, capsize=3)
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=4, color=col, alpha=0.5)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(3), ["A sel.", "B sel.", "DDI"]), ax.set_ylabel("Hz")
    ax.set_title("DDI = A sel. + B sel.", fontsize=8.5)
    panel(ax, "b")
    ax = axes[2]
    obs = ddi.mean()
    rng2 = np.random.default_rng(1)
    flips = (rng2.choice([-1, 1], size=(10000, len(ddi))) * ddi.to_numpy()).mean(axis=1)
    ax.hist(flips, bins=50, color=C["grey"], alpha=0.8)
    ax.axvline(obs, color=C["native"], lw=1.6)
    ax.set_title("Sign-flip null", fontsize=8.5), ax.set_xlabel("mean DDI under H₀ (Hz)")
    ax.text(obs - 0.5, ax.get_ylim()[1] * 0.9, f"observed\n{obs:.1f} Hz\np ≈ 1e-4", color=C["native"], fontsize=7, va="top", ha="right")
    panel(ax, "c")
    fig.tight_layout()
    save(fig, "fig07_native_lesion")
    return sp


# ----------------------------------------------------------------------------------------------
# Figure 8. Lesion DDI vs shuffles and the hub effect at rung 5
# ----------------------------------------------------------------------------------------------
def fig_ddi_hub():
    old = pd.read_csv(DATA / "full-1000/ddi_readout.csv")
    new = pd.read_csv(DATA / "confirm-lesion/ddi_readout.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ax, r, L in zip(axes[:2], ["rung4_region_swap", "rung5_spatial_swap"], "ab"):
        for df, col, lab, nat in [(old, "#7f7f7f", "hub 1 (seed 0)", old[old.rung == "standard"].ddi.iloc[0]),
                                  (new, RUNG_COLOR[r], "hub 2 (seed 20261213)", new[new.rung == "standard"].ddi.iloc[0])]:
            x = df[(df.rung == r) & df.valid.astype(bool)].ddi.to_numpy()
            bins = np.linspace(-25, 35, 70)
            ax.hist(np.clip(x, -25, 35), bins=bins, histtype="stepfilled", alpha=0.45, color=col, label=f"{lab}: mean {x.mean():.1f}")
            ax.axvline(nat, color=col, lw=1.2, ls="--")
        ax.axvline(14.12, color=C["native"], lw=1.6, label="native, 32 seeds (14.1)")
        ax.set_yscale("log"), ax.set_title(f"Lesion DDI null, {RUNG_LABEL[r]}"), ax.set_xlabel("DDI of shuffled graph (Hz)")
        ax.legend(fontsize=6, loc="upper left")
        panel(ax, L)
    axes[0].set_ylabel("graphs (log)")
    ax = axes[2]
    for folder, col, lab in [("full-1000", "#7f7f7f", "hub 1"), ("confirm-lesion", C["rung5"], "hub 2")]:
        d = pd.read_csv(DATA / folder / "deficits.csv")
        d = d[d.valid & (d.rung == "rung5_spatial_swap") & (d.experiment == "vinegar") & (d.lesion == "A")]
        g = d.groupby("draw_id").deficit.mean()
        ax.hist(np.clip(g, -25, 10), bins=np.linspace(-25, 10, 60), histtype="stepfilled", alpha=0.45, color=col,
                label=f"{lab}: mean {g.mean():+.2f}, {100*(g<0).mean():.0f}% < 0")
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yscale("log"), ax.set_title("Lesion A → vinegar, rung 5"), ax.set_xlabel("raw deficit per graph (Hz)")
    ax.legend(fontsize=6, loc="upper left")
    panel(ax, "c")
    fig.tight_layout()
    save(fig, "fig08_ddi_hub")


# ----------------------------------------------------------------------------------------------
# Figure 9. Power: Holm power vs draws, sign-flip power vs seeds
# ----------------------------------------------------------------------------------------------
def holm_power(pis, B, sims=4000, rng=np.random.default_rng(5)):
    """P(Holm rejects each rung) when rungs 1-2 always give p = 1 and rung r has exceedance rate pi_r."""
    names = list(pis)
    k = np.stack([rng.binomial(B, pis[n], sims) for n in names], axis=1)
    p = np.concatenate([np.ones((sims, 2)), (1 + k) / (B + 1)], axis=1)
    order = np.argsort(p, axis=1)
    ps = np.take_along_axis(p, order, axis=1)
    m = p.shape[1]
    adj = np.maximum.accumulate(np.minimum(1, ps * (m - np.arange(m))), axis=1)
    rej_sorted = adj <= 0.05
    rej = np.zeros_like(rej_sorted)
    np.put_along_axis(rej, order, rej_sorted, axis=1)
    return {n: rej[:, 2 + i].mean() for i, n in enumerate(names)}


def fig_power():
    t = pd.read_csv(PS / "confirm/mc_tests.csv")
    pis = {}
    for test, run in [("H1 response", "confirm-h1"), ("NMF separability", "confirm-h1"), ("lesion DDI", "confirm-lesion")]:
        pis[test] = {r: t[(t.run == run) & (t.test == test) & (t.rung == r)].pi_hat.iloc[0] for r in RUNGS}
    Bs = np.array([19, 50, 100, 200, 500, 1000, 2000, 5000, 10000])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    ax = axes[0]
    sty = {"H1 response": "-", "NMF separability": "--", "lesion DDI": ":"}
    for test, rr in [("H1 response", RUNGS[1]), ("H1 response", RUNGS[2]), ("NMF separability", RUNGS[0]),
                     ("lesion DDI", RUNGS[1]), ("lesion DDI", RUNGS[2])]:
        pw = [holm_power(pis[test], int(B))[rr] for B in Bs]
        ax.plot(Bs, pw, sty[test], marker="o", ms=2.5, color=RUNG_COLOR[rr],
                label=f"{test.replace(' response','').replace('NMF ','')}, {RUNG_LABEL[rr]} (π̂ {100*pis[test][rr]:.2g}%)")
    ax.set_xscale("log"), ax.set_ylim(-0.03, 1.03), ax.set_xlabel("draws per rung (B)"), ax.set_ylabel("Holm power")
    ax.set_title("Holm power at confirmatory π̂", fontsize=8.5); ax.legend(fontsize=5.6, loc="center right")
    panel(ax, "a")
    ax = axes[1]
    for pi, col in [(0.0, C["rung5"]), (0.005, "#2b8cbe"), (0.009, "#7bccc4"), (0.0125, C["rung4"]), (0.02, C["native"])]:
        k_crit = np.floor(0.0125 * (Bs + 1) - 1)
        pw = np.where(k_crit >= 0, stats.binom.cdf(k_crit, Bs, pi), 0.0)
        ax.plot(Bs, pw, marker="o", ms=2.5, color=col, label=f"π = {100*pi:.3g}%")
    ax.set_xscale("log"), ax.set_ylim(-0.03, 1.03), ax.set_xlabel("draws per rung (B)"), ax.set_ylabel("P(p ≤ 1.25%)")
    ax.set_title("More draws help only if π < cut-off", fontsize=8.5); ax.legend(fontsize=6)
    panel(ax, "b")
    ax = axes[2]
    q = pd.read_csv(PS / "seed_power.csv")
    q = q[(q.space == "readout_hz") & (q.statistic == "ddi")]
    ax.plot(q.n_seeds, q.power_bootstrap, "o-", ms=3, color=C["native"], label="power (12-seed effect size)")
    ax.axvspan(1.5, 4.5, color="#f0f0f0")
    ax.text(3, 0.5, "n ≤ 4:\nsmallest\npossible p\n≥ 0.0625", ha="center", fontsize=6.5)
    ax.set_ylim(-0.03, 1.05), ax.set_xlabel("native seeds"), ax.set_ylabel("sign-flip power")
    ax.set_title("Native DDI: power vs seeds", fontsize=8.5); ax.legend(fontsize=6, loc="lower right")
    panel(ax, "c")
    fig.tight_layout()
    save(fig, "fig09_power")


# ----------------------------------------------------------------------------------------------
# Figure 10. Calibration and variance decomposition
# ----------------------------------------------------------------------------------------------
def fig_calibration():
    r = json.load(open(DATA / "confirm-h1/report.json"))
    cal = r["calibration"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1.6, 1]))
    ax = axes[0]
    names = list(cal)
    w = 0.16
    for i, n in enumerate(names):
        counts = np.asarray(cal[n]["rank_counts"])
        ax.bar(np.arange(5) + (i - 2) * w, counts, width=w, color=[C["rung1"], C["rung2"], C["rung3"], C["rung4"], C["rung5"]][i],
               label=f"{RUNG_LABEL[n]}: FPR {100*cal[n]['rejection_rate']:.1f}%, unif. p {cal[n]['uniformity_p']:.2f}")
    ax.axhline(100, color="k", lw=0.6, ls="--")
    ax.set_xticks(range(5), ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"]), ax.set_xlabel("rank of the null graph among its 19 draws")
    ax.set_ylabel("graphs (of 500)"), ax.set_title("Known-null calibration (500 graphs)", fontsize=8.5)
    ax.legend(fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    panel(ax, "a")
    ax = axes[1]
    v = r["variance"]
    rows = RUNGS
    comp = ["within_draw_seed_variance", "between_draw_wiring_variance", "between_experiment_variance"]
    lab = ["seed (within graph)", "wiring (between graphs)", "task (between experiments)"]
    cols = ["#bdbdbd", "#3182bd", "#fdae6b"]
    left = np.zeros(len(rows))
    for c, l, col in zip(comp, lab, cols):
        vals = np.array([v[rr][c] / v[rr]["total_variance"] for rr in rows])
        ax.barh(range(len(rows)), vals, left=left, color=col, label=l)
        left += vals
    ax.set_yticks(range(len(rows)), [RUNG_LABEL[x] for x in rows]), ax.set_xlabel("share of variance")
    ax.set_title("Variance of responses (run A)", fontsize=8.5); ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    panel(ax, "b")
    fig.tight_layout()
    save(fig, "fig10_calibration_variance")


# ----------------------------------------------------------------------------------------------
# Figure 11. Appendix: simulated vs recorded γ KC
# ----------------------------------------------------------------------------------------------
def fig_appendix():
    a = json.load(open(DATA / "confirm-h1/report.json"))["appendix"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    t = np.asarray(a["time_s"])
    ax = axes[0]
    ax.plot(t, a["model_trace"], color=C["rl"], marker="o", ms=2.5)
    ax.axvline(0, color="k", lw=0.5, ls=":"), ax.set_xlabel("time from odor onset (s)"), ax.set_ylabel("model γ KC (filtered Hz)")
    ax.set_title("Model trace"); panel(ax, "a")
    ax = axes[1]
    ax.plot(t, a["fly_trace"], color=C["native"], marker="o", ms=2.5)
    ax.axvline(0, color="k", lw=0.5, ls=":"), ax.set_xlabel("time from odor onset (s)"), ax.set_ylabel("fly γ KC (ΔF/F)")
    ax.set_title("Recorded (Aragon et al. 2022)"); panel(ax, "b")
    ax = axes[2]
    rng = np.random.default_rng(2)
    ax.scatter(rng.uniform(-0.1, 0.1, len(a["model_scores"])), a["model_scores"], s=10, color=C["rl"], label="model (12)")
    ax.scatter(1 + rng.uniform(-0.05, 0.05, 3), a["fly_scores"], s=18, color=C["native"], label="flies (3)")
    ax.set_xticks([0, 1], ["model", "flies"]), ax.set_ylabel("shape score")
    ax.set_title(f"Scores: Wasserstein perm. p = {a['permutation_p']:.3f}", fontsize=8)
    panel(ax, "c")
    fig.tight_layout()
    save(fig, "fig11_appendix")


# ----------------------------------------------------------------------------------------------
# Figure 12. Summary map: which structure explains which property
# ----------------------------------------------------------------------------------------------
def fig_summary():
    tests = ["H1 response", "NMF separability", "Lesion DDI", "Native DDI"]
    # 2 = significant & relevant, 1 = significant not relevant / borderline, 0 = null, -1 = not applicable
    m = np.array([[0, 1, 2], [2, 0, 0], [0, 1, 0]])
    txt = [["14.9%", "1.9%", "0/5000"], ["0.10%", "1.9%", "10.9%"], ["16.1%", "1.1%", "5.8%*"]]
    fig, ax = plt.subplots(figsize=(4.8, 2.0))
    cmap = matplotlib.colors.ListedColormap(["#f0f0f0", "#fee391", "#41ab5d"])
    ax.imshow(m, cmap=cmap, vmin=0, vmax=2, aspect="auto")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=8)
    ax.set_xticks(range(3), ["Rung 3\n(degree)", "Rung 4\n(region)", "Rung 5\n(spatial)"])
    ax.set_yticks(range(3), tests[:3]), ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Confirmatory π (share of shuffles ≥ native)", fontsize=8.5)
    ax.text(2.7, 1, "green: Holm-significant\n& relevant\nyellow: borderline\n(π ≈ 1–2%)\ngrey: shuffles\nreproduce it\n\n*hub-dependent", fontsize=6.5, va="center")
    save(fig, "fig12_summary")


def copy_rl():
    files = {"vs-shuffle/rl_vs_shuffle_ladder.png": "rl_vs_shuffle_ladder.png",
             "vs-shuffle/rl_vs_shuffle_untrained.png": "rl_vs_shuffle_untrained.png",
             "pilot-v2/rl_base_learning.png": "rl_pilot_learning.png",
             "pilot-v2/rl_base_test_bars.png": "rl_pilot_test_bars.png",
             "rl_base_test_retention.png": "rl_v1_test_retention.png",
             "rl_base_gains.png": "rl_v1_gains.png",
             "vs-shuffle/rl_vs_shuffle_scale.png": "rl_vs_shuffle_scale.png"}
    for src, dst in files.items():
        if (RLD / src).exists():
            shutil.copy(RLD / src, OUT / "rl" / dst)
            print("copied", dst)


if __name__ == "__main__":
    fig_pipeline(); fig_rungs(); fig_hub_schematic(); fig_h1(); fig_sep(); fig_forest()
    fig_native(); fig_ddi_hub(); fig_power(); fig_calibration(); fig_appendix(); fig_summary(); copy_rl()
# ----------------------------------------------------------------------------------------------
# Appendix figures: simulation versus published experimental data
# ----------------------------------------------------------------------------------------------
LIT = [  # (pathway, comparison, verdict) -- verdicts from Appendix E
    ("Structure", "KC, ORN, PN, LPLC2/LC4, DN transmitters (ACh, +)", "agrees"),
    ("Structure", "MBON transmitters vs immunostaining (6 types)", "agrees"),
    ("Structure", "Glutamate and GABA treated as inhibitory", "partial"),
    ("Structure", "DPM transmitter (model: dopamine, +)", "disagrees"),
    ("Structure", "Dopamine/serotonin as fast excitation", "n/c"),
    ("Regime", "Driven ORN rate (77 Hz) vs odor-evoked ORNs", "agrees"),
    ("Regime", "Spontaneous KC and PN rates", "disagrees"),
    ("Regime", "APL / DPM pinned at the rate ceiling", "disagrees"),
    ("Looming", "LPLC2 + LC4 carry the GF's visual drive", "agrees"),
    ("Looming", "LPLC2 activation excites the GF", "partial"),
    ("Looming", "GF output pattern (spikes per loom)", "disagrees"),
    ("Looming", "LC4 drive to DNp02 / DNp04", "partial"),
    ("Looming", "GF loss vs escape behaviour", "n/c"),
    ("Olfaction", "Vinegar input glomeruli (DM1, VA2)", "partial"),
    ("Olfaction", "Direct KC→MBON synapses are excitatory", "agrees"),
    ("Olfaction", "KC silencing on mean MBON response", "disagrees"),
    ("Olfaction", "KC response sparseness", "disagrees"),
    ("Olfaction", "MBON11 odor response (Hige 2015)", "disagrees"),
    ("Olfaction", "gamma-KC odor time course", "disagrees"),
    ("Olfaction", "CO2 labelled line (V glomerulus)", "agrees"),
    ("Olfaction", "DANs weakly drive MBONs (modulatory)", "agrees"),
    ("Olfaction", "Innate attraction is MB-independent", "n/c"),
    ("Social", "LC10a drives the AOTU relay", "agrees"),
    ("Social", "LC10a (+P1) drives steering output", "disagrees"),
    ("Social", "pIP10 drives song premotor cells", "agrees"),
    ("Locomotion", "MDN drives backward-walking circuit", "partial"),
    ("Benchmark", "Whole-brain LIF validation (Shiu 2024)", "n/c"),
]
AOUT = ROOT / "report/analysis/out" if (ROOT / "report/analysis/out").exists() \
    else ROOT / "Connectome-male-cns/report/analysis/out"
VCOL = {"agrees": "#41ab5d", "partial": "#fec44f", "disagrees": "#de2d26", "n/c": "#d9d9d9"}
VLAB = {"agrees": "agrees", "partial": "partially agrees", "disagrees": "disagrees", "n/c": "not comparable / caveat"}


def fig_literature_scorecard():
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    n = len(LIT)
    for i, (path, comp, v) in enumerate(LIT):
        y = n - 1 - i
        ax.add_patch(FancyBboxPatch((0.0, y - 0.38), 1.0, 0.76, boxstyle="round,pad=0.0,rounding_size=0.08",
                                    fc=VCOL[v], ec="white", lw=0.5, transform=ax.transData))
        ax.text(1.15, y, comp, va="center", fontsize=7.5)
        ax.text(-0.15, y, path, va="center", ha="right", fontsize=7.5, color="#555555")
    ax.set_xlim(-1.6, 7.5), ax.set_ylim(-0.8, n - 0.2), ax.axis("off")
    counts = {k: sum(1 for *_, v in LIT if v == k) for k in VCOL}
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc=VCOL[k], label=f"{VLAB[k]} ({counts[k]})") for k in VCOL], loc="upper center",
              fontsize=7, ncol=4, bbox_to_anchor=(0.5, 0.0))
    ax.set_title("Simulated MaleCNS vs published experiments: agreement per comparison", fontsize=9)
    save(fig, "figA1_literature_scorecard")


def fig_literature_quant():
    real_csv = (ROOT / "data/aragon_gamma_2p.csv") if (ROOT / "data/aragon_gamma_2p.csv").exists() \
        else ROOT / "Connectome-male-cns/data/aragon_gamma_2p.csv"
    app = json.load(open(DATA / "confirm-h1/report.json"))["appendix"]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.2))
    axes = [axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]]
    # a. GF / DNp01 output per looming trial
    ax = axes[0]
    sim_spikes = float(pd.read_csv(AOUT / "sim_summary.csv").query("task == 'looming_threat'")["GF extra spikes per neuron"].mean())
    ax.bar([0], [sim_spikes], color=C["rl"], width=0.6)
    ax.bar([1], [2], color="#bdbdbd", width=0.6)
    ax.bar([1], [1], color=C["native"], width=0.6)
    ax.text(0, sim_spikes + 0.3, f"≈{sim_spikes:.0f}", ha="center", fontsize=7)
    ax.text(1, 2.3, "1–2 in 10/33 flies;\n0 in 23/33", ha="center", fontsize=6.5)
    ax.set_xticks([0, 1], ["model\n(DNp01)", "flies\n(GF)"]), ax.set_ylabel("extra spikes per looming trial")
    ax.set_title("GF output per loom", fontsize=8.5)
    panel(ax, "a")
    # b. lesion effects, % change of the readout
    ax = axes[1]
    labels = ["LPLC2+LC4\nsilenced\n→ GF/DNp01", "KCs silenced\n→ MBON"]
    sim = [-100.0, 44.1]
    ax.bar(np.arange(2) - 0.18, sim, width=0.34, color=C["rl"], label="model (32 seeds)")
    ax.bar([-0.18 + 0.36], [-98.5], width=0.34, color="#bdbdbd", hatch="//", edgecolor="#777777",
           label="published proxy")
    ax.bar([1.18], [-50], width=0.34, color="#bdbdbd", hatch="//", edgecolor="#777777")
    ax.annotate("", xy=(1.18, -75), xytext=(1.18, -50), arrowprops=dict(arrowstyle="->", color="#555555"))
    ax.text(0.18, -108, "98.5% of GF optic-\nlobe input synapses", ha="center", va="top", fontsize=5.8)
    ax.text(1.18, -82, "> 50% loss of\nKC-evoked MBON\nresponse (VAChT\nRNAi)", ha="center", va="top", fontsize=5.8)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(2), labels, fontsize=6.8), ax.set_ylabel("change of readout (%)")
    ax.set_ylim(-140, 70), ax.legend(fontsize=6, loc="upper left")
    ax.set_title("Lesion effects: sign check", fontsize=8.5)
    panel(ax, "b")
    # c. gamma-KC odor-onset time course, normalised
    ax = axes[2]
    real = pd.read_csv(real_csv)
    t = np.asarray(app["time_s"]); m = np.asarray(app["model_trace"])
    norm = lambda y, tt: (y - y[tt < 0].mean()) / (np.max(np.abs(y - y[tt < 0].mean())) or 1)
    for fly, g in real.groupby("cell_id"):
        g = g.sort_values("time_s")
        ax.plot(g.time_s, norm(g.dff.to_numpy(), g.time_s.to_numpy()), color=C["native"], alpha=0.35, lw=0.9)
    mean = real.groupby("time_s").dff.mean()
    ax.plot(mean.index, norm(mean.to_numpy(), mean.index.to_numpy()), color=C["native"], lw=1.8, label="flies (mean, 3)")
    ax.plot(t, norm(m, t), color=C["rl"], lw=1.8, label="model")
    ax.axvline(0, color="k", lw=0.5, ls=":")
    ax.set_xlabel("time from odor onset (s)"), ax.set_ylabel("baseline-subtracted, max-normalised")
    ax.set_title("γKC vinegar onset (Aragon 2022)", fontsize=8.5), ax.legend(fontsize=6)
    panel(ax, "c")
    # d. KC response sparseness
    ax = axes[3]
    sm = pd.read_csv(AOUT / "sim_summary.csv").query("task == 'vinegar' and condition == 'intact'")
    vals = [sm["gammaKC responding (dHz>2)"].mean(), sm["gammaKC any extra spike"].mean(), 0.06, 1 / 15]
    errs = [np.nan, np.nan, 0.05, np.nan]
    cols = [C["rl"], C["rl"], C["native"], C["native"]]
    labs = ["model γKC\nΔ>2 Hz", "model γKC\nany extra spike", "flies, all KCs\n(6 ± 5%)", "flies, γKCs\nspiking (1/15)"]
    ax.bar(range(4), [100 * v for v in vals], yerr=[100 * e for e in errs], color=cols, capsize=3, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, 100 * v + 2, f"{100*v:.0f}%", ha="center", fontsize=7)
    ax.set_xticks(range(4), labs, fontsize=6.3), ax.set_ylabel("% of Kenyon cells responding")
    ax.set_title("KC sparseness (Turner 2008)", fontsize=8.5)
    panel(ax, "d")
    fig.tight_layout()
    save(fig, "figA2_literature_quant")


if __name__ == "__main__":
    fig_literature_scorecard(); fig_literature_quant()


# ----------------------------------------------------------------------------------------------
# Appendix figures from the local real-vs-simulated checks (report/analysis/out)
# ----------------------------------------------------------------------------------------------


def _ci(x):
    x = np.asarray(x, float)
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def fig_mb_mechanism():
    s = pd.read_csv(AOUT / "sim_summary.csv"); s = s[s.task == "vinegar"]
    m = pd.read_csv(AOUT / "mech_summary.csv")
    conds = [("intact", s, "intact", "#7f7f7f"),
             ("lesion A\n(all γKC outputs)", s, "A: all gamma-KC outputs", C["native"]),
             ("matched\ncontrol", s, "A_ctrl: matched control", "#bdbdbd"),
             ("cut KC→MBON\nsynapses only", s, "KC->MBON synapses only", "#2b8cbe"),
             ("cut all other\nKC outputs", s, "all other KC outputs", "#fdae6b"),
             ("lesion A,\nno MBON→MBON", m, "A, no MBON->MBON", "#9e9ac8"),
             ("intact,\nDPM inhibitory", m, "intact, DPM inhibitory", "#a1d99b"),
             ("lesion A,\nDPM inhibitory", m, "A, DPM inhibitory", C["rung5"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.5, 1]))
    ax = axes[0]
    for i, (lab, df, key, col) in enumerate(conds):
        mu, h = _ci(df[df.condition == key]["dHz:MBON"])
        ax.bar(i, mu, color=col, width=0.7); ax.errorbar(i, mu, yerr=h, color="k", capsize=2, lw=0.8)
        ax.text(i, mu + h + 0.4, f"{mu:.1f}", ha="center", fontsize=6.3)
    ax.set_xticks(range(len(conds)), [c[0].replace("\n", " ") for c in conds], fontsize=6.2, rotation=35, ha="right")
    ax.set_ylabel("MBON vinegar response, ΔHz (97 cells)")
    ax.set_title("What drives the MBON increase after γKC lesion?", fontsize=8.5)
    panel(ax, "a")
    ax = axes[1]
    per = pd.concat([pd.read_csv(AOUT / "sim_mbon_types.csv"), pd.read_csv(AOUT / "mech_mbon_types.csv")])
    types = ["MBON01", "MBON30", "MBON22", "MBON09", "MBON05", "MBON11", "MBON32"]
    tx = pd.read_csv(AOUT / "audit_mbon_types.csv").set_index("type").transmitter
    show = [("intact", "#7f7f7f"), ("A: all gamma-KC outputs", C["native"]), ("A, DPM inhibitory", C["rung5"])]
    w = 0.26
    for j, (key, col) in enumerate(show):
        vals = [per[(per.condition == key) & (per.type == t)].dHz.mean() for t in types]
        ax.barh(np.arange(len(types)) + (j - 1) * w, vals, height=w, color=col,
                label={"intact": "intact", "A: all gamma-KC outputs": "lesion A", "A, DPM inhibitory": "lesion A, DPM inhib."}[key])
    ax.set_yticks(range(len(types)), [f"{t} ({tx[t][:4]})" for t in types], fontsize=6.5)
    ax.invert_yaxis(); ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("ΔHz"); ax.set_title("Per MBON type", fontsize=8.5); ax.legend(fontsize=6, loc="lower right")
    panel(ax, "b")
    fig.tight_layout()
    save(fig, "figA3_mb_mechanism")


def fig_regime_and_relay():
    b = pd.read_csv(AOUT / "baseline_rates.csv").set_index("superclass")
    groups = [("ALL", "whole brain"), ("group: ORN DM1/VA2/vinegar", "vinegar ORNs"), ("group: gamma KC", "γ Kenyon cells"), ("group: MBON", "MBONs"),
              ("group: PPL1", "PPL1 DANs"), ("group: PAM", "PAM DANs"), ("group: APL", "APL"), ("group: DPM", "DPM"),
              ("group: V-glomerulus PN", "V-glom. PNs"), ("group: LPLC2", "LPLC2"), ("group: LC10a", "LC10a"),
              ("group: DNp01 (giant fibre)", "DNp01 (GF)")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1, 1.15]))
    ax = axes[0]
    y = np.arange(len(groups))
    mean = [b.loc[g, "mean_Hz"] for g, _ in groups]; med = [b.loc[g, "median_Hz"] for g, _ in groups]
    ax.barh(y, mean, color=[C["native"] if v > 100 else "#9ecae1" for v in mean], height=0.6, label="mean")
    ax.scatter(med, y, color="k", s=10, zorder=3, label="median")
    ax.axvline(400, color="k", ls=":", lw=0.8); ax.text(400, -0.9, "rate ceiling", fontsize=6, ha="right")
    for yy, (g, lab) in zip(y, groups):
        if g in LIT_RATE:
            lo, hi = LIT_RATE[g]
            ax.plot([max(lo, 0.02), hi], [yy - 0.42, yy - 0.42], color=C["rung5"], lw=3, solid_capstyle="butt")
    ax.set_xscale("symlog", linthresh=1); ax.set_xlim(0, 600)
    ax.set_yticks(y, [lab for _, lab in groups], fontsize=6.8); ax.invert_yaxis()
    ax.set_xlabel("spontaneous rate (Hz, blank trials)")
    ax.set_title("Firing regime (green: published range)", fontsize=8.5); ax.legend(fontsize=6, loc="lower right")
    panel(ax, "a")
    ax = axes[1]
    rel = pd.read_csv(AOUT / "sim_courtship_relay.csv").groupby("type").dHz.mean()
    dna = pd.read_csv(AOUT / "mech_dna02_inputs.csv").groupby("type").mean(numeric_only=True)
    items = [("LC10a", rel.get("LC10a"), "#2ca02c", "driven input"),
             ("TuTuA_2", rel.get("TuTuA_2"), "#2ca02c", "LC10a target"),
             ("AOTU014", rel.get("AOTU014"), "#2ca02c", "LC10a target"),
             ("AOTU041", rel.get("AOTU041"), "#2ca02c", "LC10a target")]
    dna = dna.loc[dna.signed_synapses_to_DNa02.abs().sort_values(ascending=False).index[:10]].sort_values("signed_synapses_to_DNa02")
    for t, r in dna.iterrows():
        items.append((t, r.dHz, C["native"] if r.signed_synapses_to_DNa02 < 0 else "#2b8cbe",
                      f"{'inhib.' if r.signed_synapses_to_DNa02 < 0 else 'excit.'} → DNa02 ({abs(r.signed_synapses_to_DNa02):.0f})"))
    items.append(("DNa02", rel.get("DNa02"), "k", "readout"))
    items = [i for i in items if i[1] is not None]
    yy = np.arange(len(items))
    ax.barh(yy, [i[1] for i in items], color=[i[2] for i in items], height=0.65)
    ax.set_yticks(yy, [f"{i[0]}  [{i[3]}]" for i in items], fontsize=5.6); ax.invert_yaxis()
    ax.set_xscale("symlog", linthresh=1); ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("courtship-drive response, ΔHz"); ax.set_title("Where the LC10a signal stops", fontsize=8.5)
    panel(ax, "b")
    fig.tight_layout()
    save(fig, "figA4_regime_relay")


LIT_RATE = {"group: ORN DM1/VA2/vinegar": (1.0, 30.0), "group: gamma KC": (0.0, 0.5), "group: V-glomerulus PN": (0.4, 8.8)}  # Turner 2008: KC 0.1 +/- 0.4 Hz, PN 4.6 +/- 4.2 Hz

if __name__ == "__main__":
    fig_mb_mechanism(); fig_regime_and_relay()
