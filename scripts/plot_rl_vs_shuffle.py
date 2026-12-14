"""Figures for scripts/rl_vs_shuffle.py (needs matplotlib).

    python3 scripts/plot_rl_vs_shuffle.py --run outputs/rl_base/rl_vs_shuffle --out docs/rl-base/vs-shuffle
"""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
import matplotlib.colors
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_rl_base import BASE, MEAN, MUTED, NAMES, TEXT, _style  # noqa: E402
import rl_vs_shuffle as rvs  # noqa: E402

RANDOM, RANDOM_FILL = "#00b894", "#c9efe6"
LADDER = ("H1", "P", "looming_threat", "vinegar", "female_fly")
RUNG_NAMES = {"rung3_degree_strength_swap": "Rung 3", "rung4_region_swap": "Rung 4", "rung5_spatial_swap": "Rung 5"}
METRIC_NAMES = {"H1": "H1 score (Hz)\nmean of looming and vinegar", "P": "Task performance P\n(1 = all three on target)",
                "looming_threat": "Looming response (Hz)", "vinegar": "Vinegar response (Hz)",
                "female_fly": "Female fly response (Hz)"}


def _ratio_label(v, _=None):
    inv = 1 / v if v > 0 else 0
    return f"1/{inv:.0f}×" if 0 < v < 0.5 and abs(inv - round(inv)) < 1e-6 else f"{v:g}×"


def _mean_ci(x):
    lo, hi = rvs.boot_ci(np.asarray(x, dtype=np.float64))
    return float(np.mean(x)), lo, hi


def _boxes(ax, data, positions):
    box = ax.boxplot(data, positions=positions, widths=0.55, whis=(2.5, 97.5), showfliers=False, patch_artist=True,
                     medianprops={"color": RANDOM, "linewidth": 2}, whiskerprops={"color": RANDOM},
                     capprops={"color": RANDOM}, boxprops={"facecolor": RANDOM_FILL, "edgecolor": RANDOM})
    return box


def _point(ax, x, est, color, label):
    m, lo, hi = est
    ax.errorbar([x], [m], yerr=[[m - lo], [hi - m]], fmt="o", color=color, ms=8, capsize=4, lw=2, label=label,
                zorder=4)


def ladder(run: Path, out: Path, primary: str, report: dict):
    """Per metric: shuffle distributions per rung, then native and RL (mean and 95% CI over seeds)."""
    sh = pd.read_csv(run / "shuffle_values.csv.gz")
    sh = sh[sh.valid & sh.rung.isin(RUNG_NAMES)]
    per_seed = pd.read_csv(run / "per_seed.csv")
    rn = pd.read_csv(run / "random_vs_native.csv").set_index(["metric", "rung"])
    anchors = report["anchors_hz"]
    fig, axes = plt.subplots(1, len(LADDER), figsize=(18, 4.9))
    rungs = list(RUNG_NAMES)
    for ax, m in zip(axes, LADDER):
        _boxes(ax, [sh.loc[sh.rung == r, m].to_numpy() for r in rungs], range(len(rungs)))
        _point(ax, 3, _mean_ci(per_seed.loc[per_seed.model == "native", m]), BASE, "Native")
        _point(ax, 4, _mean_ci(per_seed.loc[per_seed.model == primary, m]), MEAN, f"RL ({primary})")
        if m in ("looming_threat", "vinegar"):
            ax.axhspan(anchors[m], max(1.5 * anchors[m], anchors[m] + 1), color=MEAN, alpha=0.08, lw=0)
        elif m == "female_fly":
            ax.axhspan(3, 10, color=MEAN, alpha=0.08, lw=0)
        elif m == "P":
            ax.axhline(1, color=MUTED, lw=0.8, ls=":")
        lo, hi = ax.get_ylim()
        for i, r in enumerate(rungs):
            row = rn.loc[(m, r)]
            star = " *" if row.reject is True or str(row.reject) == "True" else ""
            ax.text(i, hi, f"{100 * (1 - row.pi):.1f}%{star}", ha="center", va="bottom", fontsize=8, color=MUTED)
        ax.set_ylim(lo, hi)
        ax.set_xticks(range(5), ["Rung 3\nshuffles", "Rung 4\nshuffles", "Rung 5\nshuffles", "Native", "RL"])
        _style(ax)
        ax.set_title(METRIC_NAMES[m], loc="left", fontsize=10, color=TEXT, pad=18)
    fig.suptitle("Random < native < RL?  Shuffles: 5,000 draws per rung (box 25–75%, whiskers 2.5–97.5%); native and "
                 "RL: mean and 95% CI over 32 seeds; shaded = RL target band.\n% above each box = share of that rung's "
                 "shuffles below native (main-experiment rank test); * = Holm-significant",
                 x=0.01, ha="left", fontsize=9.5, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "rl_vs_shuffle_ladder.png", dpi=170)
    plt.close(fig)


def untrained(run: Path, out: Path, primary: str):
    """Untrained tasks: response kept vs native for shuffles (per rung), native and RL."""
    graphs = pd.read_csv(run / "graphs.csv")
    files = sorted(run.glob("shuffles_*.csv"))
    sh = pd.concat([pd.read_csv(f) for f in files]) if files else pd.DataFrame(columns=["rung", "task"])
    fig, axes = plt.subplots(1, len(rvs.UNTRAINED), figsize=(15, 4.4), sharey=False)
    rungs = list(RUNG_NAMES)
    for ax, task in zip(axes, rvs.UNTRAINED):
        nat = graphs[(graphs.model == "native") & (graphs.task == task)].set_index("seed_idx").delta_hz
        base = nat.mean()
        floor = 1 / 64
        data = []
        for r in rungs:
            g = sh[(sh.rung == r) & (sh.task == task)]
            per_draw = g.groupby("draw_id").agg(hz=("delta_hz", "mean"), ok=("passed", "all"))
            data.append(np.maximum((per_draw.hz[per_draw.ok] / base).to_numpy(), floor) if base else np.array([]))
        _boxes(ax, data, range(len(rungs)))
        _point(ax, 3, tuple(np.maximum((1.0, *rvs.boot_ci(nat.to_numpy() / base)), floor)), BASE, "Native")
        mod = graphs[(graphs.model == primary) & (graphs.task == task)].set_index("seed_idx").delta_hz.reindex(nat.index)
        pair = np.c_[mod.to_numpy(), nat.to_numpy()]
        lo, hi = rvs.boot_ci(pair, fn=lambda v: v[:, 0].mean() / v[:, 1].mean())
        _point(ax, 4, tuple(np.maximum((float(mod.mean() / base), lo, hi), floor)), MEAN, f"RL ({primary})")
        ax.set_yscale("log", base=2)
        lo, hi = ax.get_ylim()
        if hi / lo < 4:  # narrow range: linear-looking ticks instead of a lone 1x
            ax.set_yticks([v for v in np.round(np.arange(0.2, 4.0, 0.2), 1) if lo <= v <= hi])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_ratio_label))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.axhspan(0.8, 1.25, color=BASE, alpha=0.15, lw=0)
        ax.axhline(1, color=MUTED, lw=0.8)
        ax.set_xticks(range(5), ["Rung 3\nshuffles", "Rung 4\nshuffles", "Rung 5\nshuffles", "Native", "RL"])
        _style(ax)
        ax.set_title(f"{NAMES[task]}\n(native {base:.1f} Hz)", loc="left", fontsize=10, color=TEXT)
    axes[0].set_ylabel("Response ÷ native (log scale)", color=MUTED)
    fig.suptitle("Untrained tasks: response vs native, in either direction. Shuffles: draws 0–99 per rung (box 25–75%, "
                 "whiskers 2.5–97.5%); native and RL: 95% CI over 32 seeds.\nGrey band = 0.8–1.25× native; ratios at or "
                 "below 1/64 (including negative responses) are drawn at 1/64", x=0.01, ha="left", fontsize=9.5,
                 color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "rl_vs_shuffle_untrained.png", dpi=170)
    plt.close(fig)


TASK_COLORS = {"looming_threat": "#257de0", "vinegar": "#f47230", "female_fly": "#00b894", "overall": TEXT}
SCALE_NAMES = {"rung1_full_shuffle": "Rung 1\nfull", "rung2_sign_shuffle": "Rung 2\nsign", "rung3_degree_strength_swap":
               "Rung 3\ndegree", "rung4_region_swap": "Rung 4\nregion", "rung5_spatial_swap": "Rung 5\nspatial",
               "native": "Native", "random_weights": "Random\nweights"}


def scale(run: Path, out: Path, primary: str):
    """Every condition on one scale: share of the target reached per task and overall (E)."""
    sc = pd.read_csv(run / "efficiency_scale.csv")
    conds = [c for c in [*rvs.RUNGS, "native", "random_weights", primary] if c in set(sc.condition)]
    names = [SCALE_NAMES.get(c, "RL") for c in conds]
    tasks = [*rvs.TRAINED, "overall"]
    fig, (ax, tab) = plt.subplots(1, 2, figsize=(17, 5.6), gridspec_kw={"width_ratios": [1.65, 1]})
    for j, task in enumerate(tasks):
        rows = sc[sc.task == task].set_index("condition").loc[conds]
        x = np.arange(len(conds)) + (j - 1.5) * 0.17
        y, lo, hi = 100 * rows.center.to_numpy(), 100 * rows.lo.to_numpy(), 100 * rows.hi.to_numpy()
        big = task == "overall"
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="D" if big else "o", ms=8 if big else 6, lw=1.6 if big else 1.1,
                    capsize=2.5, color=TASK_COLORS[task], label="Overall (mean of the 3)" if big else NAMES[task],
                    zorder=4 if big else 3)
        if big:
            ax.plot(x, y, color=TEXT, lw=1, alpha=0.45, zorder=2)
    for i, c in enumerate(conds):
        if rows.loc[c, "interval"] == "every draw fails the activity check":
            ax.text(i, 8, "activity\nexplodes", ha="center", va="bottom", fontsize=8, color=MUTED)
    ax.axhline(100, color=MUTED, lw=0.8, ls=":")
    ax.set_xticks(range(len(conds)), names)
    ax.set_ylim(-3, 108)
    ax.set_ylabel("Share of the target reached (%)", color=MUTED)
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    _style(ax, "Each condition on one scale (100% = on target)")
    # table view with the numbers
    grid = sc.pivot(index="condition", columns="task", values="center").loc[conds, tasks].to_numpy()
    fails = sc[sc.task == "overall"].set_index("condition").loc[conds, "interval"].eq("every draw fails the activity check")
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#f3f7fd", "#1f5fa8"])
    tab.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(conds)):
        for j in range(len(tasks)):
            label = "fails" if fails.iloc[i] else f"{100 * grid[i, j]:.0f}%"
            tab.text(j, i, label, ha="center", va="center", fontsize=9.5, fontweight="bold" if j == 3 else "normal",
                     color="white" if grid[i, j] > 0.6 else TEXT)
    tab.set_xticks(range(len(tasks)), ["Looming", "Vinegar", "Female fly", "Overall"])
    tab.set_yticks(range(len(conds)), [n.replace("\n", " ") for n in names])
    tab.tick_params(length=0, colors=MUTED, labelsize=9)
    for side in tab.spines.values():
        side.set_visible(False)
    tab.set_title("Share of the target reached", loc="left", fontsize=10.5, color=TEXT)
    fig.suptitle("Target: looming and vinegar 1–1.5× native's mean response, female fly 3–10 Hz; below it the share is "
                 "(response + 0.5 Hz) / (low edge + 0.5 Hz), above it overshoot counts as a miss (floor 6%).\nShuffles "
                 "(5,000 per rung) and random weight changes of RL's size (199): median and 25–75%. Native and RL: "
                 "mean response over 32 seeds, 95% CI.", x=0.01, ha="left", fontsize=9, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "rl_vs_shuffle_scale.png", dpi=170)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="rl_vs_shuffle output folder after compare")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", help="RL model to show (default: the compare primary)")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = json.loads((args.run / "compare_report.json").read_text())
    primary = args.model or report["primary"]
    ladder(args.run, args.out, primary, report)
    untrained(args.run, args.out, primary)
    if (args.run / "efficiency_scale.csv").exists():
        scale(args.run, args.out, primary)
    print("\n".join(str(f) for f in sorted(args.out.glob("rl_vs_shuffle_*.png"))))


if __name__ == "__main__":
    main()
