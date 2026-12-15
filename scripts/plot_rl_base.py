"""Figures for scripts/rl_base_weights.py runs (needs matplotlib).

    python3 scripts/plot_rl_base.py --train outputs/rl_base/pilot_v2 --test outputs/rl_base/pilot_v2_test \\
        --model pilot_top1 --out docs/rl-base/pilot-v2
"""

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker
import matplotlib.transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BASE, MEAN, BEST, CONTROL = "#9c9c9c", "#257de0", "#f47230", "#00b894"  # reference grey + categorical slots 1-3
LOSS, GAIN = "#ec4647", "#257de0"
DIVERGING = LinearSegmentedColormap.from_list("change", [LOSS, "#efefef", GAIN])
NAMES = {"looming_threat": "Looming", "female_fly": "Female fly", "vinegar": "Vinegar", "lc4_escape": "LC4 escape",
         "co2_avoidance": "CO₂ avoidance", "reward_dan": "Reward DAN", "punishment_dan": "Punishment DAN",
         "courtship_song": "Courtship song", "backward_walk": "Backward walk"}


def _style(ax, title=None, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=10.5, color=TEXT)


def _end_labels(ax, x, items):
    """Label line ends; labels closer than a line height are stacked and centred on their lines."""
    lo, hi = ax.get_ylim()
    gap = 0.075 * (hi - lo)
    items = sorted(items, key=lambda it: it[0])
    pos, clusters = [], []
    for y, _, _ in items:
        if pos and y < pos[-1] + gap:
            pos.append(pos[-1] + gap)
            clusters[-1].append(len(pos) - 1)
        else:
            pos.append(y)
            clusters.append([len(pos) - 1])
    for cluster in clusters:
        shift = np.mean([pos[i] - items[i][0] for i in cluster])
        for i in cluster:
            pos[i] -= shift
    shifted = matplotlib.transforms.offset_copy(ax.transData, fig=ax.figure, x=5, y=0, units="points")
    for (y, text, color), p in zip(items, pos):
        ax.plot([x], [y], "o", ms=4, color=color)
        ax.text(x, p, text, transform=shifted, va="center", fontsize=8, color=TEXT)


def _iterations(ax):
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("Iteration", color=MUTED)


def learning(train: Path, out: Path) -> Path:
    hist, val = pd.read_csv(train / "history.csv"), pd.read_csv(train / "validation.csv")
    report = json.loads((train / "train_report.json").read_text())
    tasks, rw = report["tasks"], report["reward"]
    absolute = {name: (lo, hi) for name, lo, hi in rw["abs_bands"]}
    fig, axes = plt.subplots(1, 3 + len(tasks), figsize=(3.9 * (3 + len(tasks)), 3.6), constrained_layout=True)
    reward = hist.groupby(["iteration", "model"]).reward.max().unstack()
    ax = axes[0]
    _style(ax, "Training reward (fresh seeds, 2 drives)")
    lines = (("base", "Base", BASE, "-"), ("mean", "Policy mean", MEAN, "-"), ("sample", "Best sample", BEST, "--"))
    for col, name, color, ls in lines:
        ax.plot(reward.index, reward[col], color=color, lw=2, ls=ls)
    _end_labels(ax, reward.index[-1], [(reward[col].iloc[-1], name, color) for col, name, color, _ in lines])
    _iterations(ax)
    ax = axes[1]
    _style(ax, "Validation reward\n(drives ×0.7, ×1.3 + held-out tasks)")
    base_v = float(val[val.model == "base"].reward.iloc[0])
    cp = val[val.model == "checkpoint"]
    ax.axhline(base_v, color=BASE, lw=2)
    ax.annotate("Base", (cp.iteration.min(), base_v), xytext=(0, 4), textcoords="offset points", fontsize=8, color=TEXT)
    ax.plot(cp.iteration, cp.reward, color=MEAN, lw=2, marker="o", ms=4)
    for rank, c in enumerate(report["checkpoints"][:3], start=1):
        ax.annotate(f"#{rank}", (c["iteration"], c["val_reward"]), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=8, color=TEXT)
    _iterations(ax)
    ax.set_xlabel("Iteration  (#k = saved top-k model)", color=MUTED)
    mean = hist[hist.model == "mean"].set_index("iteration")
    base = hist[hist.model == "base"].set_index("iteration")
    for ax, task in zip(axes[2:], tasks):
        if task in absolute:
            _style(ax, f"{NAMES.get(task, task)}: readout ΔHz")
            lo, hi = absolute[task]
            series = (("base", base[f"delta_{task}"], "Base", BASE), ("mean", mean[f"delta_{task}"], "Policy mean", MEAN))
            ax.set_ylabel("Hz", color=MUTED)
        else:
            _style(ax, f"{NAMES.get(task, task)}: ΔHz ÷ base")
            lo, hi = rw["band"]
            ratio = mean[f"delta_{task}"] / base[f"delta_{task}"].where(base[f"delta_{task}"] > 0)
            series = (("mean", ratio, "Policy mean", MEAN),)
            ax.axhline(1.0, color=BASE, lw=2)
        ax.axhspan(lo, hi, color=GAIN, alpha=0.08, lw=0)
        ax.text(0.02, 0.97, f"shaded = target band {lo:g}–{hi:g}{' Hz' if task in absolute else ' × base'}",
                transform=ax.transAxes, va="top", fontsize=8, color=MUTED, bbox=dict(fc="white", ec="none", pad=1, alpha=0.85))
        for _, y, name, color in series:
            ax.plot(y.index, y, color=color, lw=2)
        _end_labels(ax, mean.index[-1], [(y.iloc[-1], name, color) for _, y, name, color in series])
        _iterations(ax)
    ax = axes[-1]
    _style(ax, "Penalties (policy mean)")
    pens = (("sel", "Cross-talk", BEST), ("harm", "Blank-trial change", CONTROL))
    for col, name, color in pens:
        ax.plot(mean.index, mean[col], color=color, lw=2)
    _end_labels(ax, mean.index[-1], [(mean[col].iloc[-1], name, color) for col, name, color in pens])
    ax.set_ylim(bottom=0)
    _iterations(ax)
    path = out / "rl_base_learning.png"
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return path


def retention(test: Path, out: Path) -> Path:
    summary = pd.read_csv(test / "test_summary.csv")
    n_seeds = pd.read_csv(test / "test.csv").seed.nunique()
    order = {"train_task": 0, "val_task": 1, "test_task": 2, "unseen_task": 2}
    tasks = list(dict.fromkeys(summary.sort_values("split", key=lambda c: c.map(order), kind="stable").task))
    split = summary.drop_duplicates("task").set_index("task").split
    models = list(dict.fromkeys(summary.model))
    mat = summary.pivot(index="task", columns="model", values="retention").reindex(index=tasks, columns=models)
    informative = summary.pivot(index="task", columns="model", values="informative").reindex(index=tasks, columns=models)
    fig, ax = plt.subplots(figsize=(1.35 * len(models) + 2.6, 0.5 * len(tasks) + 1.8), constrained_layout=True)
    _style(ax, f"Test split: response kept vs base (tuned ΔHz ÷ base ΔHz, {n_seeds} held-out seeds)", grid=None)
    shown = np.ma.masked_where(~informative.to_numpy(bool), mat.to_numpy(float))
    im = ax.imshow(shown, cmap=DIVERGING, norm=TwoSlopeNorm(vcenter=1.0, vmin=0.0, vmax=2.0), aspect="auto")
    for i in range(len(tasks)):
        for j in range(len(models)):
            text = f"{mat.iat[i, j]:.2f}" if informative.iat[i, j] else "base <1 Hz"
            ax.text(j, i, text, ha="center", va="center", fontsize=8, color=TEXT if informative.iat[i, j] else MUTED)
    labels = {"train_task": "trained", "val_task": "validation", "test_task": "test only", "unseen_task": "unseen"}
    for k in range(1, len(tasks)):
        if split[tasks[k]] != split[tasks[k - 1]]:
            ax.axhline(k - 0.5, color=TEXT, lw=1.2)
    ax.set_yticks(range(len(tasks)), [f"{NAMES.get(t, t)}  ({labels[split[t]]})" for t in tasks], fontsize=8.5)
    ax.set_xticks(range(len(models)), [m.replace("_", "\n", 1) for m in models], fontsize=8)
    bar = fig.colorbar(im, ax=ax, shrink=0.8, ticks=[0, 0.5, 1, 1.5, 2])
    bar.ax.set_ylabel("Response kept (1 = same as base)", color=MUTED, fontsize=8)
    path = out / "rl_base_test_retention.png"
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return path


def test_bars(test: Path, out: Path, model: str) -> Path:
    frame = pd.read_csv(test / "test.csv")
    control = next(m for m in frame.model.unique() if m.startswith("random_like"))
    shown = [("base", "Base", BASE), (model, model.replace("_", " "), MEAN), (control, "Random control", CONTROL)]
    tasks = list(dict.fromkeys(frame.task))
    cols = 5
    rows = int(np.ceil(len(tasks) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.9 * cols, 2.9 * rows), constrained_layout=True, squeeze=False)
    for ax, task in zip(axes.flat, tasks):
        _style(ax, NAMES.get(task, task))
        g = frame[frame.task == task].groupby("model").delta_hz
        for i, (key, _, color) in enumerate(shown):
            m, sd = g.mean().get(key, np.nan), g.std(ddof=1).get(key, np.nan)
            ax.bar(i, m, width=0.62, color=color, edgecolor="white", linewidth=2)
            ax.errorbar(i, m, yerr=sd, color=TEXT, lw=1, capsize=3)
        ax.set_xticks(range(len(shown)), ["Base", "Tuned", "Random"], fontsize=8)
        ax.axhline(0, color=MUTED, lw=0.8)
    for ax in list(axes.flat)[len(tasks):]:
        ax.axis("off")
    fig.suptitle(f"Readout ΔHz on held-out seeds (mean ± SD): base, {model} and a random change of equal size",
                 fontsize=10.5, color=TEXT, x=0.01, ha="left")
    path = out / "rl_base_test_bars.png"
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return path


def gains(train: Path, out: Path, top: int = 20) -> Path:
    blocks = pd.read_csv(train / "blocks.csv")
    col = "log2_gain_top1"
    pick = blocks.reindex(blocks[col].abs().sort_values(ascending=False).index[:top]).iloc[::-1]
    fig, (ax, hm) = plt.subplots(1, 2, figsize=(14, 0.3 * top + 2.4), constrained_layout=True,
                                 gridspec_kw={"width_ratios": [1, 1.2]})
    _style(ax, f"Largest learned gains, top-1 model ({len(pick)} of {len(blocks)} blocks)", grid="x")
    y = np.arange(len(pick))
    ax.barh(y, pick[col], color=[GAIN if v > 0 else LOSS for v in pick[col]], height=0.62)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(y, [f"{a} → {b}  ({s:.2%})" for a, b, s in zip(pick.pre, pick.post, pick.synapse_share)], fontsize=7.5)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1], ["×0.5", "×0.71", "×1", "×1.41", "×2"])
    ax.set_xlabel("Weight gain (share of all synapses in brackets)", color=MUTED)
    groups = sorted(set(blocks.pre) | set(blocks.post))
    mat = np.full((len(groups), len(groups)), np.nan)
    for row in blocks.itertuples():
        mat[groups.index(row.pre), groups.index(row.post)] = getattr(row, col)
    _style(hm, "Gain by sending → receiving group (blank = fixed at ×1)", grid=None)
    im = hm.imshow(np.ma.masked_invalid(mat), cmap=LinearSegmentedColormap.from_list("g", [LOSS, "#efefef", GAIN]),
                   vmin=-1, vmax=1, aspect="auto")
    hm.set_xticks(range(len(groups)), groups, rotation=90, fontsize=7)
    hm.set_yticks(range(len(groups)), groups, fontsize=7)
    hm.set_xlabel("Receiving group", color=MUTED)
    hm.set_ylabel("Sending group", color=MUTED)
    bar = fig.colorbar(im, ax=hm, shrink=0.8, ticks=[-1, 0, 1])
    bar.ax.set_yticklabels(["×0.5", "×1", "×2"])
    path = out / "rl_base_gains.png"
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return path


def cross_talk(test: Path, out: Path) -> Path | None:
    if not (test / "test_cross_talk.csv").is_file():
        return None
    cross = pd.read_csv(test / "test_cross_talk.csv")
    models = list(dict.fromkeys(cross.model))
    pairs = list(dict.fromkeys(zip(cross.stimulus, cross.readout)))
    colors = [BASE, MEAN, BEST, "#7b61ff", CONTROL, "#c9a227"]
    fig, ax = plt.subplots(figsize=(1.9 * len(pairs) + 2.4, 3.6), constrained_layout=True)
    _style(ax, "Off-target response: each trained stimulus read out on another task's cells (test seeds)")
    width = 0.8 / len(models)
    for j, model in enumerate(models):
        g = cross[cross.model == model].set_index(["stimulus", "readout"]).delta_hz.reindex(pairs)
        ax.bar(np.arange(len(pairs)) + (j - (len(models) - 1) / 2) * width, g, width=width * 0.92,
               color=colors[j % len(colors)], label=model.replace("_", " "), edgecolor="white", linewidth=0.5)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(pairs)), [f"{NAMES.get(s, s)} stimulus\n→ {NAMES.get(r, r)} cells" for s, r in pairs], fontsize=7.5)
    ax.set_ylabel("ΔHz", color=MUTED)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    path = out / "rl_base_cross_talk.png"
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return path


def effects(train: Path, out: Path, top: int = 12) -> Path | None:
    if not (train / "effects.csv").is_file():
        return None
    eff = pd.read_csv(train / "effects.csv", index_col="block")
    fig, axes = plt.subplots(1, eff.shape[1], figsize=(5.0 * eff.shape[1], 0.3 * top + 1.8), constrained_layout=True,
                             squeeze=False)
    for ax, task in zip(axes.flat, eff.columns):
        _style(ax, f"{NAMES.get(task, task)}: predicted ΔHz per doubling", grid="x")
        pick = eff[task].reindex(eff[task].abs().sort_values(ascending=False).index[:top]).iloc[::-1]
        ax.barh(range(len(pick)), pick, color=[GAIN if v > 0 else LOSS for v in pick], height=0.62)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_yticks(range(len(pick)), pick.index.str.replace(" -> ", " → "), fontsize=7.5)
    path = out / "rl_base_effects.png"
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--test", type=Path)
    p.add_argument("--model", default="generalist_top1")
    p.add_argument("--out", type=Path, default=Path("outputs/rl_base/figures"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    paths = [learning(args.train, args.out), gains(args.train, args.out), effects(args.train, args.out)]
    if args.test:
        paths += [retention(args.test, args.out), test_bars(args.test, args.out, args.model), cross_talk(args.test, args.out)]
    for path in filter(None, paths):
        print(path)


if __name__ == "__main__":
    main()
