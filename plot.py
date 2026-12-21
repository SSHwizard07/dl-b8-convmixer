"""Generate the README figures from results/summary.csv and the archived logs."""

import csv
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

from compute import BASE, GRID, RESULTS, ROOT, read_epochs

INK = "#18283c"
GRAY = "#516278"
BLUE, ORANGE, GREEN = "#195bc0", "#bf4a10", "#007d6c"
COLORS = (BLUE, GREEN, ORANGE)
GRIDLINE = "#dde4ed"


def axes_grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)


def save(fig, name):
    fig.savefig(RESULTS / f"{name}.png", dpi=180, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def original(rows):
    log = next(r["log"] for r in rows if r["experiment"] == "original")
    train, test, _, lr = zip(*read_epochs(ROOT / log))
    epochs = range(1, len(train) + 1)
    fig, (acc, rate) = plt.subplots(1, 2, figsize=(10, 3.35), layout="constrained")
    acc.set_title("Train & Test Accuracy", loc="left")
    rate.set_title("Learning Rate Schedule", loc="left")
    acc.plot(epochs, np.array(train) * 100, label="Train", color=BLUE)
    acc.plot(epochs, np.array(test) * 100, label="Test", color=ORANGE)
    acc.set_ylim(35, 100)
    acc.yaxis.set_major_formatter(PercentFormatter(100, 0))
    acc.legend(frameon=False, loc="lower right")
    rate.plot(epochs, lr, color=BLUE)
    rate.fill_between(epochs, lr, alpha=0.08, color=BLUE)
    rate.set_yticks(np.arange(0, 0.051, 0.01))
    rate.set_ylim(0, 0.055)
    for ax in (acc, rate):
        axes_grid(ax)
        ax.set(xlabel="Epoch", xticks=[1, 5, 10, 15, 20, 25], xlim=(1, 25))
    save(fig, "r0")


def baseline(rows):
    seeds = BASE["seeds"]
    fig, ax = plt.subplots(figsize=(9, 3.3), layout="constrained")
    axes_grid(ax, "x")
    y = np.arange(len(seeds) + 1)
    ax.set_yticks(y, [f"Seed {s}" for s in seeds] + ["Mean"], color=INK)
    ax.get_yticklabels()[-1].set_weight("bold")
    ax.set_ylim(y[-1] + 0.5, -0.5)
    ax.axhline(y[-1] - 0.5, color=GRIDLINE)
    values = []
    for device, label, color in (("cuda", "NVIDIA T4", BLUE), ("mps", "Apple M3 Max", ORANGE)):
        runs = {int(r["seed"]): r for r in rows if r["experiment"] == f"baseline_{device}"}
        scores = [float(runs[s]["test_acc_pct"]) for s in seeds]
        print(f"{label}: {mean(scores):.2f}% (sample SD {stdev(scores):.2f} pp)")
        scores.append(mean(scores))
        values.append(scores)
        ax.scatter(scores, y, color=color, label=label, s=80, zorder=3,
                   marker="o" if device == "cuda" else "D")
    ax.hlines(y, *values, color="#a9b7c8", linewidth=2.5)
    for i, pair in enumerate(zip(*values)):
        for score, color in zip(pair, (BLUE, ORANGE)):
            left = score == min(pair)
            ax.annotate(f"{score:.2f}%", (score, i), xytext=(-10 if left else 10, 0),
                        textcoords="offset points", ha="right" if left else "left",
                        va="center", color=color, weight="bold" if i == y[-1] else "normal")
    ax.set_xlim(np.min(values) - 0.1, np.max(values) + 0.1)
    ax.xaxis.set_major_formatter(PercentFormatter(100, 1))
    ax.set_title("Test accuracy after 25 epochs", loc="left", pad=18)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.01), ncol=2, frameon=False,
              handletextpad=0.3, columnspacing=1.2)
    save(fig, "baseline_comparison")


def heatmap(acc, patches, depths):
    fig, ax = plt.subplots(figsize=(7.8, 3.4), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("accuracy", ["#ecf3fa", "#a9c7ed", "#427fca", "#0f3879"])
    ax.imshow(acc, cmap=cmap, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(depths)), [f"{d} blocks" for d in depths])
    ax.set_yticks(range(len(patches)), [f"{p} × {p} px" for p in patches])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=9, colors=INK)
    ax.spines[:].set_visible(False)
    for x in np.arange(0.5, len(depths) - 1):
        ax.axvline(x, color="white", lw=4)
    for y in np.arange(0.5, len(patches) - 1):
        ax.axhline(y, color="white", lw=4)
    for (i, j), val in np.ndenumerate(acc):
        ax.text(j, i, f"{val:.2f}%", color="white" if val > 86 else INK,
                ha="center", va="center", fontsize=16, weight="bold" if val == acc.max() else "normal")
    save(fig, "patch_depth_heatmap")


def depth_effect(acc, patches, depths):
    fig, ax = plt.subplots(figsize=(8.6, 3.5), layout="constrained")
    axes_grid(ax)
    ax.set_title("Change in test accuracy relative to 4 blocks", loc="left")
    ax.set_ylabel("Percentage points")
    ax.axhline(0, color=GRAY, lw=1)
    x = np.arange(len(patches))
    for j, color in enumerate((BLUE, GREEN), 1):
        gains = acc[:, j] - acc[:, 0]
        bars = ax.bar(x + (j - 1.5) * 0.34, gains, width=0.31, color=color,
                      label=f"{depths[j]} blocks")
        ax.bar_label(bars, labels=[f"{v:+.2f}" for v in gains], padding=4, color=color)
    ax.set_xticks(x, [f"{p} × {p} patches" for p in patches], color=INK)
    ax.set_ylim(-0.58, 1.42)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    save(fig, "accuracy_vs_depth")


def compute_cost(acc, macs, patches, depths):
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    axes_grid(ax)
    ax.set_title("Test accuracy vs. MACs per image", loc="left")
    ax.set_xscale("log")
    ticks = [5, 10, 20, 40, 80, 160, 320]
    ax.set_xticks(ticks, ticks)
    ax.minorticks_off()
    ax.set(xlim=(4.1, 680), ylim=(75, 96), yticks=range(76, 97, 4),
           xlabel="Million MACs per image (log scale)")
    ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
    for x in np.unique(macs):
        at_x = acc[macs == x]
        if len(at_x) > 1:
            ax.vlines(x, min(at_x), max(at_x), color="#8497aa", ls="--", lw=1.3)
    for patch, x, y, color in zip(patches, macs, acc, COLORS):
        ax.plot(x, y, "o-", color=color, ms=8, markeredgecolor="white", zorder=3)
        for cost, score, depth in zip(x, y, depths):
            ax.annotate(f"{depth} blocks", (cost, score), xytext=(0, 10 if patch == 2 or (patch == 4 and depth == 4) else -17),
                        textcoords="offset points", color=color, ha="center", fontsize=10,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
        ax.annotate(f"{patch} × {patch} px", (x[-1], y[-1]), xytext=(12, 0),
                    textcoords="offset points", va="center", weight="bold", color=color)
    save(fig, "accuracy_vs_mac")


def models(rows):
    groups = [("ConvMixer", "baseline_mps", "aug_weak"), ("ResNet-44", "baselines", "aug_weak"),
              ("ViT", "baselines", "aug_weak")]
    data = []
    for model, strong, weak in groups:
        s = [float(r["test_acc_pct"]) for r in rows if r["experiment"] == strong and r["model"] == model]
        w = [float(r["test_acc_pct"]) for r in rows if r["experiment"] == weak and r["model"] == model]
        data.append((model, s, w))
    if any(len(s) < 3 for _, s, _ in data):
        return
    fig, ax = plt.subplots(figsize=(8.6, 3.6), layout="constrained")
    axes_grid(ax)
    ax.set_title("Test accuracy by model and augmentation", loc="left")
    x = np.arange(len(data))
    for offset, label, color, idx in ((-0.17, "Strong", BLUE, 1), (0.17, "Weak", ORANGE, 2)):
        for i, row in enumerate(data):
            vals = row[idx]
            if len(vals) < 3:
                continue
            ax.scatter([i + offset] * len(vals), vals, color=color, s=40, alpha=0.6, zorder=3)
            ax.hlines(mean(vals), i + offset - 0.12, i + offset + 0.12, color=color, lw=2.5, zorder=4,
                      label=label if i == 0 else None)
            ax.annotate(f"{mean(vals):.2f}%", (i + offset, mean(vals)), xytext=(0, 9),
                        textcoords="offset points", ha="center", color=color, fontsize=10)
    ax.set_xticks(x, [m for m, _, _ in data], color=INK)
    ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
    ax.legend(frameon=False, ncol=2, loc="upper right")
    save(fig, "model_comparison")


if __name__ == "__main__":
    plt.rcParams.update({"axes.titleweight": "bold", "axes.titlepad": 13,
                         "axes.titlesize": 14, "font.size": 11, "lines.linewidth": 2.2,
                         "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "xtick.color": GRAY, "ytick.color": GRAY})
    with (RESULTS / "summary.csv").open() as source:
        rows = list(csv.DictReader(source))
    original(rows)
    baseline(rows)
    patches, depths = GRID["patch_sizes"], GRID["depths"]
    grid = {(int(r["patch_size"]), int(r["depth"])): r
            for r in rows if r["experiment"] == "patch_depth"}
    acc = np.array([[float(grid[p, d]["test_acc_pct"]) for d in depths] for p in patches])
    macs = np.array([[int(grid[p, d]["macs"]) for d in depths] for p in patches]) / 1e6
    heatmap(acc, patches, depths)
    depth_effect(acc, patches, depths)
    compute_cost(acc, macs, patches, depths)
    models(rows)
