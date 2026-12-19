"""Reproduce the paired latency and track-count analysis from results/frames.csv.

Run with Python 3, NumPy and Matplotlib. All fits and empirical distributions
describe repeated execution on a single video. They are not population estimates.
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib import rcParams
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
NAVY, TEAL, COPPER = "#142C40", "#00766C", "#B45829"
MUTED, GRID = "#4C6578", "#DBE4E9"
BYTE_UPLOAD = {"B", "AB", "BC", "ABC"}


def analyze():
    replays = defaultdict(dict)
    with (ROOT.parent / "results/frames.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["batch"], row["policy"], row["variant"])
            t = int(row["frame_index"])
            assert t not in replays[key]
            replays[key][t] = row
    assert len(replays) == 72
    assert all(set(replay) == set(range(1, 181)) for replay in replays.values())

    groups = defaultdict(list)
    slopes, r2 = [], []
    differences = {False: [], True: []}
    for (batch, policy, variant), replay in replays.items():
        if policy == "full":
            continue
        assert policy in {"predictive", "fixed"} and int(replay[1]["action"]) == 1
        full = replays[batch, "full", variant]
        x, y = [], []
        for t in range(2, 181):
            # The preceding output is the set of tracks entering this step.
            # Prediction precedes the decision, so include refresh steps too.
            n = int(replay[t - 1]["objects"])
            ms = float(replay[t]["predict_ms"])
            x.append(n)
            y.append(ms)
            groups[n].append(ms)
            if int(replay[t]["action"]) == 0:
                assert int(full[t]["action"]) == 1
                delta = float(replay[t]["latency_ms"]) - float(full[t]["latency_ms"])
                differences[variant in BYTE_UPLOAD].append(delta)
        # Fit one ordinary least-squares model with an intercept per replay.
        slopes.append(np.polyfit(x, y, 1)[0])
        r2.append(np.corrcoef(x, y)[0, 1] ** 2)

    assert len(slopes) == 48 and sum(map(len, groups.values())) == 8592
    for name, values in [("Slope (ms/box)", slopes), ("R squared", r2)]:
        print(name, "[min, median, max]", np.round(np.percentile(values, [0, 50, 100]), 5))
    counts = np.array(sorted(groups))
    quartiles = np.array([np.percentile(groups[n], [25, 50, 75]) for n in counts])
    print("Prior box counts", counts, "observations", [len(groups[n]) for n in counts])
    print("Median CPU prediction time (ms)", np.round(quartiles[:, 1], 3))
    for b, raw in differences.items():
        values = differences[b] = np.sort(raw)
        wins = np.count_nonzero(values < 0)
        assert not np.any(values == 0)
        assert (wins, len(values)) == ((0, 3054) if b else (1464, 3051))
        print(
            "uint8" if b else "FP32",
            f"{wins}/{len(values)} faster than Full",
            "min/median/max (ms)",
            np.round(np.percentile(values, [0, 50, 100]), 3),
        )
    return counts, quartiles.T, np.median(slopes), differences


def draw():
    x, (q1, median, q3), slope, diffs = analyze()
    rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "text.color": NAVY,
            "axes.labelcolor": NAVY,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "path.simplify": False,
        }
    )
    fig = plt.figure(figsize=(7.02, 2.15))
    left = fig.add_axes([0.049, 0.192, 0.405, 0.668])
    right = fig.add_axes([0.565, 0.192, 0.425, 0.668])
    for ax, letter, title in [
        (left, "a", "CPU prediction time  (ms)"),
        (right, "b", "Cumulative share of skipped frames"),
    ]:
        ax.text(0, 1.094, letter, color=TEAL, fontsize=8.5, weight="bold", transform=ax.transAxes)
        ax.text(0.077, 1.094, title, fontsize=8.4, weight="bold", transform=ax.transAxes)
        ax.grid(axis="y", color=GRID, lw=0.58)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7.1, pad=3.5)
    left.set(xlim=(3.76, 13.25), ylim=(0, 110))
    left.set_xticks(x)
    left.set_yticks(np.arange(0, 101, 25))
    left.set_xlabel("Boxes entering the tracker", fontsize=7.8, labelpad=4.0)
    left.fill_between(x, q1, q3, facecolor="#ACD9D2", linewidth=0)
    left.plot(x, median, color=TEAL, lw=1.42, marker="o", ms=4, mec="white", mew=0.65)
    left.text(4.13, 79.5, f"{slope:.2f} ms per box", fontsize=8.7, color=TEAL, weight="bold")
    left.text(4.13, 91, "Median slope across 48 replays", color=MUTED, fontsize=7.1)
    left.fill_between([7.08, 7.65], 9.5, 16.0, color="#ACD9D2", linewidth=0)
    left.plot([7.08, 7.65], [12.75, 12.75], color=TEAL, lw=1.42)
    left.text(7.8, 12.75, "Median and interquartile range", fontsize=7.0, va="center", color=MUTED)

    right.set(xlim=(-72, 108), ylim=(-0.027, 1.05))
    right.set_xticks([-60, -30, 0, 30, 60, 90])
    right.set_yticks([0, 0.25, 0.5, 0.75, 1])
    right.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    right.set_xlabel("Skip latency − Full latency  (ms)", fontsize=7.8, labelpad=4.0)
    right.axvline(0, color=MUTED, lw=0.75, ls=(0, (2.4, 2.4)), zorder=1)
    for b, color, label, legend_y in [
        (False, NAVY, "FP32 upload", 0.91),
        (True, COPPER, "8-bit upload", 0.793),
    ]:
        # Extend each empirical CDF to the plotting limits. No smoothing.
        values = diffs[b]
        share = np.arange(len(values) + 1) / len(values)
        right.step(
            np.r_[-72, values, 108], np.r_[share, 1], where="post", color=color, lw=1.35, zorder=3
        )
        right.plot([-69, -60], [legend_y] * 2, color=color, lw=1.65)
        right.text(-56.5, legend_y, label, color=color, va="center", fontsize=7.05)
        y_zero = np.mean(values <= 0)
        right.plot(0, y_zero, "o", ms=4.8, mfc=color, mec="white", mew=0.72, zorder=5)
        right.annotate(
            f"{y_zero:.1%}" if y_zero else "0%",
            (0, y_zero),
            xytext=(-5, 4.2),
            textcoords="offset points",
            ha="right",
            fontsize=7.6,
            weight="bold",
            color=color,
        )
    fig.savefig(
        ROOT / "figures/scaling.pdf",
        facecolor="white",
        metadata={"Title": "Track count and matched skip latency", "Creator": "Blink, Team 43"},
    )
    plt.close(fig)


if __name__ == "__main__":
    draw()
