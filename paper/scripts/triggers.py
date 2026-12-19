"""Generate the trigger trace from measured frame logs. Run with Python and Matplotlib."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib import rcParams
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
NAVY, TEAL, COPPER = "#142C40", "#00766C", "#B45829"
MUTED, GRID, INIT = "#4C6578", "#DBE4E9", "#849DAE"
REASONS = {
    "initial": ("Initial", INIT),
    "uncertainty": ("Uncertainty", NAVY),
    "novelty": ("Novelty", TEAL),
    "max_refresh": ("12-frame cap", COPPER),
}
FP32 = ("Base", "B", "C", "BC")


def read_trace():
    groups = defaultdict(list)
    with (ROOT.parent / "results" / "frames.csv").open(newline="") as fp:
        for r in csv.DictReader(fp):
            if r["policy"] == "predictive" and r["variant"] in FP32:
                groups[r["batch"], r["variant"]].append(r)
    assert set(groups) == {(str(i), v) for i in (1, 2, 3) for v in FP32}

    def schedule(rows):
        return tuple((int(r["frame_index"]), int(r["action"]), r["reason"]) for r in rows)

    trace = groups["1", "Base"]
    assert [int(r["frame_index"]) for r in trace] == list(range(1, 181))
    assert all(schedule(rows) == schedule(trace) for rows in groups.values())
    for r in trace:
        expected = (
            "initial"
            if int(r["frame_index"]) == 1
            else "max_refresh"
            if int(r["refresh_age"]) >= 12
            else "novelty"
            if float(r["novelty_score"]) >= 0.04
            else "uncertainty"
            if float(r["uncertainty_score"]) >= 0.6
            else "skip"
        )
        assert expected == r["reason"] and int(r["action"]) == int(expected != "skip")
    assert float(trace[101]["uncertainty_score"]) >= 0.6 and trace[101]["reason"] == "max_refresh"
    return trace


def main():
    rows = read_trace()
    frames = [int(r["frame_index"]) for r in rows]
    counts = Counter(r["reason"] for r in rows if int(r["action"]))
    assert counts == {"initial": 1, "max_refresh": 1, "novelty": 29, "uncertainty": 29}
    print("Verified 12 identical 180-frame FP32 Predictive schedules. Showing batch 1, Base.")
    rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "axes.linewidth": 0.5,
            "axes.labelcolor": NAVY,
            "text.color": NAVY,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
        }
    )
    W, H = 7.02 * 72, 2.65 * 72
    L, R = 77, W - 12
    fig = plt.figure(figsize=(W / 72, H / 72))

    def label(x, y, s, **kwargs):
        fig.text(x / W, y / H, s, ha=kwargs.pop("ha", "left"), va="center", **kwargs)

    def rule(x1, y1, x2, y2, **kwargs):
        fig.add_artist(
            Line2D([x1 / W, x2 / W], [y1 / H, y2 / H], transform=fig.transFigure, **kwargs)
        )

    def pos(frame):
        return L + (frame - 1) * (R - L) / 179

    # Legend is ordered by trace. The event strip records one reason per call.
    label(1, 182, "Detector calls", weight="bold", fontsize=8.1)
    for k, x in zip(REASONS, (L, 139, 246, 327)):
        title, color = REASONS[k]
        fig.add_artist(
            Rectangle(
                (x / W, 179 / H),
                6 / W,
                6 / H,
                transform=fig.transFigure,
                facecolor=color,
                edgecolor="none",
            )
        )
        label(x + 10, 182, title + "  " + str(counts[k]), fontsize=7.7)
    rule(427, 182, 442, 182, lw=0.9, color=MUTED, ls=(0, (3, 2)))
    label(446, 182, "Threshold", fontsize=7.6)
    rule(1, 173, W - 1, 173, color=GRID, lw=0.55)
    events = [(54, "Car 63"), (102, "Car 91"), (168, "Motorcycle 98")]
    label(1, 163, "Fresh match", fontsize=7.4, color=MUTED)
    label(1, 149, "60 calls", fontsize=8.0, weight="bold")
    rule(L, 149, R, 149, lw=0.6, color=GRID)
    for r in rows:
        if int(r["action"]):
            x = pos(int(r["frame_index"]))
            color = REASONS[r["reason"]][1]
            rule(x, 145, x, 153, lw=1.45, color=color, solid_capstyle="butt")
    for f, obj in events:
        x = pos(f)
        color = REASONS[rows[f - 1]["reason"]][1]
        label(
            x if f != 168 else R + 5,
            163,
            f"{f}  {obj}",
            ha="center" if f != 168 else "right",
            fontsize=7.7,
            weight="bold",
            color=color,
        )
        rule(x, 145, x, 157, lw=1.25, color=color, solid_capstyle="butt")
        rule(x, 156, x, 156, marker="o", ms=3, mfc=color, mec=color)
        rule(x, 145, x, 26, lw=0.65, color=color, alpha=0.45, ls=(0, (2, 2)), zorder=-1)

    for i, (name, key, threshold, top, color, y) in enumerate(
        [
            ("Track\nuncertainty", "uncertainty_score", 0.60, 1.20, NAVY, 86),
            ("Image\nnovelty", "novelty_score", 0.04, 0.08, TEAL, 26),
        ]
    ):
        ax = fig.add_axes([L / W, y / H, (R - L) / W, 49 / H])
        ax.set_facecolor("none")
        ax.set_xlim(1, 180)
        ax.set_ylim(0, top)
        values = [float(r[key]) for r in rows]
        label(1, y + 24.5, name, color=color, weight="bold", fontsize=7.9, linespacing=1.15)
        ax.set_yticks([0, threshold, top], ["0", f"{threshold:.2f}", f"{top:.2f}"])
        ax.set_xticks([1] + list(range(20, 181, 20)))
        ax.tick_params(axis="x", labelsize=7.2, pad=4, labelbottom=bool(i))
        ax.tick_params(axis="y", labelsize=7.2, pad=4)
        ax.yaxis.get_ticklabels()[1].set_weight("bold")
        ax.grid(axis="x", color=GRID, lw=0.45)
        ax.set_axisbelow(True)
        for level in [0, top]:
            ax.axhline(level, color=GRID, lw=0.55, clip_on=False)
        ax.axhline(threshold, color=MUTED, lw=0.78, ls=(0, (3, 2)))
        ax.fill_between(
            frames,
            threshold,
            values,
            where=[v > threshold for v in values],
            interpolate=True,
            color=color,
            alpha=0.20,
            edgecolor="none",
        )
        ax.plot(frames, values, lw=1.0, color=color, solid_capstyle="round")
        for f, _ in events:
            if (f == 168) == bool(i):
                ax.plot(
                    f,
                    values[f - 1],
                    marker="o",
                    ms=4.7,
                    mfc=REASONS[rows[f - 1]["reason"]][1],
                    mec="white",
                    mew=0.75,
                    zorder=4,
                )
    label((L + R) / 2, 5, "Source frame", fontsize=7.5, ha="center")
    fig.savefig(
        ROOT / "figures" / "triggers.pdf",
        facecolor="white",
        metadata={
            "Title": "Predictive refresh decisions and first fresh matches",
            "Creator": "Blink, Team 43",
        },
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
