"""Regenerate the publication graphics from the supplied aggregate results."""

import csv
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib import rcParams
from matplotlib.lines import Line2D

base = Path(__file__).resolve().parents[1]
rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.linewidth": 0.5,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)
navy = "#142C40"
teal = "#00766C"
copper = "#B45829"
muted = "#4C6578"
grid = "#DBE4E9"
rcParams.update(
    {"axes.labelcolor": navy, "text.color": navy, "xtick.color": muted, "ytick.color": navy}
)
policies = ["full", "fixed", "predictive"]
variants = ["Base", "A", "B", "C", "AB", "AC", "BC", "ABC"]
with (base.parent / "results/summary.csv").open() as f:
    d = {
        (r["policy"], r["variant"]): np.array(
            [float(r[k]) for k in ("latency_ms", "energy_j", "f1_pct")]
        )
        for r in csv.DictReader(f)
    }
assert len(d) == 24


def save(fig, name):
    fig.savefig(
        base / "figures" / (name + ".pdf"),
        metadata={"Title": name, "Creator": "Blink, Team 43"},
        facecolor="white",
    )
    plt.close(fig)


def gridlines(ax, xt):
    ax.set_xticks(xt)
    ax.grid(axis="x", color=grid, lw=0.52, zorder=-2)
    ax.tick_params(axis="x", labelsize=7.2, pad=4)


def headline():
    fig = plt.figure(figsize=(7.02, 1.53))
    for j, (xx, title, rng, xt) in enumerate(
        [
            (0.133, "Mean latency  (ms / frame)", (0, 128), [0, 30, 60, 90, 120]),
            (0.60, "GPU energy  (J / frame)", (0, 4), [0, 1, 2, 3, 4]),
        ]
    ):
        a = fig.add_axes([xx, 0.173, 0.384, 0.605])
        a.set_ylim(-0.55, 2.58)
        a.set_xlim(*rng)
        gridlines(a, xt)
        a.set_yticks([])
        a.text(0, 1.19, title, weight="bold", transform=a.transAxes, fontsize=8.7)
        for i, p in enumerate(policies):
            opt = min(variants, key=lambda v: d[p, v][0])
            x0, x1 = d[p, "Base"][j], d[p, opt][j]
            y = 2 - i
            if j == 0:
                a.text(
                    -0.035,
                    y,
                    p.title(),
                    ha="right",
                    va="center",
                    weight="bold",
                    transform=a.get_yaxis_transform(),
                    fontsize=8.0,
                )
            a.plot([x1, x0], [y, y], lw=1.4, color="#8CA6B3", zorder=2)
            a.plot(x0, y, "o", mec=navy, mfc="white", ms=5, mew=1.0, zorder=3)
            a.plot(x1, y, "D", mec=teal, mfc=teal, ms=4.3, zorder=3)
            a.annotate(
                f"{x0:.{2 + j}f}",
                (x0, y),
                xytext=(4, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=7.4,
            )
            a.annotate(
                f"{x1:.{2 + j}f}",
                (x1, y),
                xytext=(-4, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                color=teal,
                weight="bold",
                fontsize=7.5,
            )
            if not j:
                a.text(
                    -0.035,
                    y - 0.37,
                    opt,
                    ha="right",
                    va="center",
                    color=teal,
                    transform=a.get_yaxis_transform(),
                    fontsize=6.6,
                )
    save(fig, "frontier")


def changes(p, k):
    names = [
        (v, "".join(sorted(("" if v == "Base" else v) + k)))
        for v in variants
        if v == "Base" or k not in v
    ]
    return np.asarray([d[p, b] - d[p, a] for a, b in names])


def effects():
    fig = plt.figure(figsize=(7.02, 2.25))
    for j, (col, xmin, xmax, xt, title) in enumerate(
        [
            (0.178, -48, 10, [-45, -30, -15, 0, 10], "Latency change  (ms / frame)"),
            (0.608, -1.4, 0.30, [-1.2, -0.8, -0.4, 0, 0.3], "Energy change  (J / frame)"),
        ]
    ):
        a = fig.add_axes([col, 0.12, 0.317, 0.775])
        a.set_ylim(-0.63, 9.27)
        a.set_xlim(xmin, xmax)
        gridlines(a, xt)
        a.set_yticks([])
        a.text(0, 1.055, title, weight="bold", transform=a.transAxes, fontsize=8.4)
        a.axvline(0, color=muted, lw=0.75, zorder=1)
        for i, p in enumerate(policies):
            for k, letter in enumerate("ABC"):
                y = 8.8 - 3.45 * i - k
                if not j:
                    a.text(
                        -0.049,
                        y,
                        letter,
                        ha="right",
                        va="center",
                        weight="bold",
                        color=teal if letter == "B" else navy,
                        transform=a.get_yaxis_transform(),
                    )
                    if k == 1:
                        a.text(
                            -0.535,
                            y,
                            p.title(),
                            ha="left",
                            va="center",
                            weight="bold",
                            transform=a.get_yaxis_transform(),
                        )
                vals = changes(p, letter)[:, j]
                avg = vals.mean()
                c = teal if avg < 0 else copper
                a.plot([min(vals), max(vals)], [y, y], color=c, lw=0.95, zorder=3)
                a.scatter(vals, [y] * 4, facecolors="white", edgecolors=c, lw=0.63, s=12, zorder=4)
                a.plot(avg, y, "D", ms=3.6, mec=c, mfc=c, zorder=5)
                a.text(
                    1.018,
                    y,
                    ("0.0" if abs(avg) < 0.005 else f"{avg:+.{1 + j}f}".replace("-", "−")),
                    ha="left",
                    va="center",
                    color=c,
                    weight="bold",
                    fontsize=7.2,
                    transform=a.get_yaxis_transform(),
                )
            if i < 2:
                a.axhline(y - 0.737, color=grid, lw=0.55, xmin=0, xmax=1)
    save(fig, "effects")


def read(name):
    with (base.parent / "results" / name).open(newline="") as f:
        return list(csv.DictReader(f))


def stages():
    fig = plt.figure(figsize=(7.02, 2.32))
    a = fig.add_axes([0.185, 0.108, 0.733, 0.745])
    a.set_xlim(0, 120)
    a.set_ylim(-0.52, 6.2)
    rows = read("summary.csv")
    colors = ["#70869A", teal, navy, copper]
    for j, (label, x) in enumerate(
        zip(["Decode", "Detector call", "Tracking and gate", "Other"], [0.184, 0.35, 0.56, 0.846])
    ):
        fig.text(x, 0.936, "■", color=colors[j], fontsize=10)
        fig.text(x + 0.025, 0.939, label, fontsize=8)
    for i, p in enumerate(policies):
        for z, v in enumerate(["Base", "BC"]):
            r = next(q for q in rows if q["policy"] == p and q["variant"] == v)
            vals = [
                float(r["decode_ms"]),
                float(r["detect_call_ms"]),
                sum(float(r[k]) for k in ("gate_ms", "predict_ms", "association_ms")),
            ]
            t = float(r["latency_ms"])
            vals.append(t - sum(vals))
            y = 5.75 - 2.37 * i - 0.86 * z
            off = 0
            for j, val in enumerate(vals):
                if val > 0:
                    a.barh(y, val, left=off, color=colors[j], height=0.68, zorder=2)
                    if val > 10:
                        a.text(
                            off + val / 2,
                            y,
                            f"{val:.1f}",
                            color="white",
                            weight="bold",
                            ha="center",
                            va="center",
                            fontsize=7.2,
                        )
                off += val
            a.text(-2, y, v, ha="right", va="center", fontsize=7.4, color=muted)
            if z == 0:
                a.text(-29, y - 0.43, p.title(), ha="left", weight="bold", va="center")
            a.text(t + 1.3, y, f"{t:.1f} ms", va="center", fontsize=7.1)
    gridlines(a, [0, 20, 40, 60, 80, 100, 120])
    a.set_yticks([])
    save(fig, "stages")


def event():
    sig = read("frames.csv")
    objs = read("confirmed.csv")
    fig = plt.figure(figsize=(7.02, 2.24))
    a = fig.add_axes([0.188, 0.20, 0.785, 0.615])
    a.set_xlim(85, 178)
    a.set_ylim(-0.64, 3.83)
    a.set_yticks([])
    gridlines(a, [85, 94, 102, 110, 120, 130, 140, 150, 160, 173])
    a.set_xlabel("Source frame", fontsize=7.6, labelpad=2)
    a.axvline(94, color=copper, lw=1.25, ls=(0, (3, 2)), zorder=3)
    a.text(94, 3.65, "Entry at 94", color=copper, ha="center", fontsize=7.6, weight="bold")
    for y, (p, v) in zip(
        [3, 2, 1, 0],
        [("full", "A"), ("fixed", "Base"), ("predictive", "Base"), ("predictive", "A")],
    ):
        ts = [
            q
            for q in sig
            if q["policy"] == p
            and q["variant"] == v
            and q["batch"] == "1"
            and 85 <= int(q["frame_index"]) <= 178
        ]
        calls = [int(q["frame_index"]) for q in ts if int(q["action"])]
        hits = [
            int(q["first_detector_frame"])
            for q in objs
            if q["policy"] == p and q["variant"] == v and q["target_id"] == "91"
        ]
        assert len(hits) == 3 and len(set(hits)) == 1
        hit = hits[0]
        a.text(
            -0.029,
            y,
            p.title() + "  /  " + v,
            ha="right",
            va="center",
            weight="bold",
            fontsize=7.6,
            transform=a.get_yaxis_transform(),
        )
        a.plot([85, 178], [y, y], color=grid, lw=0.62)
        a.plot([94, hit], [y, y], color="#EAC2A1", lw=4, alpha=0.88, solid_capstyle="butt")
        a.vlines(calls, y - 0.174, y + 0.174, color=navy, lw=0.84, zorder=3)
        a.plot(hit, y, marker="D", color=teal, ms=5.5, mec="white", mew=0.55, zorder=5)
        if hit == 102:
            a.text(
                hit + 2.0,
                y + 0.245,
                "102   (+8)",
                ha="left",
                va="bottom",
                fontsize=7.2,
                color=teal,
                weight="bold",
            )
        else:
            a.text(
                hit - 1,
                y + 0.245,
                "173   (+79)",
                ha="right",
                va="bottom",
                fontsize=7.2,
                color=teal,
                weight="bold",
            )
    handles = [
        Line2D(
            [], [], marker="|", ms=8, mew=1.4, linestyle="None", color=navy, label="Detector call"
        ),
        Line2D([], [], color="#EAC2A1", lw=4, label="Waiting for confirmation"),
        Line2D([], [], marker="D", color=teal, linestyle="None", ms=4.3, label="First fresh match"),
    ]
    fig.legend(
        handles=handles,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.53, 1.005),
        frameon=False,
        fontsize=7.8,
        columnspacing=2.0,
        handletextpad=0.6,
    )
    save(fig, "entrant")


if __name__ == "__main__":
    headline()
    effects()
    stages()
    event()
