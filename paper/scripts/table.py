"""Typeset the 24 cells at the supplied precision. Highlight column optima."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

root = Path(__file__).resolve().parents[1]
with (root.parent / "results/summary.csv").open() as f:
    rows = {(r["policy"], r["variant"]): r for r in csv.DictReader(f)}
variants = "Base A B C AB AC BC ABC".split()
metrics = ["latency_ms", "energy_j", "f1_pct"]
lines = []
for v in variants:
    cells = [v]
    for p in ["full", "fixed", "predictive"]:
        for key in metrics:
            values = [float(rows[p, q][key]) for q in variants]
            x = rows[p, v][key]
            optimum = (max if key == "f1_pct" else min)(values)
            top = float(x) == optimum
            x = f"{float(x):.2f}" if key == "latency_ms" else f"{float(x):.3f}"
            if top:
                x = r"\best{" + x + "}"
            cells.append(x)
    lines.append(" & ".join(cells) + r" \\")
(root / "matrix.tex").write_text("\n".join(lines) + "\n")

samples = defaultdict(list)
with (root.parent / "results/frames.csv").open() as f:
    for t in csv.DictReader(f):
        samples[t["batch"], t["policy"], t["variant"]].append(float(t["latency_ms"]))
assert len(samples) == 72 and all(len(x) == 180 for x in samples.values())
lines = []
for p in ["full", "fixed", "predictive"]:
    if lines:
        lines.append(r"\addlinespace[2pt]")
    for v in ["Base", "B", "BC"]:
        r = rows[p, v]

        def num(name):
            return float(r[name])

        cells = [
            p.title() if v == "Base" else "",
            v,
            r["calls"],
            f"{num('latency_ms'):.2f}" + r" $\pm$ " + f"{num('sd_ms'):.2f}",
        ]
        p50 = mean(median(samples[b, p, v]) for b in ("1", "2", "3"))
        cells.append(f"{p50:.2f}")
        cells += [f"{num(key):.2f}" for key in ["p95_ms", "detector_cuda_ms", "gpu_w", "active_s"]]
        lines.append(" & ".join(cells) + r" \\")
(root / "tails.tex").write_text("\n".join(lines) + "\n")

with (root.parent / "results/runs.csv").open() as f:
    runs = list(csv.DictReader(f))
with (root.parent / "results/entrants.csv").open() as f:
    entrants = list(csv.DictReader(f))
groups = [
    ("full", variants),
    ("fixed", variants),
    ("predictive", ["Base", "B", "C", "BC"]),
    ("predictive", ["A", "AB", "ABC"]),
    ("predictive", ["AC"]),
]
lines = []
for p, subset in groups:
    values = set()
    for r in runs:
        if r["policy"] != p or r["variant"] not in subset:
            continue
        obj = {
            e["target_id"]: e["first_detector_frame"]
            for e in entrants
            if all(r[k] == e[k] for k in ["batch", "policy", "variant"])
            and e["first_detector_frame"]
        }
        assert set(obj) == {"63", "91", "98"}
        reasons = (
            [r[k + "_count"] for k in ("novelty", "uncertainty", "max_refresh")]
            if p == "predictive"
            else ["---"] * 3
        )
        values.add((r["calls"], *reasons, obj["63"], obj["91"], obj["98"]))
    assert len(values) == 1
    cells = [p.title(), "All" if subset == variants else ", ".join(subset), *values.pop()]
    lines.append(" & ".join(cells) + r" \\")
(root / "events.tex").write_text("\n".join(lines) + "\n")
