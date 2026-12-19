"""Reproduce paired measurements and the within-clip box-count model. No GPU required."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

root = Path(__file__).resolve().parents[1]


def read(n):
    with (root.parent / "results" / (n + ".csv")).open() as f:
        return list(csv.DictReader(f))


def save(n, r):
    with (root.parent / "results" / (n + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(r[0]))
        w.writeheader()
        w.writerows(r)


def key(r):
    return int(r["batch"]), r["policy"], r["variant"]


runs = {key(r): r for r in read("runs")}
frames = defaultdict(list)
matches = defaultdict(dict)
for r in read("frames"):
    frames[key(r)].append(r)
for r in read("entrants"):
    if r["first_detector_frame"]:
        matches[key(r)][int(r["target_id"])] = int(r["first_detector_frame"])
assert len(runs) == 72 and all(len(f) == 180 for f in frames.values())
assert all(set(m) == {63, 91, 98} for m in matches.values()) and len(matches) == 72


def linfit(x, y):
    xb, yb = mean(x), mean(y)
    slope = sum((u - xb) * (v - yb) for u, v in zip(x, y)) / sum((u - xb) ** 2 for u in x)
    return yb - slope * xb, slope


def model(rows):
    x = [int(row["objects"]) for row in rows[:-1]]
    y = [float(row["predict_ms"]) for row in rows[1:]]
    assert len(x) == 179 and int(rows[119]["frame_index"]) == 120
    a, b = linfit(x, y)
    ym = mean(y)
    r2 = 1 - sum((yi - a - b * xi) ** 2 for xi, yi in zip(x, y)) / sum((yi - ym) ** 2 for yi in y)
    # Chronological check, with independent parameters per replay.
    u, v = linfit(x[:119], y[:119])
    baseline = mean(y[:119])
    err = mean(abs(yi - u - v * xi) for xi, yi in zip(x[119:], y[119:]))
    err0 = mean(abs(yi - baseline) for yi in y[119:])
    return {
        "intercept_ms": a,
        "slope_ms_per_box": b,
        "r2": r2,
        "prefix_intercept_ms": u,
        "prefix_slope": v,
        "tail_count_mae_ms": err,
        "tail_constant_mae_ms": err0,
        "mae_drop_pct": 100 * (1 - err / err0),
    }


out = []
skips = {False: [], True: []}
for (batch, p, v), r in runs.items():
    k = (batch, p, v)
    ref = (batch, "full", v)
    if p == "full":
        continue
    f = frames[k]
    cf = frames[ref]
    full = runs[ref]
    assert all(
        int(x["frame_index"]) == int(z["frame_index"]) == i
        for i, (x, z) in enumerate(zip(f, cf), 1)
    )
    d = [
        float(x["latency_ms"]) - float(z["latency_ms"]) for x, z in zip(f, cf) if x["action"] == "0"
    ]
    skips[v in ("B", "BC", "AB", "ABC")].extend(d)
    H = sum(float(r[t]) for t in ["predict_ms", "gate_ms", "association_ms"])
    net = H + float(full["latency_ms"]) - float(r["latency_ms"])
    if p == "predictive" and v in ["Base", "B", "C", "BC"]:
        assert matches[k] == matches[ref] == {63: 54, 91: 102, 98: 168}
        assert int(r["calls"]) == 60
    a = dict(
        batch=batch,
        policy=p,
        variant=v,
        skips=len(d),
        faster_skips=sum(x < 0 for x in d),
        min_skip_delta_ms=min(d),
        forward_saving_pct=100
        * (1 - float(r["detector_cuda_ms"]) / float(full["detector_cuda_ms"])),
        f1_delta_pp=float(r["f1_pct"]) - float(full["f1_pct"]),
        precision_delta_pp=float(r["precision_pct"]) - float(full["precision_pct"]),
        recall_delta_pp=float(r["recall_pct"]) - float(full["recall_pct"]),
        matched_first_frames=sum(matches[ref][i] == m for i, m in matches[k].items()),
        tracker_ms=H,
        budget_ms=net,
        **model(f),
    )
    for field in ("tp", "fp", "fn"):
        assert all(x[field] == z[field] for x, z in zip(f, cf) if x["action"] == "1")
        for tag, seq in [("tracked", f), ("full", cf)]:
            a[tag + "_on_skips_" + field] = sum(
                int(o[field]) for x, o in zip(f, seq) if x["action"] == "0"
            )
    out.append({k: round(z, 8) if isinstance(z, float) else z for k, z in a.items()})
save("diagnostics", out)
for b, d in skips.items():
    print("B on" if b else "B off", len(d), sum(x < 0 for x in d), min(d), max(d))
for name in ("slope_ms_per_box", "r2", "tail_count_mae_ms", "tail_constant_mae_ms", "mae_drop_pct"):
    v = [a[name] for a in out]
    print(name, "median", median(v), "range", min(v), max(v))
for p in ["predictive", "fixed"]:
    for k in [
        "forward_saving_pct",
        "f1_delta_pp",
        "precision_delta_pp",
        "recall_delta_pp",
        "matched_first_frames",
    ]:
        vals = [r[k] for r in out if r["policy"] == p and r["variant"] in ["Base", "B", "C", "BC"]]
        print(p, k, min(vals), max(vals))
for p in ["full", "fixed", "predictive"]:
    for v in ["Base", "B", "BC"]:
        ms = [float(t["latency_ms"]) for b in (1, 2, 3) for t in frames[b, p, v]]
        print(p, v, "under 66.67", sum(x < 1000 / 15 for x in ms), "range", min(ms), max(ms))
# Table compares the same two execution settings under all three policies.
lines = []
for p in ["full", "fixed", "predictive"]:
    if lines:
        lines.append(r"\addlinespace[2pt]")
    for v in ["Base", "BC"]:
        k = (1, p, v)
        r = runs[k]
        rows = [runs[b, p, v] for b in (1, 2, 3)]
        assert len(set(tuple(matches[b, p, v].values()) for b in (1, 2, 3))) == 1

        def a(name):
            return mean(float(o[name]) for o in rows)

        cells = [
            p.title() if v == "Base" else "",
            v,
            str(int(a("calls"))),
            f"{a('calls') / 1.8:.1f}",
            f"{a('detector_cuda_ms'):.2f}",
            f"{mean(180 / float(o['active_s']) for o in rows):.2f}",
            f"{a('precision_pct'):.2f}",
            f"{a('recall_pct'):.2f}",
            f"{a('f1_pct'):.2f}",
            f"{a('delay_frames'):.2f}",
        ]
        lines.append(" & ".join(cells) + r" \\")
(root / "quality.tex").write_text("\n".join(lines) + "\n")
