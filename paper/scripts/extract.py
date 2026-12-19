"""Audit original benchmark folders. Run with paths to blink-gcp-dev, -02 and -03, in order.
Accepts flattened copies containing matrix.json, matrix.csv, policy/run files and gpu.csv.
Only the exported analysis tables are required to rebuild the plots or compile the paper.
"""

import csv
import hashlib
import itertools
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

base = Path(__file__).resolve().parents[2] / "results"
pol = ["full", "fixed", "predictive"]
variants = ["Base", "A", "B", "C", "AB", "AC", "BC", "ABC"]


def table(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def doc(p):
    return json.loads(p.read_bytes())


def export(n, rows):
    with (base / n).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def q95(x):
    v = sorted(x)
    ix = 0.95 * (len(v) - 1)
    a = int(ix)
    return v[a] + (ix - a) * (v[a + 1] - v[a])


def match(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-7), (a, b)


assert len(sys.argv) == 4
runs = []
events = []
entrants = []
ids = set()
gpu = set()
codes = set()
signals = []
identities = set()
for b, path in enumerate(sys.argv[1:], 1):
    root = Path(path)
    slug = "gcp-dev" + ("" if b == 1 else f"-0{b}")
    if (root / "runs").exists():
        raw = root / "runs" / slug
        samples = table(root / "results" / (slug + "-gpu.csv"))
    else:
        raw = root
        samples = table(root / "gpu.csv")
    plan = doc(raw / "matrix.json")
    assert plan["status"] == "complete" and plan["runs"] == 24 and len(plan["completed"]) == 24
    assert plan["completed"] == [
        p + "/" + ("baseline" if v == "Base" else v) for p in pol for v in variants
    ]
    matrix = table(raw / "matrix.csv")
    assert len(matrix) == 24 and [r["policy"] + "/" + r["run"] for r in matrix] == plan["completed"]
    for row in matrix:
        name = row["run"]
        p = row["policy"]
        v = "Base" if name == "baseline" else name
        folder = raw / p / name
        status = doc(folder / "status.json")
        for fn in ["manifest.json", "metrics.json", "timings.csv"]:
            assert (
                hashlib.sha256((folder / fn).read_bytes()).hexdigest() == status["files_sha256"][fn]
            ), (b, p, v, fn)
        m = doc(folder / "metrics.json")
        a = doc(folder / "manifest.json")
        ts = table(folder / "timings.csv")
        assert (
            status["status"] == "complete"
            and m["run_id"] == a["run_id"] == status["run_id"]
            and m["run_id"] not in ids
        )
        ids.add(m["run_id"])
        gpu.add(a["gpu_uuid"])
        codes.add(a["source_sha256"])
        assert (
            a["source_sha256"] == "359260c2fabc17d846f13461f9378abd2cc022d697a8dec06666b81d6372be83"
        )
        assert a["environment"] == m["environment"] and a["gpu_name"] == "NVIDIA L4"
        identities.add(
            (
                a["input_sha256"],
                a["checkpoint_hash"],
                a["python"],
                a["torch"],
                a["torchvision"],
                a["gpu_driver"],
                a["opencv_threads"],
                a["torch_threads"],
            )
        )
        assert (
            not a["profiled"]
            and not a["paced"]
            and a["warmup"] == 3
            and a["fps"] == 15
            and m["frames"] == len(ts) == 180
        )
        assert a["windows"] == [{"start": 1, "end": 180, "sequence": "uav0000137_00458_v"}]
        assert all(
            int(t["frame_index"]) == i and t["sequence"] == a["windows"][0]["sequence"]
            for i, t in enumerate(ts, 1)
        )
        assert a["policy"] == m["policy"] == next(z for z in plan["policies"] if z["name"] == p)
        assert all(
            a["model"][k] == row[r]
            for k, r in [
                ("precision", "forward precision"),
                ("upload_dtype", "cpu-> gpu upload"),
                ("backbone_mode", "backbone"),
            ]
        )
        q = m["quality"]
        e = m["energy"]
        new = q["events"]["entrants"]["detector_confirmed"]
        assert (
            e["method"] == "nvml_counter"
            and e["status"] == "measured"
            and e["scope"] == "gpu_board"
            and e["process_check"] == "no_foreign_process_observed"
        )
        t0 = e["intervals"][0]
        assert t0["device_uuid"] == a["gpu_uuid"]
        match((t0["counter_end_mj"] - t0["counter_start_mj"]) / 180000, e["joules_per_frame"])
        sm = [
            r
            for r in samples
            if t0["start_monotonic_s"] <= float(r["monotonic_s"]) <= t0["end_monotonic_s"]
            and r["gpu_uuid"] == a["gpu_uuid"]
        ]

        def avg(key):
            return mean(float(t[key]) for t in ts)

        calls = sum(int(t["action"]) for t in ts)
        assert calls == int(row["detector calls"]) == m["detector_calls"]
        assert all(
            int(t["upload_bytes"])
            == int(t["action"])
            * 2688
            * 1512
            * 3
            * (1 if a["model"]["upload_dtype"] == "uint8" else 4)
            for t in ts
        )
        match(avg("latency_ms"), m["mean_latency_ms"])
        match(row["overall latency"], m["mean_latency_ms"])
        match(q95([float(t["latency_ms"]) for t in ts]), m["p95_latency_ms"])
        match(row["p95 latency"], m["p95_latency_ms"])
        match(2 * q["tp"] / (2 * q["tp"] + q["fp"] + q["fn"]), q["f1"])
        match(row["accuracy"], q["f1"])
        keys = dict(batch=b, policy=p, variant=v)
        out = dict(
            **keys,
            latency_ms=m["mean_latency_ms"],
            p95_ms=m["p95_latency_ms"],
            energy_j=e["joules_per_frame"],
            f1_pct=100 * q["f1"],
            recall_pct=100 * q["recall"],
            precision_pct=100 * q["precision"],
            calls=calls,
            early_pct=100 * new["event_recall_3f"],
            early_n=new["eligible_3f"],
            entrants=new["eligible"],
            missed=new["never_detected"],
            delay_frames=new["mean_detected_delay_frames"],
            gpu_w=float(row["GPU power usage"]),
            active_s=m["active_pipeline_wall_s"],
            warmup_s=m["warmup_wall_s"],
            gpu_samples=len(sm),
            gpu_util_pct=mean(float(x["utilization_pct"]) for x in sm) if sm else 0,
        )
        for name in [
            "decode_ms",
            "predict_ms",
            "gate_ms",
            "association_ms",
            "preprocess_ms",
            "h2d_ms",
            "gpu_input_conversion_ms",
            "detector_cuda_ms",
            "detector_wall_ms",
            "detect_call_ms",
            "post_ms",
        ]:
            out[name] = avg(name)
        for k in ["initial", "max_refresh", "novelty", "uncertainty", "interval", "full"]:
            out[k + "_count"] = sum(t["reason"] == k for t in ts)
        runs.append(out)
        for obj in m["per_sequence_quality"][0]["objects"]:
            if not obj["present_at_clip_start"]:
                entrants.append(
                    {
                        **keys,
                        **{
                            k: obj[k]
                            for k in (
                                "label",
                                "target_id",
                                "first_appearance_frame",
                                "first_output_frame",
                                "first_detector_frame",
                                "detector_delay_frames",
                                "followup_frames",
                            )
                        },
                    }
                )
            if not obj["present_at_clip_start"] and obj["first_detector_frame"] is not None:
                events.append(
                    {
                        **keys,
                        **{
                            k: obj[k]
                            for k in (
                                "label",
                                "target_id",
                                "first_appearance_frame",
                                "first_output_frame",
                                "first_detector_frame",
                                "detector_delay_frames",
                            )
                        },
                    }
                )
        score_rows = m["per_sequence_quality"][0]["per_frame"]
        assert len(score_rows) == len(ts)
        for field in ("tp", "fp", "fn"):
            assert sum(f[field] for f in score_rows) == q[field]
        for t, g in zip(ts, score_rows):
            assert int(t["frame_index"]) == g["frame"]
            signals.append(
                {
                    **keys,
                    **{k: g[k] for k in ("tp", "fp", "fn", "ignored_predictions")},
                    **{
                        k: t[k]
                        for k in (
                            "frame_index",
                            "action",
                            "reason",
                            "novelty_score",
                            "uncertainty_score",
                            "latency_ms",
                            "refresh_age",
                            "decode_ms",
                            "predict_ms",
                            "gate_ms",
                            "association_ms",
                            "preprocess_ms",
                            "h2d_ms",
                            "upload_bytes",
                            "gpu_input_conversion_ms",
                            "detector_cuda_ms",
                            "detector_wall_ms",
                            "detect_call_ms",
                            "post_ms",
                            "objects",
                        )
                    },
                }
            )
assert len(runs) == len(ids) == 72 and len(identities) == 1
print(
    "Verified",
    len(ids),
    "distinct runs. GPU IDs",
    len(gpu),
    "identical environment and inputs",
    identities,
)
print(
    "Counts",
    Counter((r["entrants"], r["early_n"], r["missed"], round(r["early_pct"], 3)) for r in runs),
)


def rounded(row):
    return {k: (round(x, 8) if isinstance(x, float) else x) for k, x in row.items()}


export("runs.csv", [rounded(r) for r in runs])
assert len(entrants) == 72 * 24 and len(events) == 72 * 3
export("entrants.csv", entrants)
export("confirmed.csv", events)
export("frames.csv", signals)
means = []
for p, v in itertools.product(pol, variants):
    rr = [r for r in runs if r["policy"] == p and r["variant"] == v]
    assert len(rr) == 3
    r = {"policy": p, "variant": v}
    r.update(
        {
            key: mean(a[key] for a in rr)
            for key in runs[0]
            if key not in ("batch", "policy", "variant")
        }
    )
    r["sd_ms"] = stdev(a["latency_ms"] for a in rr)
    means.append(rounded(r))
export("summary.csv", means)
