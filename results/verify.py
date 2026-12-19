"""Recompute the paper's headline comparisons from the archived CSVs. No GPU required."""

import csv
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean, median

BATCHES = ("1", "2", "3")
POLICIES = ("full", "fixed", "predictive")
FP32 = ("Base", "B", "C", "BC")
VARIANTS = FP32 + ("A", "AB", "AC", "ABC")
FIRST = {"63": 54, "91": 102, "98": 168}


def check(condition, message):
    if not condition:
        raise SystemExit(f"Verification failed: {message}")


def read(name):
    with Path(__file__).with_name(f"{name}.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def by_run(name, count, policies=POLICIES):
    grouped = defaultdict(list)
    for row in read(name):
        grouped[row["batch"], row["variant"], row["policy"]].append(row)
    check(grouped.keys() == set(product(BATCHES, VARIANTS, policies)), f"{name}: run keys")
    for key, rows in grouped.items():
        check(len(rows) == count, f"{name}: expected {count} rows for {key}")
    return grouped


def verify_replays(frames):
    runs = {key: rows[0] for key, rows in by_run("runs", 1).items()}
    entrants, confirmed = by_run("entrants", 24), by_run("confirmed", 3)
    savings = []
    for key, rows in frames.items():
        batch, variant, policy = key
        run, full = runs[key], runs[batch, variant, "full"]
        indices = [int(r["frame_index"]) for r in rows]
        check(indices == list(range(1, 181)), f"frame order {key}")
        calls = sum(int(r["action"]) for r in rows)
        check(calls == int(run["calls"]), f"detector calls {key}")
        for metric in ("latency_ms", "detector_cuda_ms"):
            observed = mean(float(r[metric]) for r in rows)
            check(isclose(observed, float(run[metric]), abs_tol=1e-7), f"{metric} {key}")
        if policy != "full":
            check(float(full["latency_ms"]) < float(run["latency_ms"]), f"latency rank {key}")

        hits = [r for r in entrants[key] if r["first_detector_frame"]]
        check(len(hits) == 3 and int(run["missed"]) == 21, f"entrant counts {key}")
        first = {r["target_id"]: int(r["first_detector_frame"]) for r in hits}
        saved = {r["target_id"]: int(r["first_detector_frame"]) for r in confirmed[key]}
        check(first == saved, f"confirmed entrants {key}")
        if policy == "full" or (policy == "predictive" and variant in FP32):
            check(first == FIRST and calls == (180 if policy == "full" else 60), f"discovery {key}")
            if policy == "predictive":
                ratio = float(run["detector_cuda_ms"]) / float(full["detector_cuda_ms"])
                savings.append(100 * (1 - ratio))

    summary = read("summary")
    keys = {(r["variant"], r["policy"]) for r in summary}
    check(len(summary) == len(keys) == 24, "summary size or duplicate variant and policy")
    for row in summary:
        v, p = row["variant"], row["policy"]
        for metric in ("latency_ms", "energy_j", "f1_pct"):
            value = mean(float(runs[b, v, p][metric]) for b in BATCHES)
            check(isclose(value, float(row[metric]), abs_tol=1e-7), f"summary {v} {p} {metric}")
    locations = {(r["target_id"], int(r["frame"])) for r in read("locations")}
    check(FIRST.items() <= locations, "missing first-match annotations")
    low, high = round(min(savings), 1), round(max(savings), 1)
    check((len(savings), low, high) == (12, 65.4, 67.4), "GPU forward savings")
    print("72 replays, 12,960 frame records. Full had the lowest mean latency in all 24 cases.")
    print(f"Predictive saved {low}–{high}% GPU forward time per input across 12 FP32 pairs.")
    print("60 vs 180 calls. First matches on frames 54, 102 and 168. Both missed 21 of 24.")


def verify_skips(frames):
    table = read("matched_skips")
    matched = {int(r["frame"]): r for r in table}
    check(len(matched) == len(table) == 120, "matched skip count")
    totals, wins = [0, 0], [0, 0]
    reductions = []
    for key, records in by_run("diagnostics", 1, ("fixed", "predictive")).items():
        batch, variant, policy = key
        rows, full = frames[key], frames[batch, variant, "full"]
        gaps = {
            i: float(r["latency_ms"]) - float(f["latency_ms"])
            for i, (r, f) in enumerate(zip(rows, full), 1)
            if r["action"] == "0"
        }
        byte_upload = variant in ("B", "BC", "AB", "ABC")
        totals[byte_upload] += len(gaps)
        wins[byte_upload] += sum(gap < 0 for gap in gaps.values())
        if byte_upload:
            check(min(gaps.values()) > 0, f"byte upload gap {key}")
        if policy == "predictive" and variant in FP32:
            check(gaps.keys() == matched.keys(), f"skip indices {key}")
            for i, gap in gaps.items():
                check(rows[i - 2]["objects"] == matched[i]["prior_boxes"], f"prior boxes {key} {i}")
                saved = float(matched[i][f"{variant}_gap_ms_batch{batch}"])
                check(isclose(gap, saved, abs_tol=1e-7), f"skip gap {key} {i}")
        d = records[0]
        drop = 100 * (1 - float(d["tail_count_mae_ms"]) / float(d["tail_constant_mae_ms"]))
        check(isclose(drop, float(d["mae_drop_pct"]), abs_tol=1e-6), f"prediction error {key}")
        reductions.append(drop)

    for variant, expected in zip(FP32, (40, 0, 38, 0)):
        counts = []
        for i, row in matched.items():
            faster = sum(float(row[f"{variant}_gap_ms_batch{b}"]) < 0 for b in BATCHES)
            check(faster == int(row[f"{variant}_faster_batches"]), f"batch count {variant} {i}")
            counts.append(faster)
        check(counts.count(3) == expected, f"consistent wins {variant}")
    check(totals == [3051, 3054] and wins == [1464, 0], "pooled skip results")
    check(round(median(reductions), 1) == 72.6, "median paired prediction error reduction")
    print("Faster in every batch on identical skips: Base 40 → B 0, C 38 → BC 0 (of 120).")
    print("Both schedules combined: 1,464/3,051 faster with FP32 uploads, 0/3,054 with bytes.")
    print(f"Median paired reduction in CPU prediction MAE: {median(reductions):.1f}%.")


if __name__ == "__main__":
    data = by_run("frames", 180)
    verify_replays(data)
    verify_skips(data)
