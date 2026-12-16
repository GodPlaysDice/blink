"""Within-session differences for one pass through the six held-out cells."""

import csv
from itertools import product
from math import fsum, isclose, isfinite
from pathlib import Path

GPU = "gpu_detector_ms_per_frame"
ENERGY = "gpu_joules_per_frame"
METRICS = (
    GPU,
    ENERGY,
    "calls_fraction",
    "mean_latency_ms",
    "p50_latency_ms",
    "p95_latency_ms",
    "offline_effective_fps",
    "cpu_tracking_gate_ms_per_frame",
    "gt_f1_pilot",
    "gt_recall_pilot",
    "new_objects_confirmed_recall_3f",
    "new_objects_never_confirmed",
    "mean_new_object_confirmed_delay_frames",
    "p95_new_object_confirmed_delay_frames",
)
POLICIES = ("full", "fixed", "predictive")
AXES = {"baseline": ("fp32", "eager"), "B": ("uint8", "eager"), "C": ("fp32", "compiled")}


def _number(row, key):
    value = float(row.get(key) or "nan")
    return value if isfinite(value) else None


def _sensor(row):
    if (
        row.get("energy_status") == "measured"
        and row.get("sensor_uuid") == row["gpu_uuid"]
        and row.get("energy_scope") == "gpu_board"
        and row.get("energy_process_check") == "no_foreign_process_observed"
        and (_number(row, ENERGY) or 0) > 0
    ):
        return row.get("energy_method") or row.get("sensor") or None


def _write(path, rows):
    tmp = path.with_suffix(".part")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _load(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        rows = list(reader)
    if (
        len(headers) != len(set(headers))
        or any(None in row or None in row.values() for row in rows)
        or not set(METRICS).issubset(headers)
    ):
        raise ValueError("Expected the original heldout/verified.csv columns")
    ids = {r.get("run_id", "").strip() for r in rows}
    if len(rows) != 6 or len(ids) != 6 or "" in ids:
        raise ValueError("Expected six distinct held-out runs")
    for key in ("gpu_uuid", "input_hash", "git_commit", "checkpoint_hash", "detector_name"):
        if not rows[0].get(key, "").strip() or any(r[key] != rows[0][key] for r in rows):
            raise ValueError("Missing or inconsistent " + key)
    variants = {r.get("variant") for r in rows} - {"baseline"}
    if variants not in ({"B"}, {"C"}):
        raise ValueError("Expected one FP32 finalist, B or C, against baseline")
    opt = variants.pop()
    runs = {(r["variant"], r.get("policy")): r for r in rows}
    if set(runs) != set(product(("baseline", opt), POLICIES)):
        raise ValueError("Incomplete or duplicated held-out cells")
    for (variant, policy), row in runs.items():
        if (
            row.get("group") != "heldout"
            or row.get("block") != "heldout"
            or row.get("repeat") != "1"
            or row.get("frames") != "180"
            or row.get("paced_deadline_miss_fraction") != ""
        ):
            raise ValueError("Expected one unpaced 180-frame held-out pass per cell")
        if (
            row.get("precision") != "fp32"
            or (row.get("upload"), row.get("backbone")) != AXES[variant]
        ):
            raise ValueError(f"Execution settings differ from {variant}")
        for key in (
            "interval",
            "max_refresh",
            "novelty_threshold",
            "uncertainty_threshold",
            "compensate_camera",
        ):
            if not row.get(key) or row[key] != runs["baseline", policy][key]:
                raise ValueError(f"Mismatched {policy} settings for {key}")
        if (_number(row, GPU) or 0) <= 0:
            raise ValueError("Missing positive GPU forward measurements")
        calls = int(row.get("detector_calls") or 0)
        interval = int(row["interval"])
        if (
            interval < 1
            or not 1 <= calls <= 180
            or (policy == "full" and calls != 180)
            or (policy == "fixed" and calls != 1 + 179 // interval)
            or not isclose(_number(row, "calls_fraction") or 0, calls / 180)
        ):
            raise ValueError(f"Unexpected detector-call count or rate for {policy}")
    return opt, runs


def summarize(folder):
    """Write direct differences from this session only. Undefined deltas stay blank."""
    folder = Path(folder)
    opt, runs = _load(folder / "verified.csv")
    pairs = [
        (f"{v} | predictive - full", [(v, "predictive"), (v, "full")]) for v in ("baseline", opt)
    ]
    pairs += [(f"{p} | {opt} - baseline", [(opt, p), ("baseline", p)]) for p in POLICIES]
    pairs += [
        (
            f"interaction | ({opt} - baseline) predictive minus ({opt} - baseline) full",
            [(opt, "predictive"), ("baseline", "predictive"), (opt, "full"), ("baseline", "full")],
        )
    ]
    pairs += [
        (f"{v} | predictive - fixed", [(v, "predictive"), (v, "fixed")]) for v in ("baseline", opt)
    ]
    details = []
    for name, terms in pairs:
        cells = [runs[t] for t in terms]
        methods = {_sensor(r) for r in cells}
        method = methods.pop() if len(methods) == 1 else None
        row = {
            "contrast": name,
            "repeat": 1,
            "energy_method": method,
            "gpu_gap_pct": None,
            "within_5pct": None,
        }
        if terms[0][1] == "predictive" and terms[1][1] == "fixed":
            low, high = sorted(_number(r, GPU) for r in cells)
            gap = 100 * (high / low - 1)
            matched = high <= 1.05 * low
            row.update(gpu_gap_pct=gap, within_5pct=matched)
            print(f"{name} | GPU forward gap {gap:.3f}% | within 5%: {matched}")
        # For the interaction, subtract the change on Full from the change on Predictive.
        for metric in METRICS:
            values = [_number(r, metric) for r in cells]
            valid = None not in values and (metric != ENERGY or method)
            row["delta_" + metric] = (
                fsum(s * y for s, y in zip((1, -1, -1, 1), values)) if valid else None
            )
        details.append(row)
    _write(folder / "contrasts.csv", details)
    print("One pass per setting. The signs follow the order shown in contrasts.csv.")
    print("Blank energy means missing or incompatible telemetry.")
    print("Check GPU cost matching separately for each execution setting and session.")
