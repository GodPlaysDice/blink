"""Preflight and evidence checks for one independent 46-replay Blink study."""

import argparse
import csv
import hashlib
import json
import math
import tempfile
from pathlib import Path

VARIANTS = ("baseline", "A", "B", "C", "AB", "AC", "BC", "ABC")
POLICIES = ("full", "fixed", "predictive")
QUALITY = ("gt_f1_pilot", "gt_recall_pilot", "new_objects_confirmed_recall_3f")
MISSES = "new_objects_never_confirmed"
P95 = "p95_latency_ms"
MEAN = "mean_latency_ms"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def preflight():
    """Exercise the GPU in a disposable process before downloading the dataset."""
    import torch
    from torch import profiler
    import triton

    require(torch.cuda.is_available(), "CUDA unavailable. Reconnect to an NVIDIA GPU.")
    cc = torch.cuda.get_device_capability()
    print(torch.cuda.get_device_name(), "compute capability", ".".join(map(str, cc)))
    require(cc >= (8, 0), "Triton 3.7.1 supports capability 8.0+. Choose L4 or A100.")
    require(
        profiler.ProfilerActivity.CUDA in profiler.supported_activities(),
        "CUDA profiling unavailable. Check the driver and CUPTI access.",
    )
    print("PyTorch", torch.__version__, "CUDA", torch.version.cuda, "Triton", triton.__version__)
    print(
        "cuDNN allow_tf32",
        torch.backends.cudnn.allow_tf32,
        "matmul precision",
        torch.get_float32_matmul_precision(),
    )
    x = torch.linspace(-2, 2, 4096, device="cuda")
    compiled = torch.compile(lambda v: (v * v + 1).relu(), fullgraph=True)
    actual = compiled(x)
    torch.testing.assert_close(actual, (x * x + 1).relu())
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "probe.json"
        activities = [profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA]
        with profiler.profile(activities=activities) as trace:
            compiled(x)
            torch.cuda.synchronize()
        trace.export_chrome_trace(str(path))
        kernels = sum(
            e.get("cat") == "kernel" and e.get("ph") == "X"
            for e in json.loads(path.read_text())["traceEvents"]
        )
    require(kernels, "No device kernels in trace. Use a GPU runtime with working CUPTI.")
    print("PASS · compiled CUDA arithmetic and kernel capture. Still run all detector checks.")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def load(path):
    return json.loads(path.read_text())


def number(row, key):
    value = row[key]
    if value is None or value == "":
        return None
    x = float(value)
    require(math.isfinite(x), f"Invalid {key}")
    return x


def select(rows):
    """Compare exactly three default-policy development observations."""
    data = {}
    for row in rows:
        b = row["block"]
        if (
            row["group"] != "development"
            or b not in ("baseline", "B", "C")
            or row["policy"] != "predictive"
        ):
            continue
        require(b == row["variant"] and b not in data, "Ambiguous development comparison.")
        data[b] = {k: number(row, k) for k in (*QUALITY, MISSES, P95, MEAN)}
        for k in (P95, MEAN):
            require((data[b][k] or 0) > 0, f"Missing {k} for {b}")
        for k in QUALITY:
            require(data[b][k] is None or 0 <= data[b][k] <= 1, f"Invalid {k}")
    require(set(data) == {"baseline", "B", "C"}, "Missing baseline, B or C.")
    ref = data["baseline"]
    reasons = {}
    for b in ("B", "C"):
        reasons[b] = []
        for k in (*QUALITY, MISSES):
            v, base = data[b][k], ref[k]
            if v is None or base is None:
                reasons[b].append(f"{k} unknown")
            elif v > base if k == MISSES else v < base:
                reasons[b].append(f"{k} worsened")
    kept = [b for b in reasons if not reasons[b]]
    chosen = min(kept, key=lambda b: (data[b][P95], data[b][MEAN], b)) if kept else "B"
    return dict(
        variant=chosen,
        diagnostic_fallback=not kept,
        p95_lower_on_development=data[chosen][P95] < ref[P95],
        quality_flags=reasons,
        development_predictive=data,
    )


def expected(finalist=None):
    keys = {(v, v, p) for v in VARIANTS for p in POLICIES}
    for b, policies in (
        ("controls", ("frame_diff", "uncertainty")),
        ("refresh24", ("predictive",)),
        ("camera", ("predictive",)),
        ("sweep-low", ("fixed", "frame_diff", "uncertainty", "predictive")),
        ("sweep-high", ("fixed", "frame_diff", "uncertainty", "predictive")),
        ("sweep-long", ("fixed",)),
    ):
        keys.update((b, "baseline", p) for p in policies)
    if finalist:
        require(finalist in ("B", "C"), "Expected a single FP32 finalist.")
        keys.update(("heldout", v, p) for v in ("baseline", finalist) for p in POLICIES)
        keys.update(("paced", finalist, p) for p in POLICIES)
    return keys


def verify(rows, finalist=None):
    keys = expected(finalist)
    require(
        len(rows) == len(keys) and {(r["block"], r["variant"], r["policy"]) for r in rows} == keys,
        f"Expected exactly {len(keys)} distinct study slots. Check missing or repeated rows.",
    )
    ids = {r["run_id"] for r in rows}
    require(len(ids) == len(rows) and "" not in ids, "Duplicated or missing run ID.")
    for k in ("gpu_uuid", "git_commit", "checkpoint_hash"):
        require(rows[0][k] and len({r[k] for r in rows}) == 1, f"Inconsistent {k}")
    clips = {}
    for r in rows:
        phase = "heldout" if r["block"] in ("paced", "heldout") else "development"
        require(
            r["operator"] == "Bo"
            and r["frames"] == "180"
            and r["repeat"] == "1"
            and r["group"] == phase,
            "Wrong operator, window length, repeat or phase.",
        )
        require(
            r["input_hash"] and r["input_hash"] == clips.setdefault(phase, r["input_hash"]),
            "Clip changed inside a phase.",
        )
        if r["block"] == "paced":
            fraction = number(r, "paced_deadline_miss_fraction")
            require(fraction is not None and 0 <= fraction <= 1, "Missing paced deadline result.")
    if finalist:
        require(clips["development"] != clips["heldout"], "Expected a second video window.")


def review(folder, stage):
    rows = read_csv(folder / "observations.csv")
    lock = folder / "frozen.json"
    done = stage == "finish"
    require(lock.exists() == done, "Use choose before freezing and finish after paced replay.")
    frozen = load(lock) if done else None
    verify(rows, frozen["variant"] if done else None)
    for name in VARIANTS[1:]:
        smoke = load(folder / f"smoke-{name}" / "complete.json")
        require(
            smoke["variant"] == name and ("B" not in name or smoke["upload_byte_ratio"] == 0.25),
            f"Check the diagnostic for {name}",
        )
    decision = select(rows)
    variant = decision["variant"]
    for name in ["baseline"] if stage == "choose" else ["baseline", variant]:
        base = folder / f"profile-{name}"
        require(load(base / "complete.json")["variant"] == name, f"Profile {name} first.")
    path = folder / "selection.json"
    if stage == "choose":
        temp = path.with_suffix(".part")
        temp.write_text(json.dumps(decision, indent=2, allow_nan=False) + "\n")
        temp.replace(path)
    else:
        require(load(path) == decision, "The saved development decision has changed.")
    if done:
        require(
            frozen["variant"] == variant
            and frozen["commit"] == rows[0]["git_commit"]
            and frozen["development_pair"] == load(folder / "sweep/candidate.json"),
            "Frozen settings differ from the development selection.",
        )
        diffs = read_csv(folder / "heldout/contrasts.csv")
        require(
            len({r["contrast"] for r in diffs}) == len(diffs) == 8,
            "Expected eight held-out contrasts.",
        )
        print("PASS · 37 development + 6 held-out + 3 paced · 46 distinct replays")
        print("Lock SHA-256", hashlib.sha256(lock.read_bytes()).hexdigest())
    else:
        print(json.dumps(decision, indent=2))
        print("Profile" if stage == "choose" else "Ready to freeze", variant)
        if decision["diagnostic_fallback"]:
            print("Diagnostic fallback only. Neither option established quality preservation.")
        if not decision["p95_lower_on_development"]:
            print("No reduction in development Predictive p95 for the selected setting.")
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "choose", "ready", "finish"))
    parser.add_argument("--session", type=Path)
    args = parser.parse_args()
    if args.stage == "preflight":
        return preflight()
    here = Path(__file__).resolve().parent
    base = here if (here / "release.json").is_file() else here.parent / "runs/one-pass"
    sessions = base / "observations"
    folder = args.session or sessions / load(sessions / "active.json")["session"]
    review(folder, args.stage)


if __name__ == "__main__":
    main()
