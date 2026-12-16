"""Publish verified Blink measurements after timing. Never load or run a model."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

SDK = "0.31.3"
PROJECT = "blink-team43"
NUMBERS = (
    "detector_calls",
    "call_fraction",
    "gpu_detector_ms_per_frame",
    "cpu_tracking_gate_ms_per_frame",
    "detect_call_ms_per_frame",
    "mean_frame_processing_ms",
    "mean_latency_ms",
    "p50_latency_ms",
    "p95_latency_ms",
    "offline_effective_fps",
    "peak_gpu_memory_mb",
    "paced_deadline_miss_fraction",
    "warmup_wall_s",
    "active_pipeline_wall_s",
)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def details(folder, row, who, gpu):
    where = (folder / row["run"]).resolve()
    require(
        where.is_relative_to(folder)
        and where.parent.parent.parent
        == folder / ("sweep" if row["block"].startswith("sweep-") else row["block"]),
        "Unexpected run path",
    )
    receipt = read(where / "status.json")
    rid = row["run_id"]
    require(
        receipt["status"] == "complete"
        and receipt["run_id"] == rid
        and re.fullmatch("[0-9a-f]{32}", rid),
        "Invalid run receipt",
    )
    for file in ["manifest.json", "metrics.json", "timings.csv", "frames.jsonl"]:
        require(digest(where / file) == receipt["files_sha256"][file], "Modified " + file)
    m = read(where / "metrics.json")
    manifest = read(where / "manifest.json")
    env = m["environment"]
    require(
        m["run_id"] == manifest["run_id"] == rid
        and not manifest.get("profiled")
        and not m.get("profiled"),
        "Expected unprofiled receipts",
    )
    require(
        m["frames"] == 180
        and row["frames"] == "180"
        and row["repeat"] == "1"
        and row["operator"] == who,
        "Use a one-pass session",
    )
    require(manifest["config"]["comparison"]["repeats"] == 1, "Wrong study settings")
    require(
        env == manifest["environment"]
        and all(
            env.get(k) == gpu[k] for k in ("gpu_uuid", "git_commit", "checkpoint_hash", "gpu_name")
        ),
        "Changed GPU, revision or weights",
    )
    require(
        env["device"] == "cuda"
        and env["gpu_uuid"]
        and not env["git_dirty"]
        and env["detector_name"].startswith("torchvision-"),
        "Only clean, qualified CUDA results can be logged",
    )
    require(
        all(row[k] == env[k] for k in ("gpu_uuid", "git_commit", "checkpoint_hash"))
        and row["input_hash"] == manifest["input_sha256"],
        "Unverified run metadata",
    )
    policy = m["policy"]
    require(
        policy == manifest["policy"]
        and row["policy"] == policy["name"]
        and row["variant"] == where.name,
        "Unexpected policy or setting",
    )
    group = row["group"]
    paced = manifest["paced"]
    block = row["block"]
    require(
        group == ("heldout" if block in ("heldout", "paced") else "development")
        and paced == (block == "paced"),
        "Unexpected group",
    )
    require(manifest["windows"] == manifest["config"]["windows"][group], "Unexpected clip")
    window = manifest["windows"][0]
    model = manifest["model"]
    config = dict(
        operator=who,
        gpu=env["gpu_name"],
        revision=env["git_commit"],
        weights_sha256=env["checkpoint_hash"],
        input_sha256=manifest["input_sha256"],
        block=block,
        phase="paced" if paced else group,
        setting=row["variant"],
        policy=policy["name"],
        sequence=window["sequence"],
        first_frame=window["start"],
        last_frame=window["end"],
        precision=model["precision"],
        upload=model["upload_dtype"],
        backbone=model["backbone_mode"],
        score_cutoff=model["score_threshold"],
        paced=paced,
        fps=manifest["fps"],
        frames=m["frames"],
        detector=env["detector_name"],
        torch=env.get("torch"),
        torchvision=env.get("torchvision"),
        cuda=env.get("cuda_version"),
        energy_status=m["energy"]["status"],
    )
    if group == "heldout":
        config["lock_sha256"] = digest(folder / "frozen.json")
    for k in (
        "interval",
        "max_refresh",
        "uncertainty_threshold",
        "novelty_threshold",
        "compensate_camera",
    ):
        config[k] = policy[k]
    values = {k: m[k] for k in NUMBERS}
    values["calls_fraction"] = values.pop("call_fraction")
    quality = m["quality"]
    for k in ("f1", "precision", "recall"):
        values["gt_" + k + "_pilot"] = quality[k]
    events = quality["events"]["entrants"]["detector_confirmed"]
    for h in [0, 1, 3, 5]:
        values[f"new_objects_confirmed_recall_{h}f"] = events[f"event_recall_{h}f"]
        values[f"new_objects_eligible_{h}f"] = events[f"eligible_{h}f"]
    values["new_objects_never_confirmed"] = events["never_detected"]
    for stat in ("mean", "p95"):
        values[stat + "_new_object_confirmed_delay_frames"] = events[
            stat + "_detected_delay_frames"
        ]
    energy = m["energy"]
    if (
        energy["status"] == "measured"
        and energy.get("device_uuid") == gpu["gpu_uuid"]
        and energy.get("scope") == "gpu_board"
        and energy.get("process_check") == "no_foreign_process_observed"
        and energy.get("method")
        and (energy.get("joules_per_frame") or 0) > 0
    ):
        values["gpu_joules_per_frame"] = energy["joules_per_frame"]
        config["energy_method"] = energy["method"]
    metrics = {k: v for k, v in values.items() if v is not None and math.isfinite(v)}
    require(metrics.get("gpu_detector_ms_per_frame", 0) > 0, "No GPU measurement")
    return dict(
        id=rid,
        name="-".join([who, block, row["variant"], policy["name"]]),
        config=config,
        metrics=metrics,
    )


def collect(folder):
    folder = folder.resolve()
    who = read(folder / "operator.json")["operator"]
    q = read(folder / "qualification/qualification.json")
    require(
        who in ("Bo", "Alex") and q["status"] == "qualified",
        "Unknown operator or missing qualification",
    )
    result = []
    for path in sorted(folder.glob("*/verified.csv")):
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                result.append(details(folder, row, who, q["environment"]))
    require(
        0 < len(result) <= 46 and len(result) == len({r["id"] for r in result}),
        "No results or duplicated IDs",
    )
    return result


def sync(folder, entity, project, mode, records, sdk):
    require(
        re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", entity or "")
        and re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", project or ""),
        "Use the team and project names, without a URL",
    )
    require(mode in ("online", "offline"), "Choose online or offline")
    state = folder / ("tracking-" + mode + ".json")
    saved = read(state) if state.exists() else {"team": entity, "project": project, "completed": []}
    require(
        (entity, project) == (saved["team"], saved["project"]),
        "Session was already exported to a different W&B destination.",
    )
    settings = sdk.Settings(
        disable_code=True,
        disable_git=True,
        save_code=False,
        console="off",
        x_disable_meta=True,
        x_disable_stats=True,
        x_disable_machine_info=True,
        silent=True,
    )
    for r in records:
        if r["id"] in saved["completed"]:
            continue
        cfg = r["config"]
        kwargs = dict(
            entity=entity,
            project=project,
            id=r["id"],
            name=r["name"],
            config=cfg,
            group=cfg["operator"] + "-" + folder.name,
            tags=[cfg["operator"], cfg["gpu"], cfg["phase"], cfg["policy"], cfg["setting"]],
            job_type=cfg["phase"],
            mode=mode,
            settings=settings,
            save_code=False,
        )
        if mode == "online":
            kwargs["resume"] = "allow"
        with sdk.init(**kwargs) as run:
            if not run.resumed or run.step == 0:
                run.log(r["metrics"], step=0)
            run.summary.update(r["metrics"])
        saved["completed"].append(r["id"])
        tmp = state.with_suffix(".part")
        tmp.write_text(json.dumps(saved, indent=2))
        tmp.replace(state)
        print("Logged", r["name"], flush=True)
    print("Records for this session", len(saved["completed"]))
    if mode == "online":
        print("Project", f"https://wandb.ai/{entity}/{project}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path)
    parser.add_argument("--entity", default="")
    parser.add_argument("--project", default=PROJECT)
    parser.add_argument("--mode", choices=("check", "offline", "online"), default="check")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    runs = (
        here if (here / "release.json").exists() else here.parent / "runs/one-pass"
    ) / "observations"
    folder = (args.session or runs / read(runs / "active.json")["session"]).resolve()
    records = collect(folder)
    print(len(records), "verified records ready for W&B")
    if args.mode == "check":
        return
    if args.mode == "online" and not os.getenv("WANDB_API_KEY"):
        import getpass

        os.environ["WANDB_API_KEY"] = getpass.getpass("W&B API key (hidden): ")
        require(os.environ["WANDB_API_KEY"], "Missing W&B key")
    import wandb

    require(
        wandb.__version__ == SDK, "Install wandb==" + SDK + " in the separate tracking environment."
    )
    with tempfile.TemporaryDirectory() as tmp:
        if args.mode == "online":
            os.chdir(tmp)
        sync(folder, args.entity, args.project, args.mode, records, wandb)
        wandb.teardown()


if __name__ == "__main__":
    main()
