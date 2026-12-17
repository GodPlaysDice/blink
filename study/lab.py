"""Team 43 / Blink. Run one stage at a time. No cloud credentials or uploads."""

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from uuid import uuid4

HERE = Path(__file__).resolve().parent
PACKAGED = (HERE / "release.json").exists()
REPO = HERE / "source" if PACKAGED else HERE.parent
BASE = HERE if PACKAGED else REPO / "runs/one-pass"
RUNS = BASE / "observations"
DATA = REPO / "data/visdrone/val"
PY = REPO / ".venv/bin/python"
if PACKAGED:
    RELEASE = json.loads((HERE / "release.json").read_text())
    SHA, DIGEST = RELEASE["commit"], RELEASE["sha256"]
else:
    SHA = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
VAR = ["baseline", "A", "B", "C", "AB", "AC", "BC", "ABC"]
POL = ["full", "fixed", "predictive"]


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def check(ok, msg):
    if not ok:
        raise SystemExit(msg)


def git(*args, buf=None, where=REPO):
    return subprocess.check_output(["git", "-C", str(where), *args], input=buf).decode().strip()


def restore():
    if not REPO.exists():
        check(PACKAGED, "Use a clean checkout or the packaged study.")
        pack = (BASE / "blink.pack").read_bytes()
        check(
            hashlib.sha256(pack).hexdigest() == DIGEST,
            "The source package checksum failed.",
        )
        with tempfile.TemporaryDirectory(dir=BASE) as work:
            source = Path(work) / "source"
            source.mkdir()
            git("init", "-q", where=source)
            (source / ".git/shallow").write_text(SHA + chr(10))
            git("index-pack", "--stdin", where=source, buf=pack)
            git("checkout", "-q", "--detach", SHA, where=source)
            git("fsck", "--no-dangling", where=source)
            source.rename(REPO)
    check(
        git("rev-parse", "HEAD") == SHA and not git("status", "--porcelain"),
        "Source changed. Use a fresh copy to keep each benchmark reproducible.",
    )


def setup(*, solo=False):
    restore()
    check(
        platform.system() == "Linux" and platform.machine() == "x86_64",
        "Use a Linux x86-64 NVIDIA runtime.",
    )
    check(shutil.which("nvidia-smi"), "Attach an NVIDIA GPU first.")
    subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"], check=True)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHON", None)
    found = False
    for name in ["python3.11", "python3.12", sys.executable]:
        if (
            shutil.which(name)
            and subprocess.call(
                [
                    name,
                    "-c",
                    "import sys,venv,ensurepip;sys.exit(not (3,11,5)<=sys.version_info<(3,13))",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            == 0
        ):
            env["PYTHON"] = name
            found = True
            break
    if not found:
        # Isolate the helper from the notebook kernel and its installed packages.
        folder = BASE / "tools"
        if not (folder / "bin/uv").is_file():
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--target", str(folder), "uv"],
                check=True,
            )
        uv = str(folder / "bin/uv")
        subprocess.run([uv, "python", "install", "3.11"], check=True)
        env["PYTHON"] = subprocess.check_output(
            [uv, "python", "find", "--managed-python", "3.11"], text=True
        ).strip()
    subprocess.run(["bash", "scripts/setup.sh", "gpu"], cwd=REPO, env=env, check=True)
    if solo:
        subprocess.run(
            [str(PY), str(HERE / "solo.py"), "preflight"], cwd=REPO, env=env, check=True
        )
    subprocess.run(
        [str(PY), "-m", "blink", "download", "--split", "val"],
        cwd=REPO,
        env=env,
        check=True,
    )
    check(
        not git(
            "status",
            "--porcelain",
            "--",
            "src/blink",
            "requirements",
            "configs",
            "scripts",
        ),
        "Installation changed a tracked input.",
    )
    print("Ready for qualification.")


def audit(where):
    seen = False
    where = where.resolve()
    files = (
        [where]
        if where.is_file()
        else sorted(
            p
            for p in where.rglob("*.json")
            if p.name in {"qualification.json", "matrix.json", "campaign.json"}
        )
    )
    for path in files:
        try:
            rec = read(path)
        except (OSError, ValueError):
            print("Cannot read", path)
            continue
        if not isinstance(rec, dict):
            continue
        done = rec.get("completed", rec.get("completed_runs"))
        if isinstance(done, list):
            total = rec.get("runs")
            if total is None and (path.parent / "plan.json").is_file():
                total = read(path.parent / "plan.json").get("runs")
            print(
                path,
                rec.get("status", "unknown"),
                str(len(done)) + "/" + str(total or "?"),
                rec.get("group", ""),
            )
            for run in done:
                print("  ", run)
            seen = True
        elif rec.get("status") == "qualified":
            print(path, "qualified", rec.get("frames"), "frames", rec.get("energy_status"))
            seen = True
    if not seen:
        print("No completion records found. Run count unknown.")
    else:
        print(
            "Receipt inventory only. Validate full bundles before analysis. Operator identity comes from the file source."
        )


def export():
    check(RUNS.is_dir(), "No observations folder yet.")
    active = RUNS / "active.json"
    person = read(active).get("operator", "Team43") if active.exists() else "Team43"
    check(person in ("Bo", "Alex", "Team43"), "Unexpected operator.")
    name = (
        "Blink-"
        + person
        + "-1x-"
        + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        + "-"
        + uuid4().hex[:4]
    )
    print(shutil.make_archive(str(BASE / name), "zip", root_dir=BASE, base_dir="observations"))


def plan():
    print("Blink • one pass per setting • " + SHA[:7])
    print("Solo study: setup solo → qualify Bo → baseline (3) → W&B → smoke → profile")
    print("For the separate paired protocol use setup and qualify with your own name.")
    print("controls (2) → ablations (2) → sweep (9 new, 5 reused)")
    print("smoke before each of A, B, C, AB, AC, BC, ABC → 7 × 3 = 21")
    print("Solo: use solo.py choose, profile B or C, then freeze your own selection.")
    print("Paired study only: Alex imports the shared frozen.json.")
    print("heldout (6) → paced (3) → summary → W&B sync → export")
    print("37 development + 6 held-out + 3 paced = 46 per person. Diagnostics excluded.")


def launch():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=[
            "plan",
            "restore",
            "setup",
            "audit",
            "export",
            "qualify",
            "profile",
            "smoke",
            "sweep",
            "controls",
            "ablations",
            "contrasts",
            "freeze",
            "import-freeze",
            "heldout",
            "paced",
            "summary",
        ]
        + VAR,
    )
    parser.add_argument("arg", nargs="?")
    parser.add_argument("--reason", help="Development hypothesis recorded with freeze")
    parser.add_argument(
        "--retry",
        action="store_true",
        help="Resume a stopped measurement block, preserving complete replays",
    )
    args = parser.parse_args()
    s = args.stage
    if s == "audit":
        return audit(Path(args.arg) if args.arg else RUNS)
    if s == "export":
        return export()
    if s == "plan":
        return plan()
    if s == "restore":
        return restore()
    if s == "setup":
        check(args.arg in (None, "solo"), "Use setup or setup solo.")
        return setup(solo=args.arg == "solo")
    restore()
    check(PY.exists(), "Run setup first.")
    if Path(sys.prefix).resolve() != (REPO / ".venv").resolve():
        os.environ.pop("PYTHONPATH", None)
        os.execv(str(PY), [str(PY), str(Path(__file__).resolve()), *sys.argv[1:]])
    arg = str(Path(args.arg).resolve()) if s == "import-freeze" and args.arg else args.arg
    experiment(s, arg, args.reason, args.retry)


def experiment(s, arg, reason=None, retry=False):
    os.chdir(REPO)
    from blink.artifacts import read_bundle, require_unprofiled
    from blink.campaign import _hardware_identity, _row, analyze
    from blink.config import load_config
    from blink.data import window_inventory
    from blink.matrix import MODEL_AXES, VARIANTS
    from blink.policies import Policy
    from blink.rescore import rescore_run

    cfg = load_config(REPO / "configs/reference.yaml")
    # Keep the Git checkout untouched. Every command uses the session protocol.
    cfg["comparison"]["repeats"] = 1
    RUNS.mkdir(parents=True, exist_ok=True)

    def command(*args, log=None):
        print("blink", " ".join(map(str, args)), flush=True)
        argv = [str(PY), "-m", "blink", *map(str, args)]
        if log:
            print("Compiler diagnostics:", log, flush=True)
            with log.open("w") as stream:
                try:
                    raw = subprocess.check_output(argv, cwd=REPO, text=True, stderr=stream)
                except subprocess.CalledProcessError:
                    print(log.read_text(errors="replace")[-2500:])
                    raise
        else:
            raw = subprocess.check_output(argv, cwd=REPO, text=True)
        return json.loads(raw)

    def create(name, *, measurement=False):
        target = session / name
        if target.exists():
            finished = (target / "verified.csv").exists() or (target / "complete.json").exists()
            check(not finished, f"{name} is already complete. Use summary or export.")
            check(retry, f"{name} was started. After it stops, use --retry to resume.")
            if measurement:
                return target
            attempts = session / "attempts"
            attempts.mkdir(exist_ok=True)
            target.rename(attempts / (name + "-" + uuid4().hex[:8]))
        target.mkdir()
        return target

    if s == "qualify":
        check(
            arg in ("Bo", "Alex"),
            "Choose the operator with qualify Bo or qualify Alex.",
        )
        session = RUNS / (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:6]
        )
        session.mkdir()
        save(session / "protocol.json", cfg)
        save(session / "operator.json", {"operator": arg, "protocol": "one-pass-v1"})
        r = command(
            "qualify",
            "--config",
            session / "protocol.json",
            "--out",
            session / "qualification",
        )
        print(
            "Qualified",
            r["environment"]["gpu_name"],
            r["environment"]["gpu_uuid"],
            "| energy",
            r["energy_status"],
            r.get("energy_reason") or "",
        )
        inventory = window_inventory(
            DATA,
            cfg["windows"]["development"][0],
            cfg["model"]["evaluated_visdrone_ids"],
        )
        save(session / "inventory.json", inventory)
        print("Development entrants:", inventory["new_after_start"])
        check(
            inventory["new_after_start"] > 0,
            "No annotated entrants. Check the validation archive and split.",
        )
        save(RUNS / "active.json", {"session": session.name, "operator": arg})
        print(session)
        return
    check((RUNS / "active.json").is_file(), "Qualify this GPU first.")
    session = RUNS / read(RUNS / "active.json")["session"]
    operator = read(session / "operator.json")["operator"]
    check(operator in ("Bo", "Alex"), "Unexpected operator.")
    qual = read(session / "qualification/qualification.json")
    check(
        cfg == read(session / "protocol.json"),
        "Configuration change. Start a separate session.",
    )

    def summary():
        rows = []
        for f in sorted(session.glob("*/verified.csv")):
            with f.open() as stream:
                rows.extend(csv.DictReader(stream))
        if not rows:
            print("No fully verified measurement blocks in this session.")
            return
        check(len({r["run_id"] for r in rows}) == len(rows), "Duplicate run identity.")

        def identity(r):
            return (
                r["group"],
                r["block"] == "paced",
                r["variant"],
                r["policy"],
                r["interval"],
                r["max_refresh"],
                r["compensate_camera"],
                r["novelty_threshold"],
                r["uncertainty_threshold"],
            )

        check(len({identity(r) for r in rows}) == len(rows), "Repeated configuration.")
        check(all(r["repeat"] == "1" for r in rows), "Unexpected repeat.")
        target = session / "observations.csv"
        temp = target.with_suffix(".part")
        with temp.open("w", newline="") as output:
            w = csv.DictWriter(output, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        temp.replace(target)
        print(operator, "· verified 180-frame replays:", len(rows), "/ 46")
        for label, filt in [
            ("Development", lambda r: r["group"] == "development"),
            ("Held-out", lambda r: r["block"] == "heldout"),
            ("Paced", lambda r: r["block"] == "paced"),
        ]:
            print(label, sum(filt(r) for r in rows))
        if s == "summary":
            print(
                "Block / setting / policy | calls | F1 | p95 ms | GPU ms/input | confirmed ≤3f | missed"
            )
            for r in rows:
                print(
                    " / ".join(r[k] for k in ("block", "variant", "policy")),
                    "|",
                    " | ".join(
                        f"{float(r[key]):.4g}" if r[key] != "" else "—"
                        for key in (
                            "detector_calls",
                            "gt_f1_pilot",
                            "p95_latency_ms",
                            "gpu_detector_ms_per_frame",
                            "new_objects_confirmed_recall_3f",
                            "new_objects_never_confirmed",
                        )
                    ),
                )
            print(
                "One observation per setting. Use heldout/contrasts.csv for within-session differences."
            )

    if s == "summary":
        return summary()
    if s == "contrasts":
        from paired import summarize

        return summarize(session / "heldout")
    if s in [
        "baseline",
        "controls",
        "ablations",
        "sweep",
        "profile",
        "smoke",
        *VAR[1:],
    ]:
        check(
            not (session / "frozen.json").exists(),
            "Selection is locked. Keep this session for confirmation.",
        )

    def verify(path, group, conf, variant="baseline"):
        m, man, _ = read_bundle(path)
        require_unprofiled(man)
        check(
            _hardware_identity(man["environment"]) == qual["environment"],
            "GPU or software changed. Keep this session separate and requalify.",
        )
        check(
            man["windows"] == conf["windows"][group] and m["frames"] == 180,
            "Unexpected video window.",
        )
        check(rescore_run(path, DATA)["matches_saved_quality"], "Rescoring mismatch.")
        expected = deepcopy(conf)
        expected["model"].update(dict(zip(MODEL_AXES, VARIANTS[variant])))
        check(man["config"] == expected, "Saved settings differ from this block.")
        check(man["paced"] == conf["run"]["paced"], "Pacing changed.")
        check(
            all(man["model"][k] == expected["model"][k] for k in MODEL_AXES),
            "Unexpected detector settings.",
        )
        policy = next(x for x in conf["policies"] if x["name"] == m["policy"]["name"])
        check(asdict(Policy(**policy)) == m["policy"], "Unexpected policy parameters.")
        check(
            isfinite(m["gpu_detector_ms_per_frame"]) and m["gpu_detector_ms_per_frame"] > 0,
            "Missing positive GPU forward time.",
        )
        row = _row(path, m)
        row["detector_calls"] = m["detector_calls"]
        row["compensate_camera"] = m["policy"]["compensate_camera"]
        row["sensor_uuid"] = m["energy"].get("device_uuid")
        row["energy_scope"] = m["energy"].get("scope")
        if group == "development" and (session / "baseline/verified.csv").exists():
            with (session / "baseline/verified.csv").open() as file:
                anchor = next(csv.DictReader(file))
            check(
                anchor["input_hash"] == man["input_sha256"],
                "Development input differs from the baseline.",
            )

        row.update(
            operator=operator,
            run=str(path.resolve().relative_to(session.resolve())),
            run_id=m["run_id"],
            gpu_uuid=m["environment"].get("gpu_uuid"),
            input_hash=man["input_sha256"],
            git_commit=m["environment"]["git_commit"],
            group=group,
            sensor=m["energy"].get("method"),
            warmup_s=m["warmup_wall_s"],
            precision=man["model"]["precision"],
            upload=man["model"]["upload_dtype"],
            backbone=man["model"]["backbone_mode"],
        )
        return row

    def csvsave(file, rows):
        tmp = file.with_suffix(".part")
        with tmp.open("w", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        tmp.replace(file)

    def batch(folder, prefix, conf, policies, variant, group, block):
        settings = folder / (prefix + "-settings.json")
        if settings.exists():
            check(read(settings) == conf, "A previous attempt used different settings.")
        else:
            save(settings, conf)
        paths = {}
        # A stopped matrix may have complete per-policy bundles. Never run those twice.
        for p in policies:
            existing = []
            for root in [folder / prefix, *folder.glob(prefix + "-resume-*")]:
                path = root / p / variant
                status = path / "status.json"
                if status.is_file() and read(status).get("status") == "complete":
                    existing.append(path)
            check(len(existing) <= 1, "Two saved runs cover the same configuration.")
            if existing:
                paths[p] = existing[0]
                check(
                    verify(paths[p], group, conf, variant)["policy"] == p,
                    "Policy mismatch on resume.",
                )
                print("Keeping completed replay:", block, variant, p, flush=True)
        missing = [p for p in policies if p not in paths]
        if missing:
            job = folder / prefix
            if job.exists():
                job = folder / (prefix + "-resume-" + uuid4().hex[:10])
            flags = [part for p in missing for part in ("--policy", p)]
            command(
                "matrix",
                "--qualification",
                session / "qualification",
                "--config",
                settings,
                "--group",
                group,
                "--run",
                variant,
                "--repeats",
                "1",
                *flags,
                "--out",
                job,
            )
            report = read(job / "matrix.json")
            check(
                report["status"] == "complete"
                and len(report["completed"]) == len(missing)
                and report["repeats"] == 1,
                "Incomplete single-pass matrix.",
            )
            paths.update({p: job / p / variant for p in missing})
        rows = []
        for p in policies:
            row = verify(paths[p], group, conf, variant)
            check(row["policy"] == p, "Unexpected policy.")
            if p == "full":
                check(row["detector_calls"] == 180, "Full should detect on all frames.")
            if p == "fixed":
                k = row["interval"]
                check(
                    row["detector_calls"] == (180 + k - 1) // k,
                    "Unexpected Fixed call count.",
                )
            rows.append(dict(block=block, variant=variant, repeat=1, **row))
        print(block, variant, "·", len(rows), "verified", flush=True)
        return rows, paths

    def measure(name, variants, policies, conf, group="development"):
        folder = create(name, measurement=True)
        rows = []
        for variant in variants:
            results, paths = batch(folder, "r1-" + variant, conf, policies, variant, group, name)
            rows.extend(results)
            analyze([paths[p] for p in policies], folder / f"paired-{variant}.csv")
            if "fixed" in paths and "predictive" in paths:
                try:
                    analyze(
                        [paths["fixed"], paths["predictive"]],
                        folder / f"matched-{variant}.csv",
                        matched_gpu=True,
                        tolerance=0.05,
                    )
                except ValueError as exc:
                    if "tolerance" not in str(exc):
                        raise
                    print("Outside 5% GPU tolerance. Report actual costs for this pair.")
        check(
            len({r["input_hash"] for r in rows}) == 1,
            "Video inputs changed during block.",
        )
        check(len({r["run_id"] for r in rows}) == len(rows), "Repeated run ID.")
        csvsave(folder / "verified.csv", rows)
        if name == "baseline":
            ref = next(r for r in rows if r["policy"] == "full")
            print(
                "Full recall",
                ref["gt_recall_pilot"],
                "| eligible entrants at three frames",
                ref["new_objects_eligible_3f"],
            )
        if name == "heldout":
            from paired import summarize

            summarize(folder)
        summary()

    def saved_path(block, policy, variant="baseline"):
        with (session / block / "verified.csv").open() as source:
            rows = [
                r
                for r in csv.DictReader(source)
                if r["policy"] == policy and r["variant"] == variant
            ]
        check(len(rows) == 1, "Expected one saved run for " + block + "/" + policy)
        path = (session / rows[0]["run"]).resolve()
        check(path.is_relative_to(session.resolve()), "Unexpected saved path.")
        return path

    def completed(name):
        return (session / name / "verified.csv").is_file()

    if s == "baseline":
        return measure("baseline", ["baseline"], POL, cfg)
    if s in ["controls", "ablations", "profile", "smoke", "sweep", *VAR[1:]]:
        check(completed("baseline"), "Run baseline first on this GPU.")
    if s == "ablations":
        for name, change in [
            ("refresh24", {"max_refresh": 24}),
            ("camera", {"compensate_camera": True}),
        ]:
            if completed(name):
                print(name, "already complete.")
                continue
            conf = deepcopy(cfg)
            next(p for p in conf["policies"] if p["name"] == "predictive").update(change)
            measure(name, ["baseline"], ["predictive"], conf)
        return
    if s == "controls":
        return measure("controls", ["baseline"], ["frame_diff", "uncertainty"], cfg)
    if s in VAR[1:]:
        check(
            (session / ("smoke-" + s) / "complete.json").exists(),
            "First run smoke " + s + " on this GPU.",
        )
        return measure(s, [s], POL, cfg)
    if s == "smoke":
        check(arg in VAR[1:], "Choose an execution variant to test.")
        folder = create("smoke-" + arg)
        conf = deepcopy(cfg)
        conf["windows"]["development"][0]["end"] = 8
        save(folder / "settings.json", conf)
        if "C" in arg:
            os.environ["TORCH_LOGS"] = "graph_breaks,recompiles"
        command(
            "matrix",
            "--qualification",
            session / "qualification",
            "--config",
            folder / "settings.json",
            "--policy",
            "full",
            "--run",
            arg,
            "--repeats",
            "1",
            "--out",
            folder / "diagnostic",
            log=(folder / "compiler.log" if "C" in arg else None),
        )
        test = folder / "diagnostic/full" / arg
        metrics, _, _ = read_bundle(test)
        check(
            metrics["detector_calls"] == 8 and rescore_run(test, DATA)["matches_saved_quality"],
            "Smoke test did not verify.",
        )
        ref = saved_path("baseline", "full")

        def samples(path):
            return [
                json.loads(line) for line in (path / "frames.jsonl").read_text().splitlines()[:8]
            ]

        first, second = samples(ref), samples(test)
        diffs = [r["frame_index"] for r, t in zip(first, second) if r["objects"] != t["objects"]]
        ratio = sum(t["timing"]["upload_bytes"] for t in second) / max(
            1, sum(t["timing"]["upload_bytes"] for t in first)
        )
        print("Exact box/score differences on frames", diffs, "| upload byte ratio", ratio)
        if "B" in arg:
            check(ratio == 0.25, "Compact upload failed the byte-count check.")
        save(
            folder / "complete.json",
            {
                "variant": arg,
                "changed_frames": diffs,
                "upload_byte_ratio": ratio,
                "diagnostic": True,
            },
        )
        return
    if s == "profile":
        variant = arg or "baseline"
        check(
            variant in VAR and completed(variant),
            "Profile a completed development variant.",
        )
        folder = create("profile-" + variant)
        conf = deepcopy(cfg)
        conf["model"].update(dict(zip(MODEL_AXES, VARIANTS[variant])))
        save(folder / "settings.json", conf)
        for policy in ("full", "predictive"):
            path = saved_path(variant, policy, variant)
            report = command("performance", path)
            save(folder / (policy + ".json"), report)
            print(policy, report["cohorts"]["all"]["mean_stage_wall_ms"])
            print(
                "Inside detector",
                report["cohorts"]["all"]["mean_detector_stage_wall_ms"],
            )
            trace = command(
                "profile-pipeline",
                "--config",
                folder / "settings.json",
                "--policy",
                policy,
                "--frames",
                "8",
                "--out",
                folder / ("trace-" + policy),
            )
            check(
                _hardware_identity(trace["environment"]) == qual["environment"],
                "Trace GPU or build changed.",
            )
        save(folder / "complete.json", {"variant": variant, "diagnostic": True})
        return
    if s == "sweep":
        check(completed("controls"), "Run controls once before calibration.")
        folder = create("sweep", measurement=True)
        pool = []
        for block, policies in [
            ("baseline", POL),
            ("controls", ["frame_diff", "uncertainty"]),
        ]:
            for p in policies:
                row = verify(saved_path(block, p), "development", cfg)
                check(row["policy"] == p, "Unexpected reference policy.")
                pool.append(dict(block=block, variant="baseline", repeat=1, **row))
        # Full plus default interval and three default thresholds already exist.
        # Run only the other three intervals and six thresholds.
        extra = []
        for label, interval, novelty, uncertainty in [
            ("low", 2, 0.02, 0.25),
            ("high", 8, 0.08, 1.0),
            ("long", 16, None, None),
        ]:
            conf = deepcopy(cfg)
            items = {p["name"]: p for p in conf["policies"]}
            items["fixed"]["interval"] = interval
            policies = ["fixed"]
            if novelty is not None:
                for key in ("frame_diff", "predictive"):
                    items[key]["novelty_threshold"] = novelty
                items["uncertainty"]["uncertainty_threshold"] = uncertainty
                policies += ["frame_diff", "uncertainty", "predictive"]
            fresh, _ = batch(
                folder,
                label,
                conf,
                policies,
                "baseline",
                "development",
                "sweep-" + label,
            )
            extra.extend(fresh)
        pool.extend(extra)
        check(
            len(pool) == len({r["run_id"] for r in pool}) == 14,
            "Incomplete calibration.",
        )
        axes = {
            "fixed": ("interval", "intervals"),
            "frame_diff": ("novelty_threshold", "novelty_thresholds"),
            "uncertainty": ("uncertainty_threshold", "uncertainty_thresholds"),
            "predictive": ("novelty_threshold", "novelty_thresholds"),
        }
        for policy, (field, axis) in axes.items():
            check(
                sorted(r[field] for r in pool if r["policy"] == policy)
                == sorted(cfg["sweep"][axis]),
                "Missing or duplicated calibration setting for " + policy,
            )
        pool = [r.copy() for r in pool]
        full = next(r["gpu_detector_ms_per_frame"] for r in pool if r["policy"] == "full")
        check(
            full > 0 and all(r["gpu_detector_ms_per_frame"] > 0 for r in pool),
            "Invalid GPU timings.",
        )
        for row in pool:
            row["fraction_of_full_gpu_ms"] = row["gpu_detector_ms_per_frame"] / full
            for target in (25, 50, 75):
                row[f"gap_to_{target}pct_points"] = 100 * row["fraction_of_full_gpu_ms"] - target
        csvsave(folder / "screen.csv", pool)
        candidates = []
        for fixed in [r for r in pool if r["policy"] == "fixed"]:
            for pred in [r for r in pool if r["policy"] == "predictive"]:
                a, b = (
                    fixed["gpu_detector_ms_per_frame"],
                    pred["gpu_detector_ms_per_frame"],
                )
                if min(a, b) > 0 and max(a, b) <= 1.05 * min(a, b):
                    candidates.append(
                        (
                            max(a, b) / min(a, b) - 1,
                            fixed["interval"],
                            pred["novelty_threshold"],
                        )
                    )
        result = min(candidates) if candidates else None
        save(folder / "candidate.json", result)
        print(
            "Closest qualifying pair (relative gap, interval, novelty)",
            result or "none. Keep the reference settings and report actual costs.",
        )
        csvsave(folder / "verified.csv", extra)
        print("14 calibration settings · 5 re-used · 9 new")
        return summary()
    lock = session / "frozen.json"
    if s in ("freeze", "import-freeze"):
        # Import into an empty replacement session is the recovery path after a GPU change.
        if s == "freeze" or any(session.glob("*/verified.csv")):
            pending = [
                name
                for name in [*VAR, "controls", "refresh24", "camera", "sweep"]
                if not completed(name)
            ]
            check(
                not pending,
                "Finish development before locking. Missing " + ", ".join(pending),
            )
        check(
            not lock.exists() and not (session / "heldout").exists(),
            "Selection already frozen.",
        )
        if s == "import-freeze":
            check(
                arg and Path(arg).is_file(),
                "Select a frozen.json from a previous session.",
            )
            previous = read(Path(arg))
            arg, matched = previous["variant"], previous["development_pair"]
            check(
                previous.get("protocol") == "one-pass-v1",
                "Use the new single-pass freeze file.",
            )
            check(
                previous["commit"] == SHA and arg in ("B", "C"),
                "Wrong revision or variant.",
            )
            if matched is not None:
                check(
                    len(matched) == 3
                    and 0 <= matched[0] <= 0.050000001
                    and matched[1] in cfg["sweep"]["intervals"]
                    and matched[2] in cfg["sweep"]["novelty_thresholds"],
                    "Invalid calibration pair.",
                )
        else:
            check(
                operator == "Bo",
                "Alex imports Bo’s frozen.json so both confirm the exact same settings.",
            )
            if (session / "selection.json").exists():
                from solo import review

                selected = review(session, "ready")
                check(arg == selected["variant"], "Use the saved single-operator selection.")
            check(
                arg in ("B", "C") and completed("baseline") and completed(arg),
                "Choose a verified single FP32 change, B or C.",
            )
            check(
                reason and reason.strip(),
                "Supply --reason with the profile evidence and expected outcome.",
            )
            check(
                completed("sweep") and (session / "sweep/candidate.json").exists(),
                "Run the development sweep first.",
            )
            candidate = session / "sweep/candidate.json"
            matched = read(candidate) if candidate.exists() else None
        if matched:
            for p in cfg["policies"]:
                if p["name"] == "fixed":
                    p["interval"] = matched[1]
                if p["name"] == "predictive":
                    p["novelty_threshold"] = matched[2]
        if s == "import-freeze":
            check(
                cfg == previous["config"],
                "Settings differ from the frozen development protocol.",
            )
        note = previous["reason"] if s == "import-freeze" else reason.strip()
        save(
            lock,
            {
                "protocol": "one-pass-v1",
                "config": cfg,
                "variant": arg,
                "development_pair": matched,
                "commit": SHA,
                "reason": note,
            },
        )
        print("Save a copy of", lock)
        print("Frozen", arg, "| development pair", matched or "reference settings")
        return
    check(lock.is_file(), "Freeze the finalist on development data first.")
    frozen = read(lock)
    check(frozen.get("protocol") == "one-pass-v1", "Wrong freeze protocol.")
    check(
        frozen["commit"] == SHA and frozen["variant"] in ("B", "C"),
        "Wrong frozen selection.",
    )
    conf = deepcopy(cfg)
    selection = frozen["development_pair"]
    if selection:
        check(
            len(selection) == 3
            and 0 <= selection[0] <= 0.050000001
            and selection[1] in cfg["sweep"]["intervals"]
            and selection[2] in cfg["sweep"]["novelty_thresholds"],
            "Invalid development pair.",
        )
        for policy in conf["policies"]:
            if policy["name"] == "fixed":
                policy["interval"] = selection[1]
            if policy["name"] == "predictive":
                policy["novelty_threshold"] = selection[2]
    check(conf == frozen["config"], "Frozen protocol changed.")
    if s == "heldout":
        return measure("heldout", ["baseline", frozen["variant"]], POL, conf, "heldout")
    if s == "paced":
        check(completed("heldout"), "Finish the unpaced confirmation first.")
        conf["run"]["paced"] = True
        return measure("paced", [frozen["variant"]], POL, conf, "heldout")


if __name__ == "__main__":
    launch()
