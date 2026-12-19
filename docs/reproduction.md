# Reproduce a Blink run

> For the published 72 replays, see the [pinned benchmark revision and matrix commands](../results/README.md#reproduce-the-detector-matrix). The workflow below uses the comparison runner on `main`.

Run these commands from the repository root. The same checkout works on either team's GCP account. The experiment configuration contains no account or VM identifiers.

## Verify the software

```bash
make verify
make plan
```

The first command builds the CPU environment on a fresh checkout and runs the five-policy synthetic fixture. The setup also runs the regression tests. To run those again, use `make test`. The plan command prints the model, exact development frames, policy settings and repeat order without accessing a GPU or starting inference.

## Qualify a Linux NVIDIA machine

Check out the release commit and install the pinned research environment. With the default configuration, this sequence downloads the official VisDrone2019-VID validation archive, verifies its digest, and runs three warm-ups followed by 30 scored frames.

```bash
make setup-gpu
make download-val
make qualify
```

Keep the qualification run directory printed by the last command. Its report records the actual TorchVision CUDA calls, the GPU identity, driver, energy availability, and input fingerprint. A machine lacking usable board telemetry can still return timing and quality. The comparison reports percentage savings when both runs measured energy on the same board with the same method and their process checks observed no other compute processes at the sequence boundaries. When process visibility is unknown, including in older bundles without that record, the CSV retains available board joules per frame and leaves percentage savings blank.

## Run the first comparison

```bash
.venv/bin/blink compare --config configs/reference.yaml --dry-run
.venv/bin/blink compare --config configs/reference.yaml --qualification runs/qualify
```

If qualification produced a different path, pass that path. Omitting `--qualification` lets the command qualify the GPU first. The reference comparison runs full detection, fixed every four frames, and predictive dispatch for three rotated repeats. The development window is frames 1 through 180 of `uav0000137_00458_v`. Inspect `plan.json`, `campaign.json`, and `comparison.csv` in the printed campaign directory. Preserve the directory and tag or record the Git commit alongside it. The registered held-out window is on a separate sequence. Use `--group heldout` only with settings already selected on development data.

The `sweep` command evaluates the development calibration grid. For an equal-compute claim, compare the **selected** fixed and predictive run directories with `blink analyze FIXED_RUN PREDICTIVE_RUN --matched-gpu --tolerance 0.05`. The ordinary three-policy comparison reports measured costs and quality differences.

## Watch and independently check a run

In another terminal on the VM, start the viewer for one policy's run directory. Forward port 8765 through your usual SSH or GCP IAP connection. Both monitors share that port.

```bash
.venv/bin/blink watch RUN_DIRECTORY
```

Open `http://127.0.0.1:8765/` for annotated video. Select **Open telemetry monitor** to open `http://127.0.0.1:8765/telemetry` on a second screen. Both windows follow the latest complete frame independently. To inspect the same moment, pause on a frame and use the link to the other view. Use `#at=7` on either URL to reopen the seventh recorded frame.

The telemetry plots show up to 120 recorded frames of the selected sequence. Detector-call percentage and p95 latency each use a trailing window of up to 30 frames. GPU power shows the latest recorded sensor reading for each frame. Several frames can share one reading, and unavailable readings leave gaps. GPU joules and savings are computed separately over the scored run.

For a short first run, start `.venv/bin/blink watch runs/qualify --wait` before launching `make qualify` in another terminal. On a retry, choose an unused path for both commands. For example, start `blink watch runs/qualify-02 --wait` and then launch `blink qualify --out runs/qualify-02` using the same environment. The monitor leaves the path free for the runner to create.

Use the following commands to check a saved run.

```bash
.venv/bin/blink watch RUN_DIRECTORY --once --at 7
.venv/bin/blink validate RUN_DIRECTORY
.venv/bin/blink rescore RUN_DIRECTORY --data data/visdrone/val
```

The viewer reads the incremental trace and source frames. It can be closed and reopened during a run. The slider replays earlier frames. On another machine, pass `--data` to locate the same images. The validator checks completion, artifact hashes, frame IDs and detector-call counts. Rescoring reads saved predictions and independently verifies the inputs and scores. A retry uses a new directory. Incomplete runs remain available for inspection and are excluded from analysis.

Raw datasets, weights, and measurement bundles belong on experiment storage. Git contains their configuration, source identifiers, checks, and measurement code. For metric definitions, see [pilot scoring](pilot_scoring.md) and [performance](performance.md).
