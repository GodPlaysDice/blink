# Reproduce a Blink run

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

Keep the qualification run directory printed by the last command. Its report records the actual TorchVision CUDA calls, the GPU identity, driver, energy availability, and input fingerprint. A machine lacking usable board telemetry can still return timing and quality. A GPU energy comparison requires a measured, comparable reading from both paired runs.

## Run the first comparison

```bash
.venv/bin/blink compare --config configs/reference.yaml --dry-run
.venv/bin/blink compare --config configs/reference.yaml --qualification runs/qualify
```

If qualification produced a different path, pass that path. Omitting `--qualification` lets the command qualify the GPU first. The reference comparison runs full detection, fixed every four frames, and predictive dispatch for three rotated repeats. The development window is frames 1 through 180 of `uav0000137_00458_v`. Inspect `plan.json`, `campaign.json`, and `comparison.csv` in the printed campaign directory. Preserve the directory and tag or record the Git commit alongside it. The registered held-out window is on a separate sequence. Use `--group heldout` only with settings already selected on development data.

The `sweep` command evaluates the development calibration grid. For an equal-compute claim, compare the **selected** fixed and predictive run directories with `blink analyze FIXED_RUN PREDICTIVE_RUN --matched-gpu --tolerance 0.05`. The ordinary three-policy comparison reports measured costs and quality differences.

## Watch and independently check a run

In another terminal on the VM, run these commands with the path to one policy's run directory. To open the visual monitor on your laptop, forward port 8765 through your usual SSH or GCP IAP connection, then open `http://127.0.0.1:8765`.

```bash
.venv/bin/blink watch RUN_DIRECTORY
.venv/bin/blink watch RUN_DIRECTORY --once --at 7
.venv/bin/blink validate RUN_DIRECTORY
.venv/bin/blink rescore RUN_DIRECTORY --data data/visdrone/val
```

The viewer reads the incremental trace and source frames. It can be closed and reopened during a run. The slider replays earlier frames. On another machine, pass `--data` to locate the same images. The validator checks completion, artifact hashes, frame IDs and detector-call counts. Rescoring reads saved predictions and independently verifies the inputs and scores. A retry uses a new directory. Incomplete runs remain available for inspection and are excluded from analysis.

Raw datasets, weights, and measurement bundles belong on experiment storage. Git contains their configuration, source identifiers, checks, and measurement code. For metric definitions, see [pilot scoring](pilot_scoring.md) and [performance](performance.md).
