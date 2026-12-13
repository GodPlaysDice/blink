# blink — Predict, Then Inspect

**Columbia University · COMS 6998 High-Performance Machine Learning · Fall 2026**  
**Team 43:** Bo Kizildag (bk2838) and Alex Sun (as7515)

## What we're building

We are testing whether a lightweight scene predictor can reduce expensive GPU object-detection calls on aerial video without losing important objects or detecting them too late.

Each video frame follows one of two paths: **run the neural detector**, or **propagate existing object tracks**. The decision uses prediction uncertainty, visual change, and time since the last detector refresh. We compare this against full detection and simpler scheduling baselines.

This is a **systems experiment**: the main question is whether compute saved exceeds the cost of tracking and scheduling. We measure actual GPU time, CPU overhead, detection quality, new-object discovery delay, and end-to-end latency. Our main dataset is **VisDrone2019-VID**.

## Verify the benchmark locally

```bash
make verify
make plan
```

From a clean checkout, this installs the CPU environment, runs the tests, and exercises all five policies on generated frames. Each run is validated and rescored. The plan prints the named clips, model, and order of the first nine development runs. Synthetic output establishes software correctness. Measured VisDrone results require a qualified GPU. The [verification guide](docs/verification.md) describes each release check and the evidence it produces.

After qualification, `blink performance RUN_DIRECTORY` reports where each policy spends time. `blink profile-pipeline` captures the same decision loop across multiple frames. See the [GPU profiling procedure](docs/performance.md) for commands and measurement boundaries.

## Run on Google Cloud or another Linux NVIDIA host

```bash
make setup-gpu
make download-val
make qualify
.venv/bin/blink compare --config configs/reference.yaml --qualification runs/qualify
```

Use the qualification directory printed on your machine. Qualification executes the real detector for three warm-ups and 30 scored frames. The development comparison measures full detection, fixed every fourth frame, and predictive scheduling on the same 180 frames over three repetitions. The five-class pilot uses pretrained TorchVision weights. Keep the run bundle and its commit ID with every reported result.

## Benchmark detector optimizations

Use the same NVIDIA environment, dataset and YAML as the policy benchmark.

```bash
.venv/bin/blink matrix --dry-run
.venv/bin/blink matrix
.venv/bin/blink matrix --policy full
.venv/bin/blink matrix --policy predictive --run baseline --run ABC
```

The default runs `full`, `fixed`, and `predictive` once for each of eight detector
variants. A enables AMP for the forward pass. B uploads `uint8` pixels and
converts them to normalized FP32 on CUDA. C compiles only the detector backbone.
The run labels are `baseline`, `A`, `B`, `C`, `AB`, `AC`, `BC`, and `ABC`.
The baseline uses FP32 forward, FP32 upload, and eager execution.

Use repeatable `--policy` and `--run` options to select subsets, `--repeats` for
repeated measurements, and `--group heldout` for held-out clips. Use `--config`
to change the clip windows, pacing, FPS, or warmup consistently across the study.
The reference config uses unpaced replay and three warmup calls. Warmup stays
outside the measured frame latency and energy window. A new shape in a later
clip may trigger compilation during the run, so use a single window or
consistent frame sizes for steady-state comparisons.

Each invocation writes a fresh matrix directory (by default `runs/matrix`).
`matrix.csv` adds one row per completed run. `matrix.json` records the plan and
completion status, and the per-run bundles contain timings, predictions, and
energy details. The CSV uses these definitions:

| Column | Meaning |
| --- | --- |
| overall latency, p95 latency | Mean and 95th percentile input-frame latency in milliseconds |
| boxes | Total output boxes across scored frames, including propagated boxes |
| detector calls | Calls on scored frames, excluding warmup |
| GPU power usage | Average GPU board watts over the scored intervals, calculated as measured joules divided by their total duration. Empty when energy telemetry is unavailable. |
| accuracy | Pilot detection F1 on the configured classes and IoU threshold, on a 0–1 scale |

For individual runs or a pipeline profile, `model.precision` accepts `fp32` or
`amp`, `model.upload_dtype` accepts `fp32` or `uint8`, and
`model.backbone_mode` accepts `eager` or `compiled`.

## Watch, replay, and rescore

```bash
.venv/bin/blink watch RUN_DIRECTORY
.venv/bin/blink validate RUN_DIRECTORY
.venv/bin/blink rescore RUN_DIRECTORY --data data/visdrone/val
```

Open the annotated video at `http://127.0.0.1:8765/`. Select **Open telemetry monitor** for a second window showing detector-call rate, p95 latency, and available GPU power as the run progresses. Both views follow the same recorded decisions. Pause on a frame and open the other view to inspect that moment. On GCP, forward port 8765 over SSH for both windows. Either view also works on completed runs.

See the [reproduction guide](docs/reproduction.md) for the exact commands and the [experiment configuration](configs/reference.yaml) for the named windows and policy settings.

## What is implemented

| Area | Available now |
| --- | --- |
| Data | VisDrone VID frame/annotation parsing, validation and ground-truth overlays |
| Detector | TorchVision pretrained models, a restricted COCO-to-VisDrone map, optional custom checkpoint loading |
| Prediction | Optical-flow object propagation, track aging and motion fallback |
| Scheduling | **B0:** full; **B1:** fixed interval; **B2:** frame difference; **B3:** uncertainty; **P1:** combined predictive trigger |
| Camera motion | Optional affine-motion compensation for novelty measurement |
| Evaluation | Pilot IoU-based precision/recall/F1, object identity discovery delay, never-detected events |
| Profiling | Whole detector and dataset wall time, per-stage CPU/CUDA timing, GPU memory, measured board energy where supported, and profiler traces |
| Outputs | Incremental frame records, timing CSV, pilot scores, input/weight fingerprints, GPU energy samples, completion receipts, live viewing and optional annotated videos |
| Quality checks | CPU and browser regressions, pretrained detector inference, package installation, locked dependency checks and VisDrone archive inspection |

**Not yet complete:** real-GPU/VisDrone validation; a vetted ten-class detector checkpoint; official VisDrone AP/mAP scoring; compute-matched final results; and **P2**, the profiling-justified optimization. No robotics simulator is integrated. These are research tasks, not completed findings.

## Repository layout

```text
src/blink/data.py         # Video and annotation loading
src/blink/detectors.py    # Neural and test detector adapters
src/blink/tracking.py     # Object tracking / prediction
src/blink/policies.py     # Dispatch decisions
src/blink/runner.py       # Frame processing and timing
src/blink/evaluation.py   # Pilot metrics and event delay
src/blink/cli.py          # All blink commands
configs/                 # Experiment configuration
tests/                   # Correctness and integration tests
scripts/                 # Setup and first-run commands
docs/                    # Research protocol, model validity, performance
data/                    # Local datasets (not committed)
runs/                    # Experiment results (not committed)
```

Each run writes `metrics.json`, `timings.csv`, `frames.jsonl`, `manifest.json` and VisDrone-format prediction text files. Videos appear if requested. The standard scoring toolkit is still required before making **official** benchmark claims.

## On Experiments

The [open issues](https://github.com/GodPlaysDice/blink/issues) track outstanding real-data evidence. The [research protocol](docs/experiments.md) defines the five-class pilot, matched-compute analysis, and later profiler-guided optimization.
