# blink — Predict, Then Inspect

**Columbia University · COMS 6998 High-Performance Machine Learning · Fall 2026**  
**Team 43:** Bo Kizildag (bk2838) and Alex Sun (as7515)

## Independent study

Bo uses the [solo notebook](notebooks/Blink_Solo.ipynb), [Colab and GCP instructions](docs/solo.md) and [interactive HPML lab](docs/Blink_Solo_Lab.html). Download the notebook to upload to Colab. Save the HTML file and open it locally to explore the pipeline and read actual measurements. The notebook embeds [benchmark 7a4882e](https://github.com/GodPlaysDice/blink/commit/7a4882ee9af65a70bcee1f3d1d4a0cb45a701f8f) with the solo launcher.

Use one L4 or A100 for 37 development, 6 held-out and 3 paced replays. The first three runs also serve as the reference row of the detector matrix. Qualification, smoke checks and profiling are separate. Run cells **1–5 → 15 → 9 → 6–8 → 10–14 → 15**. Cell 15 verifies and logs to W&B. Cell 12 freezes the choice from this session alone.

The separate [paired protocol](docs/one_pass.md), [original notebook](notebooks/Blink_One_Pass.ipynb) and [paired lab](docs/Blink_HPML_Lab.html) remain available for sessions using a shared lock. Keep independent studies separate.

## What we're building

We are testing whether a lightweight scene predictor can reduce expensive GPU object-detection calls on aerial video without losing important objects or detecting them too late.

Each video frame follows one of two paths: **run the neural detector**, or **propagate existing object tracks**. The decision uses prediction uncertainty, visual change, and time since the last detector refresh. We compare this against full detection and simpler scheduling baselines.

This is a **systems experiment**: the main question is whether compute saved exceeds the cost of tracking and scheduling. We measure actual GPU time, CPU overhead, detection quality, new-object discovery delay, and end-to-end latency. Our main dataset is **VisDrone2019-VID**.

## Verify the benchmark locally

```bash
make verify
make plan
```

From a clean checkout, this installs the CPU environment, runs the tests, and exercises all five policies on generated frames. Each run is validated and rescored. The plan prints the named clips, model, and order of the three baseline runs. Synthetic output establishes software correctness. Measured VisDrone results require a qualified GPU. The [verification guide](docs/verification.md) describes each release check and the evidence it produces.

After qualification, `blink performance RUN_DIRECTORY` reports where each policy spends time. `blink profile-pipeline` captures the same decision loop across multiple frames. See the [GPU profiling procedure](docs/performance.md) for commands and measurement boundaries.

## Run on Google Cloud or another Linux NVIDIA host

```bash
make setup-gpu
make download-val
make qualify
.venv/bin/blink compare --config configs/reference.yaml --qualification runs/qualify
```

Use the qualification directory printed on your machine. Qualification executes the real detector for three warm-ups and 30 scored frames. The development comparison measures full detection, fixed every fourth frame, and predictive scheduling once each on the same 180 frames. The five-class pilot uses pretrained TorchVision weights. Keep the run bundle and its commit ID with every reported result.

## Benchmark detector optimizations

Start with the same NVIDIA host, dataset and reference config as the policy
comparison. Use a single variant per invocation on a short-lived machine.
The baseline below covers the same three configurations as the reference
comparison. If you already have those results on this GPU, skip the baseline command.

```bash
.venv/bin/blink matrix --dry-run
.venv/bin/blink matrix --qualification runs/qualify --run baseline --out runs/reference
.venv/bin/blink matrix --qualification runs/qualify --run B --out runs/byte-upload
```

Use the directory printed by `qualify`. If you omit `--qualification`, the
matrix qualifies once in its own output directory. It validates the reference
model, data and device before measuring and checks every run against that
environment. A dry run needs neither a GPU nor the dataset.

The reference config sets `comparison.repeats` to 1. The matrix runs each of
eight execution settings under Full, Fixed and Predictive once, for **24 runs**.
Use `--policy` and `--run` to select a subset. Save `--group heldout` for the
frozen comparison.

For separate studies, `--repeats N` overrides the matrix pass count.
Additional passes rotate the policy order and reverse the variant order on
alternate passes.

| Variant | Change from FP32, float upload and eager execution |
| --- | --- |
| A | Automatic mixed precision during the forward pass |
| B | Upload bytes, then convert to normalized FP32 on the GPU |
| C | Compile only the backbone |
| AB, AC, BC, ABC | Combine the indicated changes |

Each job gets a fresh detector. The three reference warm-ups precede latency
and energy measurement. Keep image sizes consistent and check for recompilation
when evaluating C. If a job fails, `matrix.json` marks the batch failed and lists
the completed runs. Preserve the failed attempt and rerun the affected block
in a fresh directory. Keep profiled runs separate.

The CSV now uses the same metric names as `compare`. Each row identifies the
policy, variant, repeat and execution settings. Read the original bundle in
`<matrix directory>/<policy>/<run>` for the per-frame journal and manifest.

| Column | Meaning |
| --- | --- |
| `mean_latency_ms`, `p50_latency_ms`, `p95_latency_ms` | Input to result-ready wall time |
| `gpu_detector_ms_per_frame` | GPU forward time divided by all scored frames |
| `detector_calls`, `calls_fraction` | Scored calls and their fraction of input frames |
| `gt_precision_pilot`, `gt_recall_pilot`, `gt_f1_pilot` | Pilot quality at IoU 0.50 on the configured classes |
| `new_objects_confirmed_recall_3f`, `new_objects_eligible_3f` | Fraction confirmed within three frames and the eligible entrant count. Also reported for 0, 1 and 5 frames. |
| `new_objects_never_confirmed`, `mean_new_object_confirmed_delay_frames` | Missed entrants and conditional delay among confirmed entrants |
| `gpu_board_power_w`, `gpu_joules_per_frame` | Mean board watts and energy per scored input frame. Unavailable readings are blank. |

Only compare energy with a consistent sensor and no observed competing GPU
process. GPU board energy alone cannot establish aircraft battery life.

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
