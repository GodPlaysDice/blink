# blink — Predict, Then Inspect

**Columbia University · COMS 6998 High-Performance Machine Learning · Fall 2026**  
**Team 43:** Bo Kizildag (bk2838) and Alex Sun (as7515)

## What we're building

We are testing whether a lightweight scene predictor can reduce expensive GPU object-detection calls on aerial video without losing important objects or detecting them too late.

Each video frame follows one of two paths: **run the neural detector**, or **propagate existing object tracks**. The decision uses prediction uncertainty, visual change, and time since the last detector refresh. We compare this against full detection and simpler scheduling baselines.

This is a **systems experiment**: the main question is whether compute saved exceeds the cost of tracking and scheduling. We measure actual GPU time, CPU overhead, detection quality, new-object discovery delay, and end-to-end latency. Our main dataset is **VisDrone2019-VID**.

## 1. Get a working run in five minutes

This first check works without an NVIDIA GPU. It installs the small CPU test environment and runs the pipeline on generated video frames.

```bash
git clone https://github.com/GodPlaysDice/blink.git
cd blink
bash scripts/quickstart.sh
```

**Success looks like:** the script exits without errors and writes `runs/synthetic/summary.json`. It exercises **five scheduling policies**, produces per-frame traces, and checks that the pipeline runs end to end. You can inspect the results at `runs/synthetic/<policy>/`.

To generate annotated videos from the test sequence:

```bash
.venv/bin/blink synthetic --out runs/synthetic_visual --video
```

**Important:** synthetic runs are functional checks, **not** VisDrone results or evidence of GPU performance.

## 2. Run the first real-data GPU experiment

**Required:** Linux, an NVIDIA GPU with a compatible driver, Python 3.10–3.13, an internet connection, and enough free disk space. VisDrone validation alone is about **1.49 GB compressed**; extraction, checkpoints, and logs take additional space.

```bash
bash scripts/setup.sh gpu
.venv/bin/blink download --split val
.venv/bin/blink inspect --data data/visdrone/val --preview-count 20
bash scripts/real_gpu_first_run.sh
```

These commands install the research environment, verify CUDA and run the tests, download the official VID validation split, draw ground-truth boxes on 20 frames, then run a 30-frame full-detector GPU pilot.

**Check these outputs:**

- `runs/inspection/` — annotated dataset frames and validation report
- `runs/first_gpu/full/metrics.json` — pilot accuracy, invocation count and runtime summary
- `runs/first_gpu/full/timings.csv` — per-frame CPU/GPU stage timings
- `runs/first_gpu/full/manifest.json` — hardware, software, checkpoint and Git revision

The download can encounter Google Drive quota restrictions. If so, use the official links and extraction instructions in [docs/data.md](docs/data.md). If CUDA setup fails, use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) and rerun the setup checks.

**Do not confuse this first GPU pilot with the final benchmark.** It uses a COCO-pretrained TorchVision model and evaluates only five overlapping VisDrone categories: bicycle, car, truck, bus, and motor. The project's ten-class VisDrone model and official benchmark evaluation still need validation; see [docs/model_validity.md](docs/model_validity.md).

## 3. Run comparisons and generate visuals

After the GPU pilot succeeds:

```bash
# Predictive policy, one sequence / 60 frames
.venv/bin/blink run --data data/visdrone/val --device cuda \
  --policy predictive --limit-sequences 1 --limit-frames 60

# Sweep full, fixed, frame-difference, uncertainty and predictive variants
.venv/bin/blink sweep --data data/visdrone/val --device cuda \
  --limit-sequences 1 --limit-frames 80 --out runs/sweep

# Save an annotated output video during timestamp-paced replay
.venv/bin/blink run --data data/visdrone/val --device cuda \
  --policy predictive --paced --fps 15 --video
```

The `--video` flag writes an annotated MP4 into that run's output directory. Fresh detector boxes and propagated boxes use different colors; the overlay also shows the trigger decision.

A sweep **does not automatically make a matched-compute comparison**. Compare configurations at similar **measured GPU milliseconds per input frame** and use sequence-disjoint development and evaluation data. The exact research protocol is in [docs/experiments.md](docs/experiments.md).

## 4. What is implemented today

| Area | Available now |
| --- | --- |
| Data | VisDrone VID frame/annotation parsing, validation and ground-truth overlays |
| Detector | TorchVision pretrained models, a restricted COCO-to-VisDrone map, optional custom checkpoint loading |
| Prediction | Optical-flow object propagation, track aging and motion fallback |
| Scheduling | **B0:** full; **B1:** fixed interval; **B2:** frame difference; **B3:** uncertainty; **P1:** combined predictive trigger |
| Camera motion | Optional affine-motion compensation for novelty measurement |
| Evaluation | Pilot IoU-based precision/recall/F1, object identity discovery delay, never-detected events |
| Profiling | Stage-level CPU timing, CUDA detector timing, GPU memory and trace capture |
| Outputs | Prediction files, per-frame traces, metrics, manifests and optional annotated videos |
| Quality checks | Unit/integration tests and GitHub Actions CPU synthetic CI |

**Not yet complete:** real-GPU/VisDrone validation; a vetted ten-class detector checkpoint; official VisDrone AP/mAP scoring; compute-matched final results; and **P2**, the profiling-justified optimization. No robotics simulator is integrated. These are research tasks, not completed findings.

## 5. Where things live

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

## 6. What to work on next

Start with [Issue #1 — NVIDIA environment](https://github.com/GodPlaysDice/blink/issues/1), then [Issue #2 — VisDrone data validation](https://github.com/GodPlaysDice/blink/issues/2). The remaining tasks are in [GitHub Issues](https://github.com/GodPlaysDice/blink/issues). Our shared Drive holds the master research roadmap and literature.

Further references: [data](docs/data.md) · [experimental protocol](docs/experiments.md) · [detector validity](docs/model_validity.md) · [performance measurement](docs/performance.md) · [reproduction](docs/reproduction.md) · [papers and simulators](docs/resources.md).

**Working rule:** measure first, keep test sequences separate from tuning sequences, preserve missed-object events, and do not equate fewer detector calls with an end-to-end speedup. Commit code and small configs; keep raw datasets, weights, long profiler traces and large videos outside Git.
