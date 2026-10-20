# blink — Predict, Then Inspect

**Team 43 · Columbia COMS 6998 High-Performance Machine Learning · Fall 2026**  
Bo Kizildag (bk2838) · Alex Sun (as7515)

**Question:** Can a lightweight causal scene predictor decide when expensive GPU object detection is worth running, while preserving detection accuracy and timely discovery of new objects?

The project studies **quality-constrained GPU inference scheduling** on VisDrone2019-VID. It is not a new pretrained detector, robot controller, or general-purpose learned world model. The research deliverable is a reproducible CPU/GPU performance and perception-quality comparison against strong scheduling baselines.

## Start here — one-command local correctness check

```bash
git clone https://github.com/GodPlaysDice/blink.git
cd blink
bash scripts/quickstart.sh
```

This creates a local CPU environment if needed and runs five scheduling policies on deterministic generated frames. **These are correctness tests, NOT CUDA performance or VisDrone benchmark results.** Results appear under `runs/synthetic/`.

## Start real GPU research

Requirements: Linux host, NVIDIA GPU, CUDA-capable driver, enough free space for video archives (validation download 1.49 GB compressed, more after extraction). Python 3.10–3.13; internet to obtain Python wheels, pretrained weights, and the official VisDrone archive.

```bash
bash scripts/setup.sh gpu                     # install PyTorch + tooling; verify GPU, run tests
.venv/bin/blink download --split val          # source: official VisDrone Google Drive
bash scripts/real_gpu_first_run.sh            # 30-frame COCO-restricted smoke experiment
```

The first run downloads TorchVision's default COCO-pretrained weights on demand. The detector initially supports **only 5 overlapping VisDrone classes** (bicycle, car, truck, bus, motor), not the benchmark's full 10. The results are a **restricted-class research pilot**, not official VisDrone AP. A verified 10-class TorchVision-compatible checkpoint must be selected before full-benchmark claims (see [`docs/model_validity.md`](docs/model_validity.md)).

Useful follow-on commands:

```bash
.venv/bin/blink doctor
.venv/bin/blink inspect --data data/visdrone/val --preview-count 20
.venv/bin/blink run --data data/visdrone/val --device cuda --policy predictive --limit-sequences 1 --limit-frames 60
.venv/bin/blink sweep --data data/visdrone/val --device cuda --limit-sequences 1 --limit-frames 80 --out runs/sweep
.venv/bin/blink run --data data/visdrone/val --device cuda --policy predictive --paced --fps 15 --video
.venv/bin/blink profile --data data/visdrone/val --device cuda --out runs/torch_trace.json
```

`--limit-sequences 0 --limit-frames 0` processes all selected sequences and frames; this can take considerable GPU time. `sweep` executes a range of policies but **does not guarantee compute-budget matching**; analyze and pair configurations by *measured GPU ms per frame* rather than just call fraction.

## What is actually implemented

| Component | What it does | Evidence / caveat |
|---|---|---|
| VisDrone VID loader | 10-column labels, 1-based frames, GT target IDs, ignored categories | CPU tests; real archive still to be validated |
| Detector adapters | TorchVision COCO subset, optional 10-class custom state dict; toy pixel detector for tests | Real checkpoint accuracy untested |
| Temporal predictor | LK optical flow on tracked ROIs with motion fallback / track expiry | Simple heuristic, may drift under egomotion |
| Scheduling | Full, periodic, frame difference, uncertainty-only, combined predictive | Causal, first-frame and maximum refresh rules |
| Camera motion | RANSAC affine compensation for cheap novelty | Optional ablation; not guaranteed to help |
| Evaluation | Pilot GT-matched precision, recall/F1; identity-based new-object discovery delay; misses | **Not** official mAP; official MATLAB toolkit required |
| Systems measurement | Stage CPU timing, completed CUDA detector forward, CPU+GPU overhead, offline/paced latency | GPU/VisDrone profiling still to run |
| Experiment artifacts | Per-frame traces, predicted boxes, VID TXT exports, manifests and summary JSON | Reproduce actual numbers on target hardware |
| CI | CPU correctness + synthetic integration for every push/PR | No cloud GPU CI; CUDA tested on research GPU |

## Six methods in the research specification

- **B0** full detector every frame.
- **B1** periodic detector every `K` frames + same tracker.
- **B2** cheap frame-difference trigger + same tracker + max refresh.
- **B3** uncertainty-only trigger + same tracker + max refresh.
- **P1** uncertainty + novelty + max refresh; camera compensation ablation.
- **P2** P1 + **one profiling-justified** systems optimization, only after actual GPU measurement; not presumed implemented.

Code supports B0–P1 now. P2 depends on evidence from the target GPU. For scientific comparisons, tune thresholds on sequence-disjoint development clips and freeze decisions before evaluating held-out sequences. Track new-object misses, not only delay among detected objects.

## Key results/files per run

```
runs/<name>/
  metrics.json                 # measured per-run aggregate and environment
  timings.csv                  # every input frame, stage timing and trigger reason
  frames.jsonl                 # actual boxes, labels, confidence and freshness
  manifest.json                # hardware, checkpoint identity, versions, commit
  predictions_visdrone/*.txt   # official VID line layout (not official AP validation)
```

Keep raw data, full trace files, checkpoint binaries, secrets, and video outputs **out of Git**. Put paper links and human-readable results in the team's shared Drive; link Git commit + run manifest to every published figure.

## Where to read next

- [`docs/experiments.md`](docs/experiments.md) — the scientific protocol, baselines, exact evaluation boundaries.
- [`docs/data.md`](docs/data.md) — official archive URLs, splits and annotation format.
- [`docs/model_validity.md`](docs/model_validity.md) — COCO/VisDrone mapping and checkpoint verification.
- [`docs/performance.md`](docs/performance.md) — CUDA timing, latency and profiling hygiene.
- [`docs/resources.md`](docs/resources.md) — research papers, professor links and optional simulators.
- [`docs/reproduction.md`](docs/reproduction.md) — reproducibility and recordkeeping.

**Status as of repo foundation:** CPU synthetic pipeline implemented and tested. No VisDrone GPU speedups, benchmark mAP, or simulator integration are claimed.