<h1 align="center">Predict, Then Inspect</h1>

<p align="center">
  <strong>When Does Adaptive Perception Become More Expensive Than Detection?</strong>
</p>

<p align="center">
  <strong>Bo Kizildag</strong> &nbsp; · &nbsp; <strong>Alex Sun</strong><br>
  Columbia University &nbsp; · &nbsp; COMS 6998 High-Performance Machine Learning<br>
  Team 43 &nbsp; · &nbsp; Fall 2026
</p>

<p align="center">
  <a href="paper/blink.pdf"><strong>Paper</strong></a> &nbsp;·&nbsp;
  <a href="paper/graphical-abstract.png">Graphical abstract</a> &nbsp;·&nbsp;
  <a href="paper/figures">Figures</a> &nbsp;·&nbsp;
  <a href="results">Data and analysis</a> &nbsp;·&nbsp;
  <a href="https://forge.coreweave.com/wandb/as7515-columbia-university/blink">W&amp;B</a>
</p>

**Blink** asks when a video system should detect objects again and when it should track them. On one aerial video, adaptive scheduling cut GPU forward time per input by **65.4–67.4%** across 12 paired FP32 comparisons. Running the detector on every frame still gave the lowest mean end-to-end latency in every setting.

[![Three VisDrone entrants above the detector schedules and the latency comparison for the same 120 skipped frames.](paper/figures/preview/discovery.png)](paper/figures/discovery.pdf)

*Same frames, same decisions, different cost.* With eager FP32 inference, tracking was faster in all three batches on **40 of 120** skipped frames. Uploading 8-bit pixels and converting them on the GPU brought that count to **zero**. Compiling the backbone gave the same pattern, from 38 to zero. Yellow boxes are VisDrone annotations.

## Where the time went

Blink runs Faster R-CNN on the first frame. On subsequent frames the scheduled policies estimate motion with Lucas–Kanade optical flow. **Fixed** refreshes every fourth frame. **Predictive** refreshes when the image changes, track uncertainty rises, or the gap reaches 12 frames. **Full** bypasses the tracker.

[![Blink pipeline showing the CPU tracking and scheduling stages, optional detection on the GPU, and the state carried forward.](paper/figures/preview/pipeline.png)](paper/figures/pipeline.pdf)

With byte uploads and a compiled backbone, Predictive had a tracking and control budget of **11.63 ms** per input to break even with Full. It spent **69.79 ms**. Motion estimation alone took 66.94 ms, more than the entire Full pipeline.

| Policy | Calls / 180 | Forward (ms) | Latency (ms) | GPU board (J) | F1 (%) | Delay (frames) |
|:--|--:|--:|--:|--:|--:|--:|
| Full | 180 | 11.99 | **40.15** | **1.456** | 14.99 | **6.67** |
| Fixed | 45 | **3.06** | 93.02 | 2.927 | **15.49** | 33.00 |
| Predictive | 60 | 4.04 | 98.31 | 3.156 | 15.26 | **6.67** |

Three-batch means for setting **BC** on NVIDIA L4 GPUs. Time and energy are per input, including skips. Delay covers the three confirmed entrants. All policies missed the other 21. [All 24 configurations](results/summary.csv) · [Stage timings](paper/figures/stages.pdf)

**Can the scheduler estimate tracking cost before it runs?** Across 48 tracked replays, the median fitted cost was 7.38 ms per additional box in the previous frame. On the final 60 frames, the count model reduced mean absolute error by a median of 72.6% against a constant predictor. [Cost model and paired latencies](paper/figures/scaling.pdf)

## Why the timing of a call matters

In FP32, Predictive matched Full's first detections at frames 54, 102 and 168 with one-third of the calls. Under mixed precision, a scheduled refresh moved from frame 102 to 101. Full still detected car 91 at frame 102. Predictive first confirmed it at frame 173.

[![Car 91 at entry on frame 94, the adaptive refresh on 101, and the first matches on 102 and 173.](paper/figures/preview/car91.png)](paper/figures/car91.pdf)

*One extra detector call across the replay, 71 frames more delay for this car.* [Compare the schedules](paper/figures/entrant.pdf) · [Inspect all entrant records](results/entrants.csv)

## Reproduce the analysis

The study covers **72 offline replays of one 180-frame VisDrone2019-VID clip**. Three policies, eight detector settings and three batches give 12,960 frame records. Scores cover five vehicle classes. Energy is measured at the GPU board.

Check the published comparisons from a fresh checkout with Python 3.10+ and the standard library.

```bash
python3 results/verify.py
```

- [Results and measurement protocol](results/README.md) covers the CSVs, scoring rules, timing boundaries and [benchmark revision](https://github.com/GodPlaysDice/blink/tree/e5ef24c9535beb9917e119ea875f4d4170d98fb2).
- [Paper and figures](paper/README.md) explains how to rebuild the tables, plots and Overleaf project.
- [Software verification](docs/verification.md) and the [replay guide](docs/reproduction.md) cover `make verify`, `make plan`, live telemetry and rescoring on `main`.

## Citation

```bibtex
@techreport{kizildag2026blink,
  author      = {Kizildag, Bo and Sun, Alex},
  title       = {Predict, Then Inspect: When Does Adaptive Perception Become More Expensive Than Detection?},
  institution = {Columbia University},
  type        = {COMS 6998 Final Project Report},
  year        = {2026},
  url         = {https://github.com/GodPlaysDice/blink}
}
```
