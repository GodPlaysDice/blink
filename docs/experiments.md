# Research contract (based on submitted proposal and HPML systems specification)

> This document preserves the original plan. The [final paper](../paper/blink.pdf) and [measurement archive](../results/README.md) describe the completed L4 study. The 72 replays cover one clip and three policies. They leave the matched-budget and held-out questions open.

## Hypotheses

- **H1 GPU work:** predictive dispatch reduces *measured* detector GPU milliseconds per input frame compared with full detection.
- **H2 Quality at matched cost:** predictive scheduling retains detection quality and new-object event freshness at least as well as fixed schedules under comparable **measured GPU cost**, not just same number of refreshes.
- **H3 End-to-end cost:** profiling-guided implementation optimization improves wall-clock performance after accounting for CPU predictor/gate overhead.
- **H4 Egomotion (exploratory):** cheap global camera motion compensation suppresses false triggers without causing extra missed new objects.

## Frozen first comparison

The release config names a 180-frame development window and a sequence-disjoint held-out window. Qualification uses the first 30 development frames and three warm-ups. The first campaign compares full, fixed K=4 and predictive, rotating their order over three paired repetitions on the same device. Report board J/input frame, measured GPU ms/input frame, latency, class-restricted pilot scores, and detector-confirmed discovery of post-start entrants. Each repeat is paired with its own full baseline. One development clip establishes behavior on that clip. Broader research conclusions require additional frozen sequences and hardware measurements.

## Required methods

`full` (B0), `fixed` (B1, K=2/4/8/16), `frame_diff` (B2), `uncertainty` (B3), `predictive` (P1). A measured optimization to P1 forms P2, only after identifying real overhead/bottleneck. Do not claim P2 as implemented simply by running AMP without a controlled cross-precision comparison.

## Sequence and threshold discipline

1. Establish class mapping and detector quality on a development sequence subset.
2. Partition by *video sequence*, not random frames. Keep held-out videos untouched during architecture/threshold selection. If val is used for exploratory smoke tests, reserve an independent split (e.g. labeled test-dev) for final evaluations.
3. Sweep thresholds/intervals on dev clips to approach target detector budgets 25%, 50%, 75%; match **measured GPU ms/frame** for any claim about compute efficiency. The development `sweep` grids intervals and thresholds. Use `analyze --matched-gpu` on selected runs to enforce a declared tolerance on measured GPU ms/input frame.
4. Run the frozen policy on held-out sequences; report weighted/unweighted summaries and sequence-cluster uncertainty intervals.
5. Preserve every object missed entirely. Report event detection within 0,1,3,5 frames and mean/percentile delay *conditional on discovery* separately.
6. Stratify sequences by quiet, dense, fast pan, newly entering objects, occlusion. Show failure cases, not just successes.

## Metrics and validity

`metrics.json` exports pilot class-restricted IoU precision/recall/F1 plus event discovery. Official 10-class AP/mAP requires a true ten-class compatible checkpoint and the official MATLAB VID evaluator. Ignored objects are only approximated in our pilot metrics; do not claim scoring equivalence without independently validating against official output.

Report detector-call fraction, GPU model-forward ms/frame, CPU tracker+gate ms/frame, end-to-end processing latency mean/p95, offline FPS, paced replay missed deadlines and object-event metrics. Raw frame traces and configs are the primary evidence.

## Known limitations to resolve

- COCO-trained pretrained weights mismatch VisDrone categories and aerial appearance.
- Sparse Lucas–Kanade tracking estimates translation from image features. With too few usable features it reuses the last velocity. A detector refresh updates that velocity using the change in box center divided by the elapsed frames. Camera motion and occlusion can still cause drift.
- New objects cannot be invented by an old track; require novelty/current-frame evidence or refresh.
- RANSAC camera-motion compensation can be fooled by dominant moving foreground.
- Complete CUDA system time, H2D, profiler attribution and memory need actual target-GPU verification.
- Reported class-restricted pilot F1 is not official VisDrone mAP.

## Results required for report

1. Actual GPU cost vs GT quality frontier for B0/B1/B2/B3/P1/P2.
2. Cost vs event discovery within deadline and missed-object counts.
3. End-to-end p50/p95 latency, FPS and paced-replay deadline miss rate.
4. Before/after stage-level profiler evidence for one targeted optimization.
5. Ablations for uncertainty/novelty/refresh age/camera compensation.
6. Evidence-linked demo showing detected vs propagated boxes and trigger timeline.

## Additive hardware-aware comparison for P2

Alongside the existing detector scheduling experiments, use the measured GPU critical path to select **one hardware-aware implementation change**. Preserve original B0/B1/B2/B3/P1 policy definitions and the existing dataset, accuracy, event-delay and fairness requirements.

Run a controlled **2×2**: B0 unoptimized; B0 with the selected optimization; P1 unoptimized; P1 with exactly the same optimization (P2). Compare scheduling effects, hardware-optimization effects, and their interaction. When relevant also run B1 with the optimized implementation. Freeze model weights, resolution, evaluation classes and precision; vary mixed precision as an independently reported experiment, not a hidden change to P2.

**Hardware observations to log:** GPU model/SM capability; operating environment; CPU/GPU time per pipeline stage; H2D and D2H sizes; detector kernels, memory/SM/Tensor Core behavior where hardware profiling supports it; launch and synchronization overhead; peak memory and paced-stream tail latency. Record profiler commands and attach traces separately from unprofiled benchmark outputs. Test CPU vs GPU versus dedicated optical flow only if practical on the chosen hardware; a tiny novelty reduction can be faster on CPU after launch/transfer cost.

**Exit criterion:** P2 must have reproducible before/after *total* runtime measurements and unchanged or explicitly quantified quality. A negative result is acceptable and must be explained. See [performance.md](performance.md).
