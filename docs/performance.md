# HPML profiling and performance controls

## Release measurements

`timings.csv` records one row per input frame. `detect_call_ms` wraps the complete detector call through returned boxes. `detector_wall_ms` measures the forward call on the host clock. `detector_cuda_ms` uses CUDA events. These clocks overlap. The frame processing clock stops when predictions are ready. Paced latency additionally includes any lag behind the declared frame arrival time. Active-loop FPS includes frame journaling. Offline export, scoring and optional rendering have separate totals. The receipt in `status.json` records `run_dataset_wall_s` from entry through artifact writes and checksum verification, immediately before writing the receipt itself.

GPU energy uses the board's cumulative energy counter when available. Otherwise it integrates timestamped power samples with the trapezoidal rule. The same scored sequence window includes all input frames, including propagated ones. Counters and power samples belong to the selected GPU. The measurement excludes warm-up, scoring, and offline video rendering. Save the raw intervals from `metrics.json` alongside the summary.

For each pair with the same workload and compatible sensors, energy per decision is total GPU joules divided by input frame count. Savings are `100 * (1 - candidate_J_per_frame / full_J_per_frame)`. Negative savings mean higher energy use. An unavailable or insufficient reading has no numerical savings. These measurements cover the GPU board. Flight time requires separate aircraft and propulsion measurements.


Our primary dependent variable is *measured resource cost at constrained quality and new-object discovery delay*, not just skipped frame count.

## System execution stages

Frame decode (CPU) → preprocessing (CPU) → host-to-device transfer → detector GPU forward → GPU-to-host prediction conversion/postprocess → persistent tracking/novelty (CPU) → output. Skipped frames still pay CPU read, prediction and gating; these are recorded as independent spans. Timeline boundaries are intentionally conservative and sequential in v0.1; do not assume CPU/GPU overlap.

CUDA launches are asynchronous. `TorchvisionDetector` uses `torch.cuda.Event` around the model forward and a synchronization before reading elapsed GPU time. Separate H2D wall span is synchronously completed. Measured GPU-forward milliseconds do not include device memory residency and should **not** be equated to energy consumption, overall device utilization, or full end-to-end latency. Examine `timings.csv` and GPU traces before interpreting savings.

## Two distinct experiments

1. **Offline throughput:** process input as quickly as possible, record complete wall time and detector CUDA cost per input frame.
2. **Timestamp-paced replay:** `--paced --fps 15` emits frames on a declared arrival cadence; measure arrival-to-result latency, late frames and queued backlog. If frames are late, count them instead of quietly dropping them. Source timestamp is based on declared constant fps unless real timestamps become available.

Do **not** take headline timings with PyTorch Profiler enabled; it perturbs runtime. Use `blink profile` for bottleneck identification, then repeat unprofiled timing after each change. Warm up kernels/model and record GPU, driver, PyTorch, TorchVision, CUDA, decoder, input size, precision, checkpoint hash, code SHA and settings. For statistical comparisons, repeat full runs and aggregate **across independent sequences**, not frames treated as independent samples.

## Before/after optimization protocol

A. Full FP32 baseline measured unprofiled. B. Trace CPU/CUDA and find the largest true end-to-end bottleneck. C. Select **one** change (e.g., resize cache, flow resolution, pinned transfers, synchronization removal or mixed precision). D. Measure isolated before/after end-to-end and kernel times. E. Re-run both fixed and adaptive policies on the same detector implementation. F. Only claim speedup if actual overall time improves within reported variability.

P2 is intentionally unspecified until traces identify a worthwhile optimization. GPU energy requires independent power-time integration; VRAM residency remains when the model stays loaded. A fixed detector call reduction does not itself mean equal FPS, speedup or energy savings.

## Hardware-aware execution study (extension of P2)

The original question remains **when to run the detector**. This additional systems analysis asks **how to execute the same workload efficiently on the available NVIDIA hardware**. It does not introduce a new model, dataset, scheduler, or project objective.

**H0 — characterize the target GPU first.** Record exact GPU and compute capability (SM version), device/host memory, driver, CUDA/PyTorch/TorchVision, precision, frame shape and model checkpoint. Capture Nsight Systems CPU/GPU timelines to locate H2D copies, launch/synchronization gaps, detector kernels, preprocessing, tracking and queueing. Where available, use Nsight Compute *selectively* on a dominant kernel for achieved occupancy, warps/blocks, registers, shared-memory utilization, L1/L2 traffic, memory throughput, Tensor Core activity and limiting stalls. Report counters only when supported by the actual GPU/profiler; cross-generation counters are not automatically comparable.

**H1 — memory and tensor path (candidate, not promised gain).** Compare existing host-side BGR→RGB/FP32 preprocessing and transfers against one measured alternative, such as uint8 H2D + device conversion, reusable buffers or pinned-memory transfer. Account for image conversion, allocations, copies, device synchronization, detector time and complete frame latency. Do not claim cache benefits without traces/counters.

**H2 — predictor placement (conditional extension).** Compare current CPU OpenCV tracking/novelty with a GPU implementation or NVIDIA Optical Flow Accelerator *only if* H0 shows enough predictor overhead and the hardware/software supports the alternative. Include launch overhead, device↔host decision synchronization, state movement, and effect on detector scheduling; avoid assuming a CUDA kernel is faster for the current 160×90 novelty map.

**Kernel design (only if justified):** for an identified expensive custom image/tensor kernel, compare coalescing, 128/256-thread or 2D-tiled grids, register pressure, block occupancy, shared-memory reuse and warp-level reduction. Treat these as tunables, not universal best settings. Avoid modifying detector internals without a clear bottleneck.

**Controlled attribution:** measure (1) B0 original, (2) B0 + chosen hardware optimization, (3) P1 original, and (4) P1 + the *same* optimization (P2). Hold dataset, selected sequences, detector weights, evaluation rules and model precision fixed for the main 2×2 experiment. If precision changes, run FP32/TF32 and AMP experiments as a separate axis and recheck accuracy. Match *actual* GPU work where relevant, not only invocation percentage. Report before/after mean and p95 end-to-end latency, GPU ms/frame, CPU overhead, transfer volume and quality/discovery delay, with repeated runs and sequence-level summaries.

**Priority:** H0 is required as part of initial profiling; H1 is the first potential optimization; H2, custom CUDA kernels, dedicated accelerators and multi-GPU comparison are stretch work **only when measurements justify them**. P2 is a hypothesis until a target-GPU A/B run confirms a benefit. No existing CPU-only CI or synthetic result establishes these hardware gains.
