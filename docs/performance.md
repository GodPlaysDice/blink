# HPML profiling and performance controls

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
