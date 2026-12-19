# First-week engineering handoff (GitHub issues track ownership)

> This is the original planning checklist. See the [final report](../paper/blink.pdf) and [results](../results/README.md) for the completed study and its scope.

1. Verify Linux NVIDIA GPU, CUDA-capable torch, and dependency snapshot.
2. Download official VID val, inspect complete image/annotation alignment and 20 overlays.
3. Establish B0 on actual drone clips with per-frame CUDA forward and end-to-end timings.
4. Validate COCO restricted five-class accuracy; decide whether to obtain ten-class detector, then freeze checkpoint.
5. Verify GT-matching pilot metrics and independently compare a full-class score with MATLAB toolkit before mAP claims.
6. Profile CPU/CUDA bottleneck and record exact traces.
7. Run B1/B2/B3/P1, tune only on dev, budget-match and evaluate held-out quality/freshness.
8. Implement P2 *after* measured bottleneck motivates one optimization; preserve before/after.

Previous synthetic CPU-only prototype claims require recovering source and reproducing tests; not a replacement for GPU experiments. The repo's new synthetic fixture is built from first principles and carries explicit warnings.
