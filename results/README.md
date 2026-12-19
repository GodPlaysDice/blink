# Blink experimental results

[Paper](../paper/blink.pdf) · [24 configurations](summary.csv) · [72 replays](runs.csv) · [12,960 frame records](frames.csv) · [Experiment dashboard](https://forge.coreweave.com/wandb/as7515-columbia-university/blink)

The report uses the three completed L4 batches that Alex Sun collected in `blink-gcp-dev`, `blink-gcp-dev-02` and `blink-gcp-dev-03`. The development and qualification runs are separate. W&B access is optional. For metrics with one value per run, use the run summary in W&B or the CSVs here.

## Check the measurements

Run this from the repository root with Python 3.10 or later. It reads the CSVs without downloading anything or changing files.

```bash
python3 results/verify.py
```

The checker matches every skip to full detection at the same frame index, batch and detector setting. It checks the timing and discovery comparisons, the aggregate table and the paired reductions in prediction error. [Rebuild the fits, tables and figures](../paper/README.md) to inspect how they were computed.

| Input path | Eager FP32 | Compiled FP32 |
|---|---:|---:|
| CPU converts pixels, GPU receives FP32 | 40 / 120 | 38 / 120 |
| GPU receives bytes and converts pixels | 0 / 120 | 0 / 120 |

Each cell counts the same 120 source frames skipped by Predictive. A frame counts only when skipping beat Full in **all three batches**. The pooled comparison in Figure 7 uses a different denominator. It counts each skip in each replay across both scheduled policies and both inference precisions. With FP32 uploads, 1,464 of 3,051 skips were faster. With byte uploads, 0 of 3,054 were faster.

## Experimental design

All replays use frames 1–180 of `uav0000137_00458_v` from [VisDrone2019-VID validation](../docs/data.md). The detector is TorchVision Faster R-CNN MobileNetV3-Large 320 FPN with COCO_V1 weights and a 0.40 score threshold.

| Axis | Values |
|---|---|
| Schedule | Full every frame, Fixed every fourth frame, Predictive on novelty ≥ 0.04, uncertainty ≥ 0.60 or a gap of 12 frames |
| Base | Eager FP32 inference and FP32 uploads |
| A | CUDA autocast for eligible forward operations |
| B | Transfer RGB bytes, then cast and scale on the GPU |
| C | Compile the backbone and feature pyramid |
| Combinations | Base, A, B, C, AB, AC, BC, ABC under each schedule |
| Platform | Google Cloud g2-standard-4, 4 vCPUs, 16 GB host RAM, NVIDIA L4 with 24 GB |
| Software | Python 3.12.3, PyTorch 2.13.0, TorchVision 0.28.0, CUDA 12.6, OpenCV 4.11.0 |
| Execution | One frame at a time, three warm-up calls excluded, no pacing, 24 settings per batch |

The first batch ran on one L4 and the next two shared a second L4. Each batch ran Full, Fixed and Predictive in that order. Repetition measures variation in execution on one clip. Fixed run order can introduce cache or time effects. The policies had different GPU budgets, so the comparison does not establish which policy would perform best at equal cost.

## Reading the tables

Join replay-level records on `batch`, `policy` and `variant`. Add `frame_index` for per-frame records or `target_id` for entrant records. Frame numbers start at one.

| File | Rows | Contents |
|---|---:|---|
| [summary.csv](summary.csv) | 24 | Three-batch means per configuration. `sd_ms` is the sample standard deviation of three latency means. |
| [runs.csv](runs.csv) | 72 | One row per replay with detector calls, scores, timing, power and board energy. |
| [frames.csv](frames.csv) | 12,960 | Action, trigger reason, stage timings, matching counts and output size. `action=1` indicates a detector call. |
| [matched_skips.csv](matched_skips.csv) | 120 | Predictive minus Full latency at identical skipped indices. A negative gap means tracking was faster. |
| [diagnostics.csv](diagnostics.csv) | 48 | One row per scheduled replay with paired timing differences, tracking budgets and CPU cost fits. |
| [entrants.csv](entrants.csv) | 1,728 | All 24 entrants in every replay. A blank first detector frame means the detector never confirmed that entrant. |
| [confirmed.csv](confirmed.csv) | 216 | The three confirmed entrants in each replay, including delay in source frames. |
| [locations.csv](locations.csv) | 6 | VisDrone annotations used in the cropped images in Figures 1 and 9. |

**Time and energy.** End-to-end latency spans decode to output boxes. GPU forward time comes from CUDA events inside that interval, with zero assigned to skips. Both are in milliseconds per input. Some timers enclose others. Summing every column would count work twice. GPU energy is the board counter difference divided by 180, including per-frame record writing and idle gaps. It excludes the host and the rest of the aircraft.

**Detection and discovery.** The [five-class score](../docs/pilot_scoring.md) matches boxes of the same class at IoU ≥ 0.50. F1, recall and precision use percentages. Official VisDrone AP uses a different evaluation. A propagated box can score a match, but discovery requires a fresh detector output. Mean delay covers confirmed entrants only. The three-frame follow-up excludes one entrant first visible on frame 179.

**Tracking model.** Fit CPU prediction time against the previous frame's box count within each tracked replay. The descriptive fit uses frames 2–180. The chronological check fits on 2–120, tests on 121–180 and compares against the training mean. The 72.6% result is the median of 48 paired reductions in mean absolute error.

## Reproduce the detector matrix

The package fingerprint recorded in all 72 manifests matches the Python and HTML files under [`src/blink` at e5ef24c](https://github.com/GodPlaysDice/blink/tree/e5ef24c9535beb9917e119ea875f4d4170d98fb2/src/blink). The manifests omit Git commit IDs. The fingerprint establishes equivalence for those files only. The [matrix runner](https://github.com/GodPlaysDice/blink/blob/e5ef24c9535beb9917e119ea875f4d4170d98fb2/src/blink/matrix.py) lives in that revision. The [current comparison guide](../docs/reproduction.md) covers a separate workflow on `main`.

For a fresh GPU replication, use an isolated worktree on a Linux NVIDIA host. These commands start from the repository root and require GPU time and the validation download.

```bash
git fetch origin test_environment
git worktree add --detach ../blink-l4 e5ef24c9535beb9917e119ea875f4d4170d98fb2
cd ../blink-l4
make setup-gpu
make download-val
.venv/bin/blink matrix --dry-run
.venv/bin/blink matrix --out runs/gcp-dev
.venv/bin/blink matrix --out runs/gcp-dev-02
.venv/bin/blink matrix --out runs/gcp-dev-03
```

The dry run lists 24 configurations. Use a fresh output path per batch. Numerical timings depend on the host. The original batches also recorded GPU monitoring logs. The [extraction script](../paper/scripts/extract.py) checks those logs, run receipts and timing files when the original folders are available.

| Manifest field | SHA-256 |
|---|---|
| Source package | `359260c2fabc17d846f13461f9378abd2cc022d697a8dec06666b81d6372be83` |
| Input | `7848c792fbcee6223848023292c54035e8b58d2e340e8a449b11f3898c274b5f` |
| Weights | `907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5` |
