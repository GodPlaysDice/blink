# Blink midpoint experiment dashboard

**November 22, 2026 · COMS 6998 · Team 43**  
Benchmark revision [`10b6e29`](https://github.com/GodPlaysDice/blink/commit/10b6e290cf9da4de27131ba7f62908d9c4c337fb)

| Experiment | Status | What we established |
|---|---|---|
| Scheduling on a controlled video | Complete | Nine runs on identical annotated frames. We can measure how skipped detector calls affect tracking and discovery. |
| Native detector timing control | Complete | Three CPU runs put a time bound on this architecture and input. The model uses randomly initialized weights. |
| VisDrone2019-VID validation files | Complete | The [data verification job](https://github.com/GodPlaysDice/blink/actions/runs/45060123417/job/137323952973) checked 7 sequences, 2,846 frames and 118,127 annotation rows. |
| Pretrained VisDrone pilot on GCP | Pending | The development and held-out windows, model, policies and comparison protocol are frozen. CUDA time, GPU energy and real-video quality are awaiting measurement. |

## Controlled scheduling experiment

We replayed one generated 200 × 200 color JPEG sequence (`toy_drone_001`, frames 1–24, inclusive), in order, batch size 1. A green car appears at frame 1 and a cyan bus enters at frame 12. The detector segments those colors from decoded uint8 BGR pixels in OpenCV on CPU. We scored the two known classes at IoU 0.50. Each policy received three detector warm-ups on frame 1 before each replay. Replay was unpaced with a nominal 15 frames/s. We disabled video rendering, camera compensation and profiling. The tracker expires predictions after 24 frames.

**Hardware and software.** Apple MacBook Pro Mac16,5, M4 Max with 12 performance and 4 efficiency CPU cores, 48 GB unified memory, macOS 27.2.1 arm64 (26B131), Python 3.11.18, NumPy 2.4.4 and OpenCV 4.13.0. We requested one OpenCV thread. OpenCV reported 16 in each run manifest, so single-thread OpenCV operation is unconfirmed.

**Policies.** B0 calls the detector on every frame. B1 calls it every fourth frame. P1 uses a novelty threshold of 0.04, uncertainty threshold of 0.60 and a maximum refresh interval of 12 frames. Three paired repetitions rotated policy order as shown below. Every row uses the same 24 frames.

| Repeat | Policy | Calls / 24 | Mean processing ms/frame | p95 processing ms/frame | Detector ms/input frame | Tracker + gate ms/input frame | Whole run_dataset (s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | B0 | 24 | 0.288 | 0.302 | 0.1268 | 0.0004 | 0.0884 |
| 1 | B1 | 6 | 1.364 | 1.584 | 0.0330 | 1.1559 | 0.0833 |
| 1 | P1 | 5 | 0.369 | 0.454 | 0.0315 | 0.1507 | 0.0670 |
| 2 | B1 | 6 | 0.197 | 0.291 | 0.0317 | 0.0409 | 0.0474 |
| 2 | P1 | 5 | 0.202 | 0.307 | 0.0266 | 0.0534 | 0.0435 |
| 2 | B0 | 24 | 0.245 | 0.251 | 0.1231 | 0.0003 | 0.0444 |
| 3 | P1 | 5 | 0.205 | 0.316 | 0.0266 | 0.0529 | 0.0429 |
| 3 | B0 | 24 | 0.245 | 0.250 | 0.1234 | 0.0003 | 0.0434 |
| 3 | B1 | 6 | 0.201 | 0.299 | 0.0318 | 0.0401 | 0.0426 |

| Policy | Pilot precision | Pilot recall | Pilot F1 | Post-start entrant first confirmed after | Entrants confirmed / eligible |
|---|---:|---:|---:|---:|---:|
| B0 | 1.000 | 1.000 | 1.000 | 0 frames | 1 / 1 |
| B1 | 1.000 | 0.973 | 0.986 | 1 frame | 1 / 1 |
| P1 | 0.971 | 0.919 | 0.944 | 2 frames | 1 / 1 |

Each quality result repeated identically. P1 skipped 19 of 24 full-baseline detector calls (79.2%). It confirmed the single new entrant a frame later than B1. Quartering detector frequency under B1 also lowered F1. These timing rows retain the slow first B1 repeat. Frame processing covers decode through output readiness. Detector and tracker/gate columns are wall times averaged over every input frame, including skips. Whole-run timing also includes setup inside `run_dataset`, warm-up, prediction export, scoring and receipts. Model construction precedes this clock.

## Native CPU detector timing control

The control used the same machine, fixture, batch, warm-up, repetitions and replay settings described above. We ran full detection with TorchVision 0.26.0 Faster R-CNN MobileNetV3-Large 320 FPN, PyTorch 2.11.0, FP32, CPU, score threshold 0.40, two PyTorch intra-op threads and one inter-op thread. We set the PyTorch RNG seed to 43 and instantiated the 11-output model with no pretrained weights for either backbone or head. Its stored model state was identical across all three repetitions. The three consecutive B0 runs each made 24 scored calls. The model returned zero retained detections in each run, so we use this control strictly to measure execution costs.

| Repeat | Mean processing ms/frame | p95 processing ms/frame | Detector ms/input frame | Detector share of processing | Whole run_dataset (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 48.617 | 49.273 | 48.335 | 99.42% | 1.3985 |
| 2 | 55.122 | 63.396 | 54.849 | 99.50% | 1.5228 |
| 3 | 50.019 | 53.825 | 49.734 | 99.43% | 1.3996 |

Detector share is the sum of detector-call wall times divided by the sum of frame-processing wall times within a run. On this CPU control the median of three such shares was 99.43%. This identifies the detector call as the limiting stage under these conditions. The deployed pretrained model can generate a different number of proposals and output boxes. The GCP GPU, checkpoint, imagery and power sensor each require separate measurement.

## Next runs

| Stage | Input and controls | Decision |
|---|---|---|
| Qualify the GPU | Frames 1–30 of development sequence `uav0000137_00458_v`. Record GPU model, UUID, driver, CUDA stack, software versions and energy sensor availability. Use the COCO_V1 pretrained MobileNetV3-Large 320 FPN detector in FP32, batch 1, threshold 0.40, three warm-ups. | Confirm output traces, comparable board-energy coverage, detector timings and pilot labels. |
| Compare schedules | Frames 1–180 of the same development sequence. Run B0, B1 and P1 in rotating order across three paired repetitions with the same GPU, checkpoint and settings. | Compare board joules per input frame, detector GPU-ms/input frame, processing latency, pilot detection quality and delay for newly arriving objects. |
| Match compute and test generalization | Tune on development frames. Use the fixed-interval sweep for an actual CUDA-forward cost match within 5%. Lock the schedules before using frames 1–180 of `uav0000182_00000_v`. | Report the measured gap and retain unmatched settings as such. Include never-detected entrants and follow up on more sequences. |
| Profile and retest | Capture a separate pipeline trace. Use the dominant measured cost to choose one implementation change and repeat timed runs with profiling off. | Separate scheduling effects from implementation effects in paired B0 and P1 comparisons. |

For an eligible comparison, board energy per decision is the measured GPU-board joules over the active observation window divided by the number of input frames. Savings relative to B0 are `100 × (1 − candidate J/frame ÷ B0 J/frame)`. We have no GPU energy result for these CPU experiments.

[Reference configuration](../configs/reference.yaml) · [Evaluation protocol](experiments.md) · [Timing boundaries and profiler](performance.md) · [Synthetic video generator](../src/blink/synthetic.py) · [Experiment milestones](https://github.com/GodPlaysDice/blink/issues?q=is%3Aissue+is%3Aopen)

<details>
<summary>Run identifiers and checksums</summary>

All 12 bundles completed and their saved quality figures matched independent replay of the saved predictions against the fixture labels. The harvested results and the individual completion receipts have the SHA-256 fingerprints below. Each individual receipt in turn records the hashes of its run outputs.

| Evidence | SHA-256 |
|---|---|
| Fixture input fingerprint | `0b297f9bf2930454a4a83e7ccf6b940467cc378301d07c6693fe3d5926747dc8` |
| Blink source fingerprint | `9538d42340677f2bb0e519ee99191428c229720dbb9216c4c1837948c10c9447` |
| Native control checkpoint | `a6d36a2b97dc69fb9cc2ba61a2b629d89f6eb472eca48fab252ac08e67600b0b` |
| Harvested results JSON | `1403290e28ddc5f982f57343239f684abbb2f38fe90f76b6711ef408a673f50e` |

| Run | Run ID | Completion receipt SHA-256 |
|---|---|---|
| colors-1-full | `2b7f8cdd84274b66bebd2802814f8549` | `ef4d5a69071bad9461e7b89606d5192009249dd275c8767aea9754503d65a7c0` |
| colors-1-fixed | `fe7c1cb6d1f641baa7951feeda9f72a4` | `c1f77ea04783054b7ec653646f9aeaf045e81a1179b4c4a5ec521025657706db` |
| colors-1-predictive | `8e768d99340b42e4b9c3ff0378a0a655` | `f2172c4f5569fe9f7f404a9efd291345ffe124d12eedec34ff59248105d075e5` |
| colors-2-fixed | `20e6aa435910467389ee88bbff9368b3` | `8a491a54c76bc9c5f5318cae3269b29357bb77b3501c81c99315947fbd08a24a` |
| colors-2-predictive | `9210937b91b04735beb13d639e7870d9` | `bcf6fe30d30f541661f6a132741af232a463cb9ac6658cb8af27f4119c12a54e` |
| colors-2-full | `77f1b853732a4186a6cc0481cdacf2de` | `77c631ee8241c250adaa692c5d6cdeeceed4cba3db6438348f6d16ddc0711193` |
| colors-3-predictive | `283e942bd1914694b244ea69bb2e7c98` | `2d4334d214646c7569ea7ed6fc5605f40bb5f41847874f1a3b986678f2008c47` |
| colors-3-full | `775075fa8c3f4bc3a6f5d55f24064e93` | `a0ec58eb779111b8e8fb51a5107e89c7cc1f83451df21d689157cf6f16d479f3` |
| colors-3-fixed | `5f0be5752e314294861633ac44e26e46` | `c3c5e832b29c31c81b928a4d9bbd920f3572bc52aad3b80e514351207dad612b` |
| native-untrained-1-full | `2a259ca240be4633ab105b2cb677595c` | `6542b54c85b55efd7ddbcc2d914f265ed657bdbb50f7b19003721f9afc12e0a9` |
| native-untrained-2-full | `669fe38a6c4d44d1836cb6ab526687f0` | `d70944d8666f39272e531b0db5f031e12daad6ac946e1e39e2c3dddccbc96da1` |
| native-untrained-3-full | `c72485133a794e0f92765ed88672bd5d` | `535f933df25e6f7c2eae4f782d32b0ee23c7679e6bfeabb8defb38a93ba28973` |

</details>
