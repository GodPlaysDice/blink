# Predict, Then Inspect · Bo’s independent study

**Columbia COMS 6998 · Team 43 · Fall 2026**

Can a scheduler reduce per-frame latency while preserving the ability to find newly arriving vehicles? Run one observation per configuration on one GPU. Bo supplies the development results, selects the setting, and locks it before confirmation. No other session or imported decision is required.

[Colab notebook](../notebooks/Blink_Solo.ipynb) · [Interactive HPML lab](Blink_Solo_Lab.html) · [Decision and verification code](../study/solo.py)

The portable notebook and Linux package carry the same [benchmark source](https://github.com/GodPlaysDice/blink/commit/7a4882ee9af65a70bcee1f3d1d4a0cb45a701f8f) plus the independent launcher and checks in this release. The launcher verifies the Git pack and restores it to a private folder. The repository command uses its own checkout revision. Use one route for the entire study.

## Colab run order

Upload **Blink_Solo.ipynb** and choose L4, or A100, before running cell 1. Use a single NVIDIA GPU. The default compiler uses [Triton 3.7.1](https://github.com/triton-lang/triton/blob/v3.7.1/README.md#compatibility), which supports compute capability 8.0 and above. [NVIDIA](https://developer.nvidia.com/cuda/gpus) lists 7.5 for T4, 8.9 for L4 and 8.0 for A100. Four compiled variants account for 12 development replays. Keep the same GPU UUID.

Follow the numbers in the code cell titles. Run one at a time. Tick **execute** when present, leave **retry_incomplete** off for a fresh run and leave downloads on. A new session is only for starting over. Do not use Run all.

| Code cell | Measurement or check | New | Total |
|---|---|---:|---:|
| 1–2 | Restore code, install, verify CUDA NMS, compile a probe, confirm kernel capture and verify data | 0 | 0 |
| 3–4 | Qualify Bo with 3 warm-ups and 30 timed detections. Inspect frames 1, 15 and 30 | 0 | 0 |
| 5 | Full, Fixed K=4, Predictive. Save the first ZIP, GPU model and elapsed time | 3 | 3 |
| 15 | Check and then publish the first 3 records to W&B | 0 | 3 |
| 9 | Check the seven detector variants on eight frames each, early enough to catch stack failures | 0 | 3 |
| 6 | Profile reference Full and Predictive. Read unprofiled stage means separately | 0 | 3 |
| 7 | Frame difference, uncertainty, cap 24 and camera compensation | 4 | 7 |
| 8 | Add nine calibration settings to five existing rows. Inspect the 14-row screen | 9 | 16 |
| 10 | Run A, B, C, AB, AC, BC, ABC for three policies. Save selection.json | 21 | 37 |
| 11–12 | Profile the selected change, record a reason and save frozen.json in the ZIP | 0 | 37 |
| 13 | Base and selected detector on the second video, three policies each | 6 | 43 |
| 14 | Replay the selected detector at 15 fps for each policy. Verify all slots | 3 | 46 |
| 15 | Check and sync the cumulative 46 records, then save the updated ZIP | 0 | 46 |

Both sequences come from [VisDrone2019-VID validation](https://github.com/VisDrone/VisDrone-Dataset). The development clip is uav0000137_00458_v, frames 1–180. The held-out clip is uav0000182_00000_v, frames 1–180. These are 360 distinct source frames and 8,280 measured frame evaluations. The second sequence is held out from tuning for this pilot. No independent test-split claim follows.

## What to look for

- **Input checks.** The first development frame has 2688 × 1512 pixels. The five eligible classes are bicycle, car, truck, bus and motorcycle. Frames 1, 15 and 30 have 62, 62 and 61 eligible annotations. Of 86 distinct class/track pairs, 24 enter after frame 1 and 23 have three frames of follow-up. These are annotation counts. Inspect the detector's actual outputs before going further.
- **Baseline.** Full makes 180 calls. Fixed makes 45 on frames 1, 5, …, 177. Predictive always inspects frame 1, then checks refresh age ≥12, image novelty ≥0.04 or tracker uncertainty ≥0.60. Tracking uses sparse Lucas–Kanade flow with a last-velocity fallback. Measure Predictive calls and CPU cost. Fewer detections need not reduce p95.
- **Quality.** Read pooled five-class F1 and recall at IoU 0.50 alongside confirmed entrant recall within three frames, never-confirmed count and delay among discoveries. A missed entrant has no observed delay. Keep undefined values blank. Use the confirmed post-start metrics, not generic event recall. This is a fixed-cutoff COCO transfer pilot, not official VisDrone mAP.
- **Calibration.** Add Fixed intervals 2, 8 and 16, novelty 0.02 and 0.08 for both Frame difference and Predictive, and uncertainty 0.25 and 1.0 for Uncertainty. The closest Fixed/Predictive pair is eligible when the larger GPU forward time per input is at most 1.05 times the smaller. This budget excludes tracking and transfer. If no pair qualifies, retain reference settings and report actual gaps. Check each held-out detector again.
- **Execution.** A uses CUDA autocast. B sends RGB bytes and converts on the GPU. On development frame 1, B transfers 12,192,768 bytes versus 48,771,072 for FP32. Look for a byte ratio of 0.25 in all B combinations. C compiles only the backbone. Inspect compiler logs and warm-up separately. A nominal FP32 configuration uses no autocast. Record backend math settings from preflight.
- **Timing.** Compare wall-clock p95 end-to-end latency per frame first. CUDA event time per input measures detector forward work normalized over every frame. Detection already contains forward, transfer and conversion. Do not add those again to the outer total. Use the eight-frame traces to identify work and idle gaps. Use the ordinary replay for speed and quality.
- **Finalist.** Before looking at the second clip, compare B and C with the default Predictive baseline. Keep only changes preserving or improving F1, recall and three-frame confirmed recall without increasing never-confirmed count. Missing quality disqualifies a candidate. Rank by lower p95, then mean, then B. If neither qualifies, run B as a diagnostic fallback and disclose why. A slower finalist is possible. Record your observed stage costs and expected mechanism in cell 12. This rule selects a change independently of the calibration pair.
- **Attribution.** Compare Predictive minus Full within each detector, then the selected detector minus Base within each policy. The interaction is the detector change for Predictive minus the detector change for Full. Negative latency differences favor the first side. Check call positions before attributing a change entirely to kernels. The eight signed contrasts reuse six observations.
- **Pacing.** Scheduled arrivals are 66.67 ms apart. Inspect queueing and deadline misses. The final three measurements test only the selected detector. A single pass cannot estimate repeatability. Board energy requires a valid comparable sensor. Flight time, coverage and reaction distance remain modeled scenarios.

## W&B and evidence

Use a private [Weights & Biases project](https://docs.coreweave.com/products/wandb/quickstart) you can write to. Enter the entity from wandb.ai/ENTITY/PROJECT in the **team** field. The default project is **blink-team43**. Use a Colab secret named WANDB_API_KEY or the masked prompt. Keep the key out of source and outputs.

In cell 15 run **Check**, then **Online** after inspecting the destination. Sync after 5 and again after 14. Logging is separate from timing. The ledger skips completed uploads. Use the same destination if you retry. Expect 3 then 46 total per complete session. The logger sends selected configuration, hashes and metrics. Retain the local ZIP for raw journals, traces, verification and recovery.

Unzip your first checkpoint and find observations/<session>/observations.csv, baseline/verified.csv and first-three.png. For each policy the run column locates timings.csv. Later keep sweep/screen.csv, profile-baseline, profile-B or profile-C, selection.json, frozen.json, heldout/contrasts.csv, paced/verified.csv and tracking-online.json. Chapter 8 of the lab reads observations.csv locally, chapter 5 reads timings.csv and chapter 7 reads performance reports.

## GCP or a local Linux NVIDIA host

Use one x86-64 VM with Git, Bash, Python 3.11 or 3.12, a compatible driver, a C/C++ toolchain and working GPU profiling. Extract the solo GCP ZIP and enter Blink_Solo. From a clean repository checkout instead, enter study. Run one command at a time in that directory. Stop at any failure. Setup installs a private environment, verifies the GPU and downloads validation data.

```bash
python3 lab.py setup solo
python3 lab.py qualify Bo
python3 lab.py baseline
python3 lab.py export
```

Check the first three rows before continuing. For the standalone ZIP, files live in observations. In a repository checkout look in ../runs/one-pass/observations. Copy exports off the VM. Use the logging commands below after this checkpoint.

```bash
for v in A B C AB AC BC ABC; do python3 lab.py smoke "$v" || break; done
python3 lab.py profile
python3 lab.py controls
python3 lab.py ablations
python3 lab.py sweep
python3 lab.py export
for v in A B C AB AC BC ABC; do python3 lab.py "$v" || break; done
python3 solo.py choose
python3 lab.py export
```

Use the B or C printed by choose. Inspect the profile, then write your hypothesis. Preserve the frozen selection before confirmation.

```bash
read -r -p "Selected variant (B or C) " finalist
python3 lab.py profile "$finalist"
python3 solo.py ready
read -r -p "Observed stage cost and expected effect " reason
python3 lab.py freeze "$finalist" --reason "$reason"
python3 lab.py export
python3 lab.py heldout
python3 lab.py contrasts
python3 lab.py export
python3 lab.py paced
python3 lab.py summary
python3 solo.py finish
python3 lab.py export
```

Run the following after timing stops at each W&B checkpoint. Use the same private destination. The tracker prompts privately for your key. Export once more to capture the receipt.

```bash
python3 -m venv "$HOME/.blink-tracking"
tracker="$HOME/.blink-tracking/bin/python"
"$tracker" -m pip install wandb==0.31.3
"$tracker" track.py --mode check
read -r -p "W&B workspace slug " entity
"$tracker" track.py --mode online --entity "$entity" --project blink-team43
python3 lab.py export
```

For an interrupted block, verify the previous process has stopped, run `python3 lab.py audit` and retry that same unfinished command with `--retry`. Skip completed blocks. In Colab use **retry_incomplete** for the interrupted step. If only the notebook kernel restarts, rerun cell 1 and inspect the active session. A disconnected VM may lose its disk. Do not combine GPUs to report a complete pass. For a lost runtime preserve partial ZIPs, requalify a new machine and start a separate new pass. To sync an archived session, add `--session /path/to/unzipped/observations/SESSION` to the tracker commands.
