# Blink · Team 43 single-pass study

**Fall 2026 · COMS 6998**
Bo and Alex each run the entire study once. Use the same release and the same W&B project. Keep GPU sessions separate. Each measured run processes 180 frames. Short functional checks, warm-up calls and profiling traces are diagnostic.

| Step | New runs per operator | Total |
|---|---:|---:|
| Full, Fixed K=4 and Predictive on the development clip | 3 | 3 |
| Frame difference and uncertainty alone | 2 | 5 |
| Predictive with a cap of 24, then with camera compensation | 2 | 7 |
| Complete the 14-setting screen using the five existing defaults | 9 | 16 |
| A, B, C, AB, AC, BC, ABC × Full, Fixed, Predictive | 21 | 37 |
| Two frozen detector settings × three policies on the held-out clip | 6 | 43 |
| Frozen finalist × three policies with scheduled arrivals at 15 fps | 3 | **46** |

The reference already covers the first three matrix entries. The standalone sweep, compare and full matrix commands are alternatives for development work. Do not add them to this schedule.

## Choose a GPU for Colab or GCP

Use **L4** for the full study, or **A100** if available. Match GPU models across operators when possible. Run all seven eight-frame checks before measuring the execution variants.

**Why GPU choice matters.** C, AC, BC and ABC compile the detector backbone with `torch.compile`. Those four variants account for 12 development runs across Full, Fixed and Predictive. The default [PyTorch compiler](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler.html) uses Triton on NVIDIA GPUs. [Triton 3.7.1](https://github.com/triton-lang/triton/blob/v3.7.1/README.md#compatibility) lists compute capability 8.0 or higher. [NVIDIA](https://developer.nvidia.com/cuda/gpus) lists L4 at 8.9, A100 at 8.0 and T4 at 7.5. Use T4 for exploratory eager runs only. Keep those results separate if you switch GPUs.

## Start in Colab

Use **Blink_One_Pass.ipynb** in separate GPU runtimes. Keep one GPU UUID per comparison. If you switch before locking the study, requalify and start a new development session. Run the code cells one at a time, choose your name in cell 3 and keep the ZIP from cell 5. Expect Full to call the detector 180 times, Fixed 45 times and Predictive a measured number of times. The first checkpoint contains 540 frame evaluations. Save each operator’s ZIP and elapsed time separately.

Prepare a shared private [Weights & Biases](https://docs.coreweave.com/products/wandb/quickstart) project, with both accounts having write access. Use the same team slug and project name on both machines. The default project is `blink-team43`. Cell 15 sends the current verified results. Use it at the first checkpoint and after cell 14. Each of you supplies your own key privately through a Colab secret named `WANDB_API_KEY` or the masked prompt. Never paste a key into the notebook or the repository.

## Run from the repository or GCP

From the repository root use the following on a Linux x86-64 NVIDIA host with Git and a compatible driver. For the standalone GCP ZIP, unpack it and enter the Blink_One_Pass directory. Set `study=.` there instead of `study=study`. Keep the same shell or set the variable again. Run each step individually and stop on an error.

```bash
study=study
python3 "$study/lab.py" plan
python3 "$study/lab.py" setup
python3 "$study/lab.py" qualify Bo  # Alex uses qualify Alex
python3 "$study/lab.py" baseline
python3 "$study/lab.py" export
```

Check annotations, full detection quality and eligible entrants on the first clip, `uav0000137_00458_v`. The first 30 frames qualify the GPU. The three warm-up calls are outside the scored frames. The detector loads pretrained COCO weights and uses five mapped classes with a 0.40 score threshold. Missing energy telemetry stays blank. Save the ZIP outside the VM. Run the W&B step below, then continue.

```bash
python3 "$study/lab.py" profile
python3 "$study/lab.py" controls
python3 "$study/lab.py" ablations
python3 "$study/lab.py" sweep
python3 "$study/lab.py" export
```

The sweep runs Fixed at 2, 8 and 16, novelty at 0.02 and 0.08 for both frame difference and Predictive, and uncertainty at 0.25 and 1.0. The screen includes the five reference rows and nine new rows. Only those nine are added to the session count.

A uses mixed precision. B sends byte pixels and converts on the GPU. C compiles the backbone. The smoke checks inspect eight frames. Review changes to boxes and scores, upload ratio for B and compiler diagnostics for C before launching the full settings.

```bash
for v in A B C AB AC BC ABC; do
  python3 "$study/lab.py" smoke "$v" || break
done
```

```bash
for v in A B C AB AC BC ABC; do
  python3 "$study/lab.py" "$v" || break
done
python3 "$study/lab.py" summary
python3 "$study/lab.py" export
```

## Lock one choice before opening the held-out clip

Both people finish the 37 development rows and agree on one FP32 change based on the stage profile. B tests input transfer. C tests backbone execution. If tracking dominates, describe that limitation. Use the same choice below. To diagnose a change, compare unprofiled cost breakdowns alongside the separate short traces.

```bash
read -r -p "Agreed setting (B or C) " finalist
python3 "$study/lab.py" profile "$finalist"
```

Bo runs the following and sends only the exact frozen.json file to Alex for import. The closest development Fixed and Predictive pair within a factor of 1.05 on Bo’s GPU determines the thresholds. If none qualifies, both retain the reference settings.

```bash
read -r -p "Observed bottleneck and hypothesis " reason
python3 "$study/lab.py" freeze "$finalist" --reason "$reason"
```

Alex uploads the file to the current directory and runs `python3 "$study/lab.py" import-freeze ./frozen.json`. Verify both printed settings and compare the SHA-256 of the two lock files. Both people then run the following on the second sequence, `uav0000182_00000_v`, frames 1–180.

```bash
python3 "$study/lab.py" heldout
python3 "$study/lab.py" export
python3 "$study/lab.py" paced
python3 "$study/lab.py" summary
python3 "$study/lab.py" export
```

## Log verified measurements to W&B

Run these commands after a measurement block finishes, with no concurrent timed work. The tracking environment is separate from the CUDA environment. Create it once per machine.

```bash
python3 -m venv "$HOME/.blink-tracking"
"$HOME/.blink-tracking/bin/python" -m pip install wandb==0.31.3
```

```bash
read -r -p "Shared W&B team slug " team
"$HOME/.blink-tracking/bin/python" "$study/track.py" --mode check
"$HOME/.blink-tracking/bin/python" "$study/track.py" --mode online --entity "$team" --project blink-team43
python3 "$study/lab.py" export
```

The tracker verifies completion receipts and hashes, then writes one record per measured configuration using the benchmark run ID. Retry the tracking command after a network failure. The local ledger skips completed records. Pass `--session /path/to/observations/SESSION` to log an unpacked session. Offline SDK tests use `--mode offline`. Use online mode with the same original evidence to publish after reconnecting.

Each W&B record includes configuration, operator, GPU model, clip, code and checkpoint hashes, pilot quality, detector work, frame latency and discovery measures. Energy requires a valid board sensor and a clean process check. The logger disables code, Git, console and system sampling. It does not send video, raw journals, traces, ZIPs or model tensors. The records describe completed replays. The W&B process does not time inference.

## Interpret and recover

Use `heldout/contrasts.csv` for eight signed comparisons derived from six observations. Inspect the 5% budget flag separately per device and execution mode. Report individual observations, including misses and any quality change. The two operators share the same clips. One observation per configuration cannot establish repeatability on a single GPU. Keep offline FPS and paced deadline misses separate.

After an interrupted replay, confirm the old process has stopped. Run `python3 "$study/lab.py" audit` then append `--retry` to the interrupted command. The runner preserves completed 180-frame replays and starts unfinished ones again. If a GPU changes, save the ZIP and requalify on the new machine. A frozen selection can be imported into an empty replacement session. Keep the six unpaced confirmation runs together on one GPU.

The repository launcher stores exports under `runs/one-pass`. The standalone kit uses the folder beside lab.py. Keep a copy of the original evidence outside the runtime even after W&B sync.
