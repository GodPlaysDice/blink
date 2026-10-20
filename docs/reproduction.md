# Reproduction & artifact contract

## Minimal validation

```bash
bash scripts/quickstart.sh
.venv/bin/python -m pytest -q
```

## GPU research, once NVIDIA hardware is ready

```bash
bash scripts/setup.sh gpu
.venv/bin/blink download --split val
.venv/bin/blink inspect --data data/visdrone/val --preview-count 20
.venv/bin/blink run --data data/visdrone/val --device cuda --arch mobile320 --policy full \
  --out runs/baseline --limit-sequences 1 --limit-frames 30
.venv/bin/blink run --data data/visdrone/val --device cuda --arch mobile320 --policy predictive \
  --out runs/adaptive --limit-sequences 1 --limit-frames 30
.venv/bin/blink analyze runs/baseline/full runs/adaptive/predictive --out runs/compare.csv
```

For full videos replace `--limit-sequences 1 --limit-frames 30` with `--limit-sequences 0 --limit-frames 0` and check available compute time. Pacing option `--paced --fps 15` is separate from offline throughput.

## Run artifact

Always keep all of `timings.csv`, `frames.jsonl`, `metrics.json`, `manifest.json`, `predictions_visdrone/*.txt`, source ZIP checksums and a `pip freeze --all` snapshot on compute storage. `manifest.json` captures system versions, detector checksum and Git SHA when Git is available. Each report figure should link to the **specific** run directory and code revision. Save run environment once per experiment:

```bash
.venv/bin/python -m pip freeze --all > runs/pip-freeze.txt
nvidia-smi > runs/nvidia-smi.txt
```

No measured claims from toy detector, COCO 5-class pilot should be passed off as official VisDrone. MATLAB evaluator official quality figures remain an explicit follow-up until validated.

## GPU-only dependencies

If Python wheels, TorchVision and CUDA driver are incompatible, follow https://pytorch.org/get-started/locally/. Keep an experiment-specific snapshot; initial dependencies are bounded rather than platform-specific fully locked, so reported experiments must include resolved wheel versions. Dataset sources are on the official VisDrone site; Google Drive quota may require manual archive retrieval.
