# Dataset acquisition and integrity

Primary benchmark: **VisDrone2019-VID (video object detection)**, not VisDrone2019-DET (static images), and not the single-object-tracking (SOT) benchmark.

**Official dataset publisher:** https://github.com/VisDrone/VisDrone-Dataset

| Split | Google Drive source ID | Compressed size | Intended role |
|---|---|---|---|
| train | `1NSNapZQHar22OYzQYuXCugA3QlMndzvw` | 7.53 GB | Dev / detector adaptation |
| val | `1xuG7Z3IhVfGGKMe3Yj6RnrFHqo_d2a1B` | 1.49 GB | First smoke/test and dev only if held-out remains separate |
| test-dev | `1-BEq--FcjshTF1UwUabby_LHhYj41os5` | 2.14 GB | Held-out evaluation after choices frozen |

Official VID scoring toolkit: https://github.com/VisDrone/VisDrone2018-VID-toolkit

Use the installed Blink CLI to download and inspect the validation split.

```bash
.venv/bin/blink download --split val
.venv/bin/blink inspect --data data/visdrone/val --preview-count 20
.venv/bin/blink download --split train
.venv/bin/blink download --split test-dev
```

`download` checks each ZIP against the SHA-256 pinned in the source. These values come from an [independent archive mirror](https://huggingface.co/datasets/AndriiDemk/visDrone_copy/tree/1468f1aa5d6748ddf27c7514c4e25214ba2d0a50). With the research dependencies installed, Blink tries the publisher's Google Drive release first. If Drive is unavailable, Blink retrieves the same ZIP from the mirror. You can also place the ZIP in `data/visdrone/` and rerun the command.

Extraction checks each ZIP member's CRC and records the SHA-256 of each data file. Repeating the command verifies the cache and preserves a damaged extraction before replacing it. The split manifest identifies the ZIP, its digest, and its retrieval source.

`inspect` decodes every selected frame, checks the selected data against the extraction receipt when present and records an input fingerprint. The command writes a sample of annotated overlays for visual review. Use `--limit-sequences 2` for a shorter inspection.

**Annotations:** VID lines use `frame_index,target_id,left,top,width,height,score,category,truncation,occlusion`. The team must preserve 1-based frame IDs and target IDs. Classes: ignored=0, pedestrian=1, people=2, bicycle=3, car=4, van=5, truck=6, tricycle=7, awning-tricycle=8, bus=9, motor=10, others=11. Scoring ignore treatment must be checked against the MATLAB toolkit. The included pilot evaluator does a simplified IoU-based approximation only.

**Required validation before experiments:** check all split file names and frame order, 20 overlay images across several sequences, image dimensions, annotation coverage, scene mix, sequence-disjoint dev/eval partition, and access permissions/academic usage terms. Never tune on test-dev.
