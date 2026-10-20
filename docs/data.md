# Dataset acquisition and integrity

Primary benchmark: **VisDrone2019-VID (video object detection)**, not VisDrone2019-DET (static images), and not the single-object-tracking (SOT) benchmark.

**Official dataset publisher:** https://github.com/VisDrone/VisDrone-Dataset

| Split | Google Drive source ID | Compressed size | Intended role |
|---|---|---|---|
| train | `1NSNapZQHar22OYzQYuXCugA3QlMndzvw` | 7.53 GB | Dev / detector adaptation |
| val | `1xuG7Z3IhVfGGKMe3Yj6RnrFHqo_d2a1B` | 1.49 GB | First smoke/test and dev only if held-out remains separate |
| test-dev | `1-BEq--FcjshTF1UwUabby_LHhYj41os5` | 2.14 GB | Held-out evaluation after choices frozen |

Official VID scoring toolkit: https://github.com/VisDrone/VisDrone2018-VID-toolkit

Commands (requires research extras):

```bash
.venv/bin/blink download --split val
.venv/bin/blink inspect --data data/visdrone/val --limit-sequences 2 --preview-count 20
.venv/bin/blink download --split train
.venv/bin/blink download --split test-dev
```

`download` saves SHA-256 of *received* archive, verifies ZIP CRC and archive path traversal before extraction, then saves a manifest. It does **not** compare with an authoritative published checksum (none provided in the source checked); successful CRC does not establish dataset authenticity. Google Drive quota limits may require manual download. If the archive has a different internal directory structure, `blink inspect` must validate the extracted `sequences/` and `annotations/` directories.

**Annotations:** VID lines use `frame_index,target_id,left,top,width,height,score,category,truncation,occlusion`. The team must preserve 1-based frame IDs and target IDs. Classes: ignored=0, pedestrian=1, people=2, bicycle=3, car=4, van=5, truck=6, tricycle=7, awning-tricycle=8, bus=9, motor=10, others=11. Scoring ignore treatment must be checked against the MATLAB toolkit. The included pilot evaluator does a simplified IoU-based approximation only.

**Required validation before experiments:** check all split file names and frame order, 20 overlay images across several sequences, image dimensions, annotation coverage, scene mix, sequence-disjoint dev/eval partition, and access permissions/academic usage terms. Never tune on test-dev.
