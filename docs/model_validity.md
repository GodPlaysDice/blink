# Detector checkpoint validation is a scientific gate

Initial implementation uses the **TorchVision pretrained Faster R-CNN MobileNetV3-320** for practical first runs, or Faster R-CNN ResNet50-FPN-v2 via `--arch resnet50fpnv2` for a more expensive comparison. Both are COCO-pretrained unless `--checkpoint` is given.

COCO and VisDrone class ontologies differ. The only automatic, conservative category mappings are:

| COCO ID | COCO class | VisDrone ID | VisDrone class |
|---:|---|---:|---|
| 2 | bicycle | 3 | bicycle |
| 3 | car | 4 | car |
| 4 | motorcycle | 10 | motor |
| 6 | bus | 9 | bus |
| 8 | truck | 6 | truck |

We **do not** map COCO `person` to either `pedestrian` or `people` because the original VisDrone labels distinguish those groups; likewise `van`, `tricycle`, and `awning-tricycle` lack clear COCO equivalents. This is a five-class **pilot** and must be labeled accordingly. It is not the ten-class VisDrone benchmark.

To use a true ten-class TorchVision Faster R-CNN checkpoint:

1. Obtain a **documented, appropriately licensed** checkpoint trained for VisDrone categories 1–10.
2. Check that its architecture is identical to the selected TorchVision model (MobileNet-320 or ResNet50-FPN-v2).
3. Confirm state dict keys and output head `num_classes=11`, with background=0 and class IDs 1–10; save the actual class-to-index map.
4. Provide the local path with `--checkpoint /path/to/state_dict.pth` (read with `weights_only=True` and strict loading).
5. Record its provenance, SHA-256, hyperparameters, inference threshold, supported classes and license; audit sample GT overlays.
6. Use the **same frozen weights** across B0/B1/B2/B3/P1/P2. Do not choose checkpoint based on held-out evaluation.

Example (checkpoint must exist and be verified; not supplied by this repo):

```bash
.venv/bin/blink run --device cuda --checkpoint checkpoints/visdrone_10_class.pth \
  --arch resnet50fpnv2 --policy full --data data/visdrone/val
```

You may use the separate official DET training split to adapt a detector if necessary, but training from scratch is outside the critical path. Model initialization with COCO weights is **not** evidence of usable aerial-video accuracy.

Official scoring after full-class checkpoint verification: export VID TXT files from runs, run the MATLAB `evalVID.m` on a fixed split, and cross-check scores. `blink.evaluation` currently outputs **pilot precision/recall/F1**, not AP/mAP; do not present it as official AP.
