"""Deterministic offline RGB test fixture, with ground truth kept separate.

Purely for correctness verification, never a replacement for CUDA/VisDrone.
"""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np


def _reflect(position: int, maximum: int) -> int:
    offset = position % (2 * maximum)
    return min(offset, 2 * maximum - offset)


def generate(root: Path, frames: int = 24, size: int = 200) -> Path:
    if frames < 2 or size < 80:
        raise ValueError('Require >=2 frames and size>=80 for synthetic fixture')
    seq = Path(root) / 'sequences' / 'toy_drone_001'
    annotations = Path(root) / 'annotations'
    seq.mkdir(parents=True, exist_ok=True)
    annotations.mkdir(parents=True, exist_ok=True)
    lines = []
    for t in range(1, frames + 1):
        im = np.zeros((size, size, 3), dtype=np.uint8)
        # Permanent car with controlled known displacement, detectable from pixels.
        w, h = 21, 16
        x = _reflect(10 + 2 * (t-1), size - w)
        y = _reflect(24 + (t-1)//4, size//2 - h)
        cv2.rectangle(im, (x, y), (x+w-1, y+h-1), (0, 230, 0), -1)
        lines.append(f'{t},1,{x},{y},{w},{h},1,4,0,0')
        # New bus appears halfway through: tracker alone cannot discover it.
        if t >= max(3, frames//2):
            bx, bw, bh = size//2, 29, 18
            by = size//2 + _reflect(t//3, size - size//2 - bh)
            cv2.rectangle(im, (bx, by), (bx+bw-1, by+bh-1), (230, 230, 0), -1)
            lines.append(f'{t},2,{bx},{by},{bw},{bh},1,9,0,0')
        if not cv2.imwrite(str(seq / f'img{t:07d}.jpg'), im,
                           [cv2.IMWRITE_JPEG_QUALITY, 100]):
            raise IOError('Unable to write synthetic fixture')
    (annotations / 'toy_drone_001.txt').write_text('\n'.join(lines) + '\n', encoding='utf8')
    return Path(root)
