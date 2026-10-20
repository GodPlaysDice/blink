"""VisDrone2019-VID data reader; NEVER use GT in policy or tracking decisions."""
from __future__ import annotations
import hashlib
from collections import defaultdict
from pathlib import Path
import cv2
from .types import Annotation, Box, Detection, Frame

VISDRONE_CLASSES = {1: 'pedestrian', 2: 'people', 3: 'bicycle', 4: 'car',
                    5: 'van', 6: 'truck', 7: 'tricycle', 8: 'awning-tricycle',
                    9: 'bus', 10: 'motor'}
# Strict COCO semantic overlap. We intentionally exclude COCO "person": its semantics
# do not cleanly separate VisDrone's pedestrian and people categories.
COCO_TO_VISDRONE = {2: 3, 3: 4, 4: 10, 6: 9, 8: 6}
COCO_PILOT_CLASSES = tuple(sorted(set(COCO_TO_VISDRONE.values())))


def parse_annotation_file(path: Path) -> dict[int, tuple[Annotation, ...]]:
    frames: dict[int, list[Annotation]] = defaultdict(list)
    with Path(path).open(encoding='utf-8-sig') as handle:
        for n, line in enumerate(handle, 1):
            if not line.strip():
                continue
            fields = [x.strip() for x in line.strip().split(',')]
            if len(fields) != 10:
                raise ValueError(f'{path}:{n}: expected 10 VID annotation columns, got {len(fields)}')
            try:
                frame_idx, target, x, y, w, h, score, label, trunc, occ = (
                    int(float(v)) for v in fields)
            except ValueError as exc:
                raise ValueError(f'{path}:{n}: non-numeric annotation') from exc
            if frame_idx < 1:
                raise ValueError(f'{path}:{n}: frame indices must be 1-based')
            if label not in (*range(12),):
                raise ValueError(f'{path}:{n}: unknown VisDrone category {label}')
            if w <= 0 or h <= 0:
                continue  # no usable area; ignore regions can sometimes be empty
            box = Box(float(x), float(y), float(x + w), float(y + h))
            frames[frame_idx].append(Annotation(frame_idx, target,
                Detection(box, label, float(score), target), score, trunc, occ))
    return {i: tuple(items) for i, items in frames.items()}


def resolve_visdrone_root(root: str | Path) -> Path:
    path = Path(root).expanduser().resolve()
    if (path / 'sequences').is_dir() and (path / 'annotations').is_dir():
        return path
    if not path.exists():
        raise FileNotFoundError(f'{path} does not exist. Use `blink download --split val` first.')
    matches = [p for p in path.glob('**/sequences') if p.is_dir()
               and (p.parent / 'annotations').is_dir()]
    if len(matches) != 1:
        raise ValueError(f'Expected one VisDrone VID sequences/annotations pair under {path}; '
                         f'found {len(matches)}. Point --data directly at a split directory.')
    return matches[0].parent


def discover_sequences(root: Path, limit_sequences: int = 0,
                       limit_frames: int = 0) -> list[list[Frame]]:
    root = resolve_visdrone_root(root)
    subdirs = sorted(p for p in (root / 'sequences').iterdir() if p.is_dir())
    if limit_sequences:
        subdirs = subdirs[:limit_sequences]
    if not subdirs:
        raise ValueError(f'No sequence directories in {root}/sequences')
    sequences: list[list[Frame]] = []
    for seq in subdirs:
        frames = sorted((p for p in seq.iterdir()
                         if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}))
        if not frames:
            raise ValueError(f'No frames found in {seq}')
        if limit_frames:
            frames = frames[:limit_frames]
        annotations_path = root / 'annotations' / f'{seq.name}.txt'
        if not annotations_path.exists():
            raise FileNotFoundError(f'Missing annotation file: {annotations_path}')
        labels = parse_annotation_file(annotations_path)
        # Standard VisDrone VID sequences use ordered 1-based img0000001.jpg etc.
        # Check numeric name suffix when present instead of blindly relying on position.
        sequence = []
        for pos, path in enumerate(frames, 1):
            digits = ''.join(ch for ch in path.stem if ch.isdigit())
            index = int(digits) if digits else pos
            if index != pos:
                raise ValueError(f'{path}: unexpected sequence index {index} (expected {pos}); '
                                 'check frame names and gaps before benchmarking')
            sequence.append(Frame(seq.name, index, path, labels.get(index, ())))
        sequences.append(sequence)
    return sequences


def verify_dataset(root: Path, limit_sequences: int = 0) -> dict:
    seqs = discover_sequences(root, limit_sequences=limit_sequences)
    names = [s[0].sequence for s in seqs]
    n_annotated = sum(len(f.annotations) for s in seqs for f in s)
    samples = []
    for seq in seqs[:3]:
        img = cv2.imread(str(seq[0].path))
        if img is None:
            raise ValueError(f'Unable to decode {seq[0].path}')
        samples.append({'sequence': seq[0].sequence, 'shape': list(img.shape),
                        'first_frame_gt': len(seq[0].annotations)})
    return {'sequences': len(seqs), 'frames': sum(len(s) for s in seqs),
            'annotations': n_annotated, 'sample_names': names[:8], 'samples': samples}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as inp:
        for buf in iter(lambda: inp.read(4 * 1024 * 1024), b''):
            digest.update(buf)
    return digest.hexdigest()
