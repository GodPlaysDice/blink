"""VisDrone2019-VID data reader; NEVER use GT in policy or tracking decisions."""
from __future__ import annotations
import hashlib
import json
import math
import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation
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


def _annotation_int(field: str) -> int:
    # Accept exact integral decimal exports without rounding IDs through float.
    try:
        return int(field)
    except ValueError:
        value = Decimal(field)
        if not value.is_finite() or value != value.to_integral_value():
            raise ValueError('expected a finite integer') from None
        return int(value)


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
                frame_idx, target = map(_annotation_int, fields[:2])
                x, y, w, h = map(float, fields[2:6])
                score, label, trunc, occ = map(_annotation_int, fields[6:])
            except (InvalidOperation, ValueError) as exc:
                raise ValueError(f'{path}:{n}: invalid annotation number') from exc
            if not all(map(math.isfinite, (x, y, w, h, x + w, y + h))):
                raise ValueError(f'{path}:{n}: non-finite bounding box')
            if frame_idx < 1:
                raise ValueError(f'{path}:{n}: frame indices must be 1-based')
            if score not in (0, 1):
                raise ValueError(f'{path}:{n}: ground-truth score must be 0 or 1')
            if label not in range(12):
                raise ValueError(f'{path}:{n}: unknown VisDrone category {label}')
            if w <= 0 or h <= 0:
                continue  # no usable area; ignore regions can sometimes be empty
            box = Box(x, y, x + w, y + h)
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
               and '__MACOSX' not in p.relative_to(path).parts
               and (p.parent / 'annotations').is_dir()]
    if len(matches) != 1:
        raise ValueError(f'Expected one VisDrone VID sequences/annotations pair under {path}; '
                         f'found {len(matches)}. Point --data directly at a split directory.')
    return matches[0].parent


def _sequence_name(name: str) -> str:
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', name):
        raise ValueError(f'Invalid sequence name {name!r}')
    return name


def validate_window(window: dict) -> tuple[str, int, int]:
    if not isinstance(window, dict) or set(window) != {'sequence', 'start', 'end'}:
        raise ValueError('Each window requires sequence, start and end')
    name = _sequence_name(window['sequence'])
    start, end = window['start'], window['end']
    if type(start) is not int or type(end) is not int or not 1 <= start <= end:
        raise ValueError(f'Invalid inclusive frame window for {name}: {start}..{end}')
    return name, start, end


def index_sequence_images(directory: Path) -> dict[int, Path]:
    images = sorted(p for p in directory.iterdir()
                    if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    indexed = {}
    for pos, path in enumerate(images, 1):
        suffix = re.search(r'(\d+)$', path.stem)
        index = int(suffix.group()) if suffix else pos
        if index in indexed or index < 1:
            raise ValueError(f'Duplicate or nonpositive source frame ID {index} in {directory}')
        indexed[index] = path
    return indexed


def discover_sequences(root: Path, limit_sequences: int = 0, limit_frames: int = 0,
                       *, windows: list[dict] | None = None) -> list[list[Frame]]:
    root = resolve_visdrone_root(root)
    if any(type(value) is not int or value < 0 for value in (limit_sequences, limit_frames)):
        raise ValueError('Sequence and frame limits must be nonnegative integers')
    if windows is None:
        subdirs = sorted(p for p in (root / 'sequences').iterdir() if p.is_dir())
        if limit_sequences:
            subdirs = subdirs[:limit_sequences]
        selection = [(_sequence_name(p.name), 1, None) for p in subdirs]
    else:
        if limit_sequences or limit_frames:
            raise ValueError('A named window cannot be combined with a prefix limit')
        selection = [validate_window(window) for window in windows]
        if len({item[0] for item in selection}) != len(selection):
            raise ValueError('Each sequence must occur only once per run')
    if not selection:
        raise ValueError(f'No sequences selected under {root}/sequences')

    sequences = []
    for name, start, end in selection:
        directory = root / 'sequences' / name
        indexed = index_sequence_images(directory)
        if not indexed:
            raise ValueError(f'No frames in {directory}')
        annotations = parse_annotation_file(root / 'annotations' / f'{name}.txt')
        if end is None:
            if not limit_frames:
                missing = annotations.keys() - indexed.keys()
                if missing:
                    raise ValueError(f'Annotation references missing source frame {min(missing)} in {directory}')
            end = min(limit_frames, max(indexed)) if limit_frames else max(indexed)
        frames = []
        for index in range(start, end + 1):
            if index not in indexed:
                raise ValueError(f'Missing source frame {index} in {directory}')
            frames.append(Frame(name, index, indexed[index], annotations.get(index, ())))
        sequences.append(frames)
    return sequences


def window_inventory(root: Path, window: dict, class_ids) -> dict:
    """Describe observable entrants using scored annotations before a development run."""
    frames = discover_sequences(root, windows=[window])[0]
    first_seen = {}
    for frame in frames:
        for annotation in frame.annotations:
            if (annotation.score > 0 and annotation.target_id >= 0
                    and annotation.detection.label in class_ids):
                first_seen.setdefault((annotation.detection.label, annotation.target_id), frame.index)
    entrants = [index for index in first_seen.values() if index > frames[0].index]
    return {**window, 'frames': len(frames), 'eligible_tracks': len(first_seen),
            'new_after_start': len(entrants), 'first_new_frame': min(entrants, default=None)}


def input_fingerprint(root: Path, sequences: list[list[Frame]]) -> str:
    """Hash names, order, annotation bytes and selected images independently of mount path."""
    root = resolve_visdrone_root(root)
    receipt_file = root / '.blink-extraction.json'
    receipt = None
    if receipt_file.is_file():
        record = json.loads(receipt_file.read_text())
        if not isinstance(record, dict) or not isinstance(record.get('files'), dict):
            raise ValueError(f'Invalid extraction receipt: {receipt_file}')
        receipt = record['files']
    digest = hashlib.sha256()
    for frames in sequences:
        annotation = root / 'annotations' / f'{frames[0].sequence}.txt'
        for path in [annotation, *(frame.path for frame in frames)]:
            relative = path.relative_to(root).as_posix()
            file_hash = sha256(path)
            if receipt is not None and receipt.get(relative) != file_hash:
                raise ValueError(f'Extracted input differs from the archive receipt: {relative}')
            digest.update(relative.encode('utf-8') + b'\x00' + bytes.fromhex(file_hash))
    return digest.hexdigest()


def verify_dataset(root: Path, limit_sequences: int = 0) -> dict:
    return verify_sequences(root, discover_sequences(root, limit_sequences=limit_sequences))


def verify_sequences(root: Path, seqs: list[list[Frame]]) -> dict:
    """Decode every selected frame and check the inputs against any extraction receipt."""
    names = [s[0].sequence for s in seqs]
    n_annotated = sum(len(f.annotations) for s in seqs for f in s)
    samples = []
    for seq in seqs:
        expected_shape = None
        for frame in seq:
            img = cv2.imread(str(frame.path))
            if img is None:
                raise ValueError(f'Unable to decode {frame.path}')
            if expected_shape is None:
                expected_shape = img.shape[:2]
            elif img.shape[:2] != expected_shape:
                raise ValueError(f'Frame dimensions changed in {frame.sequence} at frame {frame.index}: '
                                 f'{expected_shape} to {img.shape[:2]} (height, width)')
            if frame is seq[0] and len(samples) < 3:
                samples.append({'sequence': frame.sequence, 'shape': list(img.shape),
                                'first_frame_gt': len(frame.annotations)})
    return {'sequences': len(seqs), 'frames': sum(len(s) for s in seqs),
            'annotations': n_annotated, 'sample_names': names[:8], 'samples': samples,
            'input_sha256': input_fingerprint(root, seqs)}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as inp:
        for buf in iter(lambda: inp.read(4 * 1024 * 1024), b''):
            digest.update(buf)
    return digest.hexdigest()
