"""Immutable run directories, atomic completion receipts and offline validation."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import socket
from pathlib import Path
from uuid import uuid4

from .data import input_fingerprint, parse_annotation_file, resolve_visdrone_root, sha256
from .types import Frame


def _file_identity(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class InputSnapshot:
    """Bind the parsed ground truth and the run interval to the fingerprinted files."""

    def __init__(self, root: Path, sequences: list[list[Frame]]) -> None:
        root = resolve_visdrone_root(root)
        self._files = {}
        for frames in sequences:
            annotation = root / 'annotations' / f'{frames[0].sequence}.txt'
            self._files[annotation] = _file_identity(annotation)
            for frame in frames:
                self._files[frame.path] = _file_identity(frame.path)
            # Discovery parsed these before the snapshot began. Check those
            # exact in-memory labels against the file about to be fingerprinted.
            parsed = parse_annotation_file(annotation)
            if any(f.annotations != parsed.get(f.index, ()) for f in frames):
                raise ValueError(f'Input annotations changed during discovery: {annotation}')
        self.sha256 = input_fingerprint(root, sequences)

    def verify(self) -> None:
        for path, original in self._files.items():
            if _file_identity(path) != original:
                raise ValueError(f'Input changed during this run: {path}')


def atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_name(f'.{path.name}-{uuid4().hex}.tmp')
    try:
        with tmp.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def reserve_directory(requested: Path) -> Path:
    """No reuse, even if the previous process died or created an empty directory."""
    requested = Path(requested).resolve()
    requested.parent.mkdir(parents=True, exist_ok=True)
    candidate = requested
    while True:
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            candidate = requested.with_name(f'{requested.name}-{uuid4().hex}')


def start_receipt(out: Path) -> dict:
    receipt = {'schema_version': 1, 'run_id': uuid4().hex, 'status': 'running',
               'host': socket.gethostname(), 'pid': os.getpid()}
    atomic_json(out / 'status.json', receipt)
    return receipt


def file_hashes(out: Path) -> dict[str, str]:
    return {p.relative_to(out).as_posix(): sha256(p)
            for p in sorted(out.rglob('*')) if p.is_file() and p != out / 'status.json'}


def require_unprofiled(manifest: dict) -> None:
    """Existing bundles without this marker predate diagnostic pipeline capture."""
    if manifest.get('profiled', False) is not False:
        raise ValueError('Profiled runs contain diagnostic timings; use an unprofiled run for benchmark measurements')


def validate_bundle(directory: str | Path) -> dict:
    """Reject partial, corrupted, or misaligned runs before scoring and comparison."""
    metrics, _, _ = read_bundle(directory)
    return metrics


def read_bundle(directory: str | Path) -> tuple[dict, dict, dict]:
    """Read validated metrics, manifest and completion receipt from the same run."""
    out = Path(directory).resolve()
    try:
        receipt = json.loads((out / 'status.json').read_text(encoding='utf-8'))
        if (not isinstance(receipt, dict) or receipt.get('schema_version') != 1
                or receipt.get('status') != 'complete'):
            raise ValueError(f"Incomplete or unsupported run: {out}")
        files = receipt['files_sha256']
        metadata = {}
        for name in ('manifest.json', 'metrics.json'):
            path = (out / name).resolve()
            if not path.is_relative_to(out):
                raise ValueError(f'Artifact outside run directory: {name}')
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != files[name]:
                raise ValueError(f'Artifact checksum mismatch in {out}: {name}')
            metadata[name] = json.loads(payload)
        manifest, metrics = metadata['manifest.json'], metadata['metrics.json']
        run_id = receipt['run_id']
        if not run_id or run_id != manifest['run_id'] or run_id != metrics['run_id']:
            raise ValueError(f'Run identity mismatch in {out}')
        profiled = manifest.get('profiled', False)
        if (type(profiled) is not bool or metrics.get('profiled', False) is not profiled
                or any(manifest[k] != metrics[k] for k in ('dataset', 'policy', 'environment', 'scoring'))):
            raise ValueError(f'Manifest and metrics disagree in {out}')
        required = {'frames.jsonl', 'timings.csv', 'manifest.json', 'metrics.json'}
        required.update('predictions_visdrone/' + w['sequence'] + '.txt'
                        for w in manifest['windows'])
        if manifest['save_video']:
            required.update(f"{w['sequence']}_{manifest['policy']['name']}.mp4"
                            for w in manifest['windows'])
        prediction_dir = out / 'predictions_visdrone'
        expected_shards = {w['sequence'] + '.txt' for w in manifest['windows']}
        if {p.name for p in prediction_dir.iterdir()} != expected_shards:
            raise ValueError(f'Unexpected or missing prediction shards in {out}')
        if not required.issubset(files):
            raise ValueError(f'Missing required artifacts in {out}')
        journals = {out / name: _file_identity(out / name) for name in ('frames.jsonl', 'timings.csv')}
        for name, expected in files.items():
            if name in metadata:
                continue
            p = (out / name).resolve()
            if not p.is_relative_to(out) or not p.is_file() or sha256(p) != expected:
                raise ValueError(f'Artifact checksum mismatch in {out}: {name}')
        expected_keys = ((w['sequence'], n) for w in manifest['windows']
                         for n in range(w['start'], w['end'] + 1))
        count = calls = 0
        with (out / 'frames.jsonl').open(encoding='utf-8') as events, (
                out / 'timings.csv').open(encoding='utf-8', newline='') as timings:
            rows = csv.DictReader(timings)
            for key in expected_keys:
                line, row = events.readline(), next(rows, None)
                if not line or row is None:
                    raise ValueError(f'Missing frame {key} in {out}')
                event = json.loads(line)
                timing = event['timing']
                if ((event['sequence'], event['frame_index']) != key
                        or (row['sequence'], int(row['frame_index'])) != key
                        or row != {k: '' if v is None else str(v) for k, v in timing.items()}
                        or row['action'] not in ('0', '1')
                        or int(row['objects']) != len(event['objects'])):
                    raise ValueError(f'Frame records disagree at {key} in {out}')
                count += 1
                calls += int(row['action'])
            if events.readline() or next(rows, None) is not None:
                raise ValueError(f'Unexpected extra frames in {out}')
        if any(_file_identity(path) != stamp for path, stamp in journals.items()):
            raise ValueError(f'Frame records changed during validation in {out}')
        if (count != metrics['frames'] or calls != metrics['detector_calls']
                or len(manifest['windows']) != metrics['sequences']):
            raise ValueError(f'Frame totals disagree in {out}')
        wall_s = receipt['run_dataset_wall_s']
        phases = [metrics[k] for k in ('active_pipeline_wall_s', 'warmup_wall_s',
                  'prediction_export_wall_s', 'scoring_wall_s', 'rendering_wall_s')]
        if (not math.isfinite(wall_s) or any(not math.isfinite(t) or t < 0 for t in phases)
                or wall_s < sum(phases)):
            raise ValueError(f'Invalid duration in {out}')
        checked = {**metrics, 'run_dataset_wall_s': wall_s, 'run_dir': str(out)}
        return checked, manifest, receipt
    except (OSError, KeyError, TypeError, AttributeError, csv.Error, json.JSONDecodeError) as exc:
        raise ValueError(f'Invalid or incomplete run bundle {out}: {exc}') from exc
