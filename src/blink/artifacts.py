"""Immutable run directories, atomic completion receipts and offline validation."""
from __future__ import annotations

import csv
import json
import math
import os
import socket
from pathlib import Path
from uuid import uuid4

from .data import sha256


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


def validate_bundle(directory: str | Path) -> dict:
    """Reject partial, corrupted, or misaligned runs before scoring and comparison."""
    out = Path(directory)
    try:
        receipt = json.loads((out / 'status.json').read_text(encoding='utf-8'))
        if receipt.get('schema_version') != 1 or receipt.get('status') != 'complete':
            raise ValueError(f"Incomplete or unsupported run: {out}")
        manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
        metrics = json.loads((out / 'metrics.json').read_text(encoding='utf-8'))
        run_id = receipt['run_id']
        if not run_id or run_id != manifest['run_id'] or run_id != metrics['run_id']:
            raise ValueError(f'Run identity mismatch in {out}')
        files = receipt['files_sha256']
        required = {'frames.jsonl', 'timings.csv', 'manifest.json', 'metrics.json'}
        required.update('predictions_visdrone/' + w['sequence'] + '.txt'
                        for w in manifest['windows'])
        prediction_dir = out / 'predictions_visdrone'
        expected_shards = {w['sequence'] + '.txt' for w in manifest['windows']}
        if {p.name for p in prediction_dir.iterdir()} != expected_shards:
            raise ValueError(f'Unexpected or missing prediction shards in {out}')
        if not required.issubset(files):
            raise ValueError(f'Missing required artifacts in {out}')
        for name, expected in files.items():
            p = (out / name).resolve()
            if not p.is_relative_to(out.resolve()) or not p.is_file() or sha256(p) != expected:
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
                if ((event['sequence'], event['frame_index']) != key
                        or (row['sequence'], int(row['frame_index'])) != key
                        or int(row['action']) != event['timing']['action']
                        or int(row['objects']) != len(event['objects'])):
                    raise ValueError(f'Frame records disagree at {key} in {out}')
                count += 1
                calls += int(row['action'])
            if events.readline() or next(rows, None) is not None:
                raise ValueError(f'Unexpected extra frames in {out}')
        if (count != metrics['frames'] or calls != metrics['detector_calls']
                or len(manifest['windows']) != metrics['sequences']):
            raise ValueError(f'Frame totals disagree in {out}')
        wall_s = receipt['run_dataset_wall_s']
        if not math.isfinite(wall_s) or wall_s < metrics['active_pipeline_wall_s']:
            raise ValueError(f'Invalid duration in {out}')
        return {**metrics, 'run_dataset_wall_s': wall_s, 'run_dir': str(out.resolve())}
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f'Invalid or incomplete run bundle {out}: {exc}') from exc
