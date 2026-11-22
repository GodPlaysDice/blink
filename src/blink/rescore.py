"""Recompute the versioned pilot scores from saved, full-precision predictions."""
from __future__ import annotations

import json
from pathlib import Path

from .artifacts import validate_bundle
from .data import discover_sequences, input_fingerprint
from .evaluation import aggregate_evaluations, evaluate_sequence
from .types import Box, Detection


def rescore_run(run: Path, data: Path | None = None) -> dict:
    """Verify provenance and compute scores independently of inference and saved scores."""
    run = Path(run)
    saved = validate_bundle(run)
    manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
    scoring = saved['scoring']
    root = Path(data) if data is not None else Path(saved['dataset'])
    sequences = discover_sequences(root, windows=manifest['windows'])
    if input_fingerprint(root, sequences) != manifest['input_sha256']:
        raise ValueError('Rescore input fingerprint differs from recorded frames or annotations')

    per_sequence = []
    with (run / 'frames.jsonl').open(encoding='utf-8') as events:
        for frames in sequences:
            outputs = {}
            for frame in frames:
                line = events.readline()
                if not line:
                    raise ValueError('Frame event stream ended before all selected frames')
                event = json.loads(line)
                if (event['sequence'], event['frame_index']) != (frame.sequence, frame.index):
                    raise ValueError(f'Unexpected frame event; expected {frame.sequence}/{frame.index}')
                outputs[frame.index] = [
                    Detection(Box(*obj['box']), obj['label'], obj['score'], obj['track_id'], obj['source'])
                    for obj in event['objects']
                ]
            scores = evaluate_sequence(frames, outputs, tuple(scoring['classes']),
                                       threshold=scoring['iou_threshold'], fps=scoring['fps'])
            per_sequence.append({'sequence': frames[0].sequence, **scores,
                                 'event_recall_3f': scores['events']['event_recall_3f']})
        if events.readline():
            raise ValueError('Unexpected extra frame event')
    quality = aggregate_evaluations(per_sequence)
    same = saved['quality'] == quality and saved['per_sequence_quality'] == per_sequence
    return {'quality': quality, 'per_sequence_quality': per_sequence, 'matches_saved_quality': same}
