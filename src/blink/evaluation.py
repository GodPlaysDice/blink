"""Class-restricted pilot scoring for emitted boxes and object discovery.

A per-frame match requires equal labels and IoU above the configured threshold
(inclusive). Each box participates in at most one match. The pilot maximizes
the number of matched boxes. This scorer is separate from tracker association
and the official VisDrone VID evaluator.
"""
from __future__ import annotations

from collections import deque
from math import isfinite
from statistics import mean

from .geometry import iou
from .types import Annotation, Box, Detection, Frame

HORIZONS = (0, 1, 3, 5)
METRIC_VERSION = 'blink-pilot-v2'


def _matches(predictions: list[Detection], truth: list[Annotation],
             threshold: float) -> list[tuple[int, int]]:
    """Maximum-cardinality classwise matching using augmenting paths.

    Process high-confidence predictions first. Explore closest qualifying boxes
    (highest IoU) first, with ground-truth target ID breaking overlap ties.
    """
    neighbors = []
    for pred in predictions:
        overlaps = [(iou(pred.box, ann.detection.box), ann.target_id, index)
                    for index, ann in enumerate(truth) if pred.label == ann.detection.label]
        overlaps.sort(key=lambda pair: (-pair[0], pair[1], pair[2]))
        neighbors.append([index for overlap, _, index in overlaps if overlap >= threshold])
    owner: dict[int, int] = {}
    assignment: dict[int, int] = {}
    for initial in sorted(range(len(predictions)), key=lambda i: -predictions[i].score):
        parent: dict[int, int] = {}
        queue = deque([initial])
        endpoint = None
        while queue and endpoint is None:
            pred = queue.popleft()
            for target in neighbors[pred]:
                if target in parent:
                    continue
                parent[target] = pred
                if target not in owner:
                    endpoint = target
                    break
                queue.append(owner[target])
        # Reverse the alternating path. Previously matched boxes remain matched.
        while endpoint is not None:
            pred = parent[endpoint]
            previous = assignment.get(pred)
            assignment[pred] = endpoint
            owner[endpoint] = pred
            endpoint = previous
    return sorted(assignment.items())


def _covered(box: Box, region: Box) -> bool:
    """The pilot ignores unmatched predictions at least half inside one ignore region."""
    width = max(0.0, min(box.x2, region.x2) - max(box.x1, region.x1))
    height = max(0.0, min(box.y2, region.y2) - max(box.y1, region.y1))
    return width * height >= 0.5 * box.width * box.height


def _quality(tp: int, fp: int, fn: int) -> dict:
    return {
        'tp': tp, 'fp': fp, 'fn': fn,
        'precision': tp / (tp + fp) if tp + fp else 0.0,
        'recall': tp / (tp + fn) if tp + fn else 0.0,
        'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        'metric_version': METRIC_VERSION,
        'metric_warning': 'Class-restricted pilot IoU metrics; official VisDrone AP requires its evaluator.',
    }


def _p95(samples: list[float]) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    rank = 0.95 * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (rank - low) * (ordered[high] - ordered[low])


def _event_summary(rows: list[dict], delay_key: str) -> dict:
    delays = [row[delay_key] for row in rows if row[delay_key] is not None]
    seconds_key = delay_key.replace('_frames', '_seconds')
    seconds = [row[seconds_key] for row in rows if row[seconds_key] is not None]
    summary = {'eligible': len(rows), 'detected': len(delays),
               'never_detected': len(rows) - len(delays),
               'mean_detected_delay_frames': mean(delays) if delays else None,
               'mean_detected_delay_seconds': mean(seconds) if seconds else None,
               'p95_detected_delay_frames': _p95(delays),
               'p95_detected_delay_seconds': _p95(seconds)}
    for horizon in HORIZONS:
        # Use identical denominators across policies. Exclude short windows
        # even if the object was already found to avoid success-dependent censoring.
        observable = [row for row in rows if row['followup_frames'] >= horizon]
        hits = sum(row[delay_key] is not None and row[delay_key] <= horizon
                   for row in observable)
        summary[f'eligible_{horizon}f'] = len(observable)
        summary[f'right_censored_{horizon}f'] = len(rows) - len(observable)
        summary[f'event_recall_{horizon}f'] = hits / len(observable) if observable else None
    return summary


def _events(rows: list[dict]) -> dict:
    # Public historical event keys describe first matching output in the window.
    # Explicit names distinguish fresh observations and post-initial entrants.
    output = _event_summary(rows, 'output_delay_frames')
    entrants = [row for row in rows if not row['present_at_clip_start']]
    return {**output, 'detector_confirmed': _event_summary(rows, 'detector_delay_frames'),
            'present_at_clip_start': len(rows) - len(entrants),
            'entrants': {'output': _event_summary(entrants, 'output_delay_frames'),
                         'detector_confirmed': _event_summary(entrants, 'detector_delay_frames')}}


def evaluate_sequence(frames: list[Frame], outputs: dict[int, list[Detection]],
                      classes: tuple[int, ...], threshold: float = 0.50,
                      fps: float = 15.0) -> dict:
    if not isfinite(fps) or fps <= 0 or not 0 < threshold <= 1:
        raise ValueError('Pilot scoring requires positive FPS and 0 < IoU threshold <= 1')
    tp = fp = fn = 0
    events: dict[tuple[int, int], dict] = {}
    per_frame = []
    for frame in frames:
        annotations = [a for a in frame.annotations if a.score > 0 and a.detection.label in classes]
        ignored = [a.detection.box for a in frame.annotations
                   if a.score <= 0 or a.detection.label in (0, 11)]
        preds = [d for d in outputs.get(frame.index, []) if d.label in classes]
        matches = _matches(preds, annotations, threshold)
        matched = {p for p, _ in matches}
        ignored_count = sum(i not in matched and any(_covered(p.box, area) for area in ignored)
                            for i, p in enumerate(preds))
        counts = {'tp': len(matches), 'fp': len(preds) - len(matches) - ignored_count,
                  'fn': len(annotations) - len(matches)}
        tp += counts['tp']
        fp += counts['fp']
        fn += counts['fn']
        per_frame.append({'frame': frame.index, **counts, 'ignored_predictions': ignored_count})
        for ann in annotations:
            if ann.target_id < 0:
                continue  # A box without object identity still counts towards quality.
            key = (ann.detection.label, ann.target_id)
            if key not in events:
                events[key] = {'sequence': frame.sequence, 'label': key[0], 'target_id': key[1],
                               'first_appearance_frame': frame.index,
                               'present_at_clip_start': frame.index == frames[0].index,
                               'followup_frames': frames[-1].index - frame.index,
                               'first_output_frame': None, 'first_detector_frame': None}
        for pi, gi in matches:
            ann = annotations[gi]
            if ann.target_id < 0:
                continue
            row = events[(ann.detection.label, ann.target_id)]
            if row['first_output_frame'] is None:
                row['first_output_frame'] = frame.index
            if preds[pi].source == 'detector' and row['first_detector_frame'] is None:
                row['first_detector_frame'] = frame.index
    rows = list(events.values())
    for row in rows:
        for kind in ('output', 'detector'):
            hit = row[f'first_{kind}_frame']
            delay = None if hit is None else hit - row['first_appearance_frame']
            row[f'{kind}_delay_frames'] = delay
            row[f'{kind}_delay_seconds'] = delay / fps if delay is not None else None
    summary = _events(rows)
    summary['delay_frames_by_object'] = {str(key): row['output_delay_frames']
                                         for key, row in events.items()
                                         if row['output_delay_frames'] is not None}
    return {**_quality(tp, fp, fn), 'events': summary, 'per_frame': per_frame, 'objects': rows}


def aggregate_evaluations(sequences: list[dict]) -> dict:
    totals = [sum(seq[key] for seq in sequences) for key in ('tp', 'fp', 'fn')]
    rows = [row for seq in sequences for row in seq['objects']]
    return {**_quality(*totals), 'events': _events(rows)}
