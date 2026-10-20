"""Honest pilot metrics + new-object event delay; NOT official VisDrone mAP.

For VisDrone benchmark AP/mAP, use the official MATLAB VID toolkit with the
exported `predictions_visdrone/*.txt` and a verified 10-class checkpoint.
"""
from __future__ import annotations
from collections import defaultdict
from statistics import mean
from .geometry import iou, match_detections
from .types import Annotation, Detection, Frame


def _eligible(annotations: tuple[Annotation, ...], supported: tuple[int, ...]) -> list[Annotation]:
    return [a for a in annotations if a.score > 0 and a.detection.label in supported]


def _ignore_regions(annotations: tuple[Annotation, ...]) -> list[Annotation]:
    return [a for a in annotations if a.detection.label in (0, 11) or a.score <= 0]


def evaluate_sequence(frames: list[Frame], outputs: dict[int, list[Detection]],
                      classes: tuple[int, ...], threshold: float = 0.50,
                      fps: float = 15.0) -> dict:
    tp = fp = fn = 0
    first_appearance = {}
    first_hit = {}
    frame_rows = []
    for frame in frames:
        annotations = _eligible(frame.annotations, classes)
        gt = [a.detection for a in annotations]
        preds = [d for d in outputs.get(frame.index, []) if d.label in classes]
        matches = match_detections(preds, gt, threshold)
        true_pred = {p for p, _, _ in matches}
        ignored = _ignore_regions(frame.annotations)
        bad = 0
        for pi, p in enumerate(preds):
            if pi in true_pred:
                continue
            # Auxiliary ignore-region handling; official evaluator is authoritative.
            if any(iou(p.box, a.detection.box) >= 0.5 for a in ignored):
                continue
            bad += 1
        tp += len(matches)
        fp += bad
        fn += len(gt) - len(matches)
        for ann in annotations:
            first_appearance.setdefault((ann.detection.label, ann.target_id), frame.index)
        for _, gi, _ in matches:
            ann = annotations[gi]
            first_hit.setdefault((ann.detection.label, ann.target_id), frame.index)
        frame_rows.append({'frame': frame.index, 'tp': len(matches), 'fp': bad,
                           'fn': len(gt) - len(matches)})
    delays = [first_hit[key] - start for key, start in first_appearance.items()
              if key in first_hit]
    total = len(first_appearance)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    events = {'eligible': total, 'detected': len(delays), 'never_detected': total - len(delays),
              'mean_detected_delay_frames': mean(delays) if delays else None,
              'mean_detected_delay_seconds': mean(delays) / fps if delays else None,
              'delay_frames_by_object': {str(key): first_hit[key] - start
                                          for key, start in first_appearance.items()
                                          if key in first_hit}}
    for horizon in (0, 1, 3, 5):
        events[f'event_recall_{horizon}f'] = (sum(d <= horizon for d in delays) / total
                                                if total else None)
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision, 'recall': recall,
            'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            'events': events, 'per_frame': frame_rows,
            'metric_warning': 'Auxiliary IoU-based PILOT metrics; NOT official VisDrone mAP.'}


def aggregate_evaluations(sequences: list[dict]) -> dict:
    tp, fp, fn = [sum(x[k] for x in sequences) for k in ('tp', 'fp', 'fn')]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    event_count = sum(x['events']['eligible'] for x in sequences)
    delays = [d for seq in sequences for d in seq['events']['delay_frames_by_object'].values()]
    result = {'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision,
              'recall': recall, 'f1': 2 * precision * recall / (precision + recall)
              if precision + recall else 0.0,
              'events': {'eligible': event_count, 'detected': len(delays),
                         'never_detected': event_count - len(delays),
                         'mean_detected_delay_frames': mean(delays) if delays else None},
              'metric_warning': 'Pilot class-restricted IoU metrics, not official benchmark AP.'}
    for horizon in (0, 1, 3, 5):
        result['events'][f'event_recall_{horizon}f'] = (
            sum(d <= horizon for d in delays) / event_count if event_count else None)
    return result
