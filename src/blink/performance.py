"""Summarize wall stages and CUDA device time from completed benchmark runs."""
from __future__ import annotations

import csv
import hashlib
import io
import math
from pathlib import Path

from .artifacts import read_bundle, require_unprofiled


# Host clock spans at the same level in the frame loop. The detector's
# internal stages below belong inside detect_call_ms.
_FRAME_STAGES = ('decode_ms', 'predict_ms', 'gate_ms', 'association_ms', 'detect_call_ms')
_DETECTOR_STAGES = ('preprocess_ms', 'h2d_ms', 'gpu_input_conversion_ms', 'detector_wall_ms', 'post_ms')
_TIMINGS = (*_FRAME_STAGES, *_DETECTOR_STAGES, 'detector_cuda_ms', 'frame_processing_ms')


def _cohort(totals: dict, frames: int, has_cuda: bool) -> dict:
    means = {key: value / frames if frames else None for key, value in totals.items()}
    stages = {key: means[key] for key in (*_FRAME_STAGES, 'unattributed_ms')}
    return {
        'frames': frames,
        'mean_frame_processing_ms': means['frame_processing_ms'],
        'mean_stage_wall_ms': stages,
        'mean_detector_stage_wall_ms': {key: means[key] for key in _DETECTOR_STAGES},
        'mean_detector_cuda_ms': means['detector_cuda_ms'] if has_cuda else None,
    }


def performance_report(directory: str | Path) -> dict:
    """Return mean costs per input frame in each cohort, ordered by host wall cost."""
    metrics, manifest, receipt = read_bundle(directory)
    require_unprofiled(manifest)

    # Parse the exact bytes authenticated by the completion receipt, even when
    # another process changes the journal after the initial bundle validation.
    path = Path(metrics['run_dir']) / 'timings.csv'
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != receipt['files_sha256'][path.name]:
        raise ValueError(f'Timing checksum mismatch: {path}')

    fields = (*_TIMINGS, 'unattributed_ms')
    totals = {name: dict.fromkeys(fields, 0.0) for name in ('refresh', 'propagated')}
    counts = dict.fromkeys(totals, 0)
    with io.TextIOWrapper(io.BytesIO(payload), encoding='utf-8', newline='') as stream:
        rows = csv.DictReader(stream)
        for row in rows:
            try:
                values = {key: float(row[key]) for key in _TIMINGS if key != 'gpu_input_conversion_ms'}
                values['gpu_input_conversion_ms'] = float(row.get('gpu_input_conversion_ms', 0))
                if not all(math.isfinite(v) and v >= 0 for v in values.values()):
                    raise ValueError('invalid duration')
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'Invalid timing at {path}:{rows.line_num}') from exc
            measured = math.fsum(values[key] for key in _FRAME_STAGES)
            wall = values['frame_processing_ms']
            if measured > wall and not math.isclose(measured, wall, rel_tol=1e-9, abs_tol=1e-6):
                raise ValueError(f'Frame stages exceed processing wall time at {path}:{rows.line_num}')
            values['unattributed_ms'] = max(0.0, wall - measured)
            cohort = 'refresh' if row['action'] == '1' else 'propagated'
            counts[cohort] += 1
            for key, value in values.items():
                totals[cohort][key] += value

    totals['all'] = {key: totals['refresh'][key] + totals['propagated'][key] for key in fields}
    counts['all'] = counts['refresh'] + counts['propagated']
    if counts['all'] == 0:
        raise ValueError('Performance reporting requires at least one recorded frame')
    env = manifest['environment']
    has_cuda = env['device'] == 'cuda'
    cohorts = {name: _cohort(totals[name], counts[name], has_cuda)
               for name in ('all', 'refresh', 'propagated')}
    stages = cohorts['all']['mean_stage_wall_ms']
    summary = {key: metrics[key] for key in (
        'frames', 'detector_calls', 'call_fraction', 'active_pipeline_wall_s', 'run_dataset_wall_s',
        'offline_effective_fps', 'mean_latency_ms', 'p95_latency_ms', 'paced_input_fps',
        'paced_deadline_miss_fraction')}
    quality = metrics['quality']
    entrants = quality['events'].get('entrants', {}).get('detector_confirmed', {})
    summary['pilot_quality'] = {key: quality[key] for key in ('precision', 'recall', 'f1')}
    summary['pilot_quality']['new_objects_never_confirmed'] = entrants.get('never_detected')
    summary['pilot_quality']['new_objects_confirmed_recall_3f'] = entrants.get('event_recall_3f')
    summary['pilot_quality']['new_object_mean_confirmed_delay_frames'] = entrants.get('mean_detected_delay_frames')
    energy = metrics['energy']
    summary['energy'] = {key: energy.get(key) for key in (
        'status', 'method', 'scope', 'reason', 'device_uuid', 'joules', 'joules_per_frame')}
    summary['energy']['process_check'] = energy.get('process_check', 'unknown')
    summary['peak_gpu_memory_mb'] = metrics['peak_gpu_memory_mb'] if has_cuda else None
    return {
        'run_id': metrics['run_id'], 'policy': manifest['policy'], 'model': manifest['model'],
        'device': env['device'], 'gpu_uuid': env.get('gpu_uuid'), 'git_commit': env.get('git_commit'),
        'input_sha256': manifest['input_sha256'], 'windows': manifest['windows'],
        'summary': summary, 'cohorts': cohorts,
        'stage_rank_by_mean_wall_ms': sorted(stages, key=stages.get, reverse=True),
        'timing_scope': {
            'cohorts': 'Each mean uses the number of input frames in that cohort.',
            'frame': 'Frame processing ends when predictions are ready. Gate time includes novelty. Journal writes follow.',
            'detector': 'Detector stages are nested in detect_call_ms. Postprocessing includes output transfers.',
            'cuda': 'CUDA events time the forward pass on the device and overlap detector_wall_ms.',
        },
    }
