"""Qualification, paired policy comparisons, and offline release verification."""
from __future__ import annotations

import csv
import hashlib
import io
import math
import os
import re
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from uuid import uuid4

from .artifacts import atomic_json, read_bundle, require_unprofiled, reserve_directory
from .detectors import TorchvisionDetector, ToyDetector
from .policies import Policy


def detector_from_config(config: dict):
    model = config['model']
    if model['backend'] == 'toy':
        detector = ToyDetector()
    elif model['backend'] == 'torchvision':
        detector = TorchvisionDetector(device=model['device'], architecture=model['architecture'],
                                       precision=model['precision'], score_threshold=model['score_threshold'],
                                       checkpoint=model.get('checkpoint'), checkpoint_sha256=model.get('sha256'),
                                       upload_dtype=model.get('upload_dtype', 'fp32'),
                                       backbone_mode=model.get('backbone_mode', 'eager'))
    else:
        raise ValueError(f"Unknown detector backend: {model['backend']}")
    if sorted(detector.supported_classes) != sorted(model['evaluated_visdrone_ids']):
        raise ValueError('Detector class map disagrees with experiment config')
    return detector


def _positive(value) -> bool:
    return isinstance(value, (float, int)) and math.isfinite(value) and value > 0


def _window_size(windows: list[dict]) -> int:
    return sum(w['end'] - w['start'] + 1 for w in windows)


def _run(config, data, out, detector, policy, group, *, qualification=False):
    from .runner import run_dataset
    options = config['run']
    return run_dataset(Path(data), Path(out), detector, policy, windows=config['windows'][group],
                       warmup=3 if qualification else options['warmup'], fps=options['fps'],
                       paced=False if qualification else options['paced'], save_video=False,
                       tracker_max_age=options['tracker_max_age'], config=config)


# These define the device/build where a real qualification remains valid.
_ENV_KEYS = ('device', 'gpu_name', 'gpu_uuid', 'gpu_driver', 'cuda_version', 'torch',
             'torchvision', 'python', 'numpy', 'opencv', 'platform', 'processor', 'git_commit',
             'git_dirty', 'source_sha256', 'checkpoint_hash', 'opencv_threads', 'torch_threads',
             'torch_interop_threads', 'float32_matmul_precision', 'gpu_compute_capability',
             'gpu_multiprocessors', 'gpu_total_memory_bytes', 'cudnn_version',
             'cudnn_benchmark', 'cudnn_deterministic')


def _hardware_identity(env):
    return {key: env.get(key) for key in _ENV_KEYS}


def _require_release_source(env: dict) -> None:
    commit = env.get('git_commit') or ''
    if not re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', commit) or env.get('git_dirty') is not False:
        raise ValueError('GPU qualification requires an identifiable Git commit and clean benchmark source')


def _qualification_report(path: Path, bundle) -> dict:
    metrics, manifest, receipt = bundle
    require_unprofiled(manifest)
    env = metrics['environment']
    _require_release_source(env)
    if (metrics['policy']['name'] != 'full' or metrics['frames'] != 30 or metrics['detector_calls'] != 30
            or manifest['warmup'] != 3 or manifest['paced'] or manifest['save_video']):
        raise ValueError('Qualification needs 3 warm-ups and 30 timed full-detector CUDA calls')
    timing_bytes = (path / 'timings.csv').read_bytes()
    if hashlib.sha256(timing_bytes).hexdigest() != receipt['files_sha256']['timings.csv']:
        raise ValueError('Qualification timings differ from validated completion receipt')
    rows = list(csv.DictReader(io.StringIO(timing_bytes.decode('utf-8'))))
    if len(rows) != 30 or any(r['action'] != '1' or not _positive(float(r['detector_cuda_ms']))
                              for r in rows):
        raise ValueError('Qualification needs 3 warm-ups and 30 timed full-detector CUDA calls')
    if (env['device'] != 'cuda' or not env['detector_name'].startswith('torchvision-')
            or not env.get('gpu_name') or not env.get('gpu_uuid') or not env.get('gpu_driver')):
        raise ValueError('Qualification requires the real TorchVision CUDA detector, GPU UUID, and driver')
    energy = metrics['energy']
    if energy['status'] not in ('measured', 'unavailable'):
        raise ValueError('Missing qualification energy sensor status')
    return {'status': 'qualified', 'run_dir': str(path.resolve()), 'frames': len(rows), 'warmup': 3,
            'detector_calls': metrics['detector_calls'], 'input_sha256': manifest['input_sha256'],
            'environment': _hardware_identity(env), 'energy_status': energy['status'],
            'energy_reason': energy.get('reason')}


def qualify(config: dict, data: Path, out: Path, detector_factory=None) -> dict:
    if config['model']['backend'] != 'torchvision' or config['model']['device'] != 'cuda':
        raise ValueError('GPU qualification requires a TorchVision config with device=cuda')
    if _window_size(config['windows']['qualification']) != 30:
        raise ValueError('Configure exactly 30 qualification frames (qualification always performs 3 warm-ups)')
    detector = (detector_factory or detector_from_config)(config)
    if not isinstance(detector, TorchvisionDetector) or detector.device != 'cuda':
        raise ValueError('Qualification requires the real TorchVision CUDA detector')
    from .runner import device_info
    _require_release_source(device_info(detector))
    result = _run(config, data, out, detector, Policy('full'), 'qualification', qualification=True)
    path = Path(result['run_dir'])
    report = _qualification_report(path, read_bundle(path))
    atomic_json(path / 'qualification.json', report)
    return report


def _validate_qualification(path: Path, config, data, detector):
    from .data import discover_sequences, input_fingerprint
    from .runner import device_info
    path = Path(path)
    if path.name == 'qualification.json':
        path = path.parent
    bundle = read_bundle(path)
    report = _qualification_report(path, bundle)
    if report['environment'] != _hardware_identity(device_info(detector)):
        raise ValueError('Qualification belongs to a different device, checkpoint, or software build')
    frames = discover_sequences(Path(data), windows=config['windows']['qualification'])
    if report['input_sha256'] != input_fingerprint(Path(data), frames):
        raise ValueError('Qualification belongs to different input data')
    _, manifest, _ = bundle
    # Device and checkpoint bytes were checked above. Identical weights may
    # have moved between the qualification and the campaign.
    previous_model = dict(manifest['config']['model'])
    current_model = dict(config['model'])
    previous_model.pop('checkpoint', None)
    current_model.pop('checkpoint', None)
    if previous_model != current_model:
        raise ValueError('Qualification used different detector settings')
    return report


def _plan(config: dict, group: str) -> dict:
    if group not in ('development', 'heldout'):
        raise ValueError('Choose development or heldout for a comparison')
    cfg = config['comparison']
    names = cfg['policies']
    policies = {p['name']: p for p in config['policies']}
    if len(names) < 2 or len(set(names)) != len(names) or 'full' not in names or set(names) - policies.keys():
        raise ValueError('Comparison needs unique configured policies including the full baseline')
    if cfg['repeats'] < 1:
        raise ValueError('Comparison must include at least one repetition')
    # Each policy occupies each execution position once per complete group of N repeats.
    schedule = []
    for repeat in range(cfg['repeats']):
        offset = repeat % len(names)
        order = names[offset:] + names[:offset]
        schedule.append({'repeat': repeat + 1, 'order': order})
    return {'experiment': config['experiment'], 'group': group, 'windows': config['windows'][group],
            'frames_per_run': _window_size(config['windows'][group]), 'model': config['model'],
            'run': config['run'], 'policies': [asdict(Policy(**policies[n])) for n in names],
            'schedule': schedule,
            'runs': len(names) * cfg['repeats'], 'gpu_match_tolerance': cfg['gpu_match_tolerance']}


def _identity(manifest):
    keys = ('input_sha256', 'model', 'supported_classes', 'scoring', 'windows', 'warmup', 'fps',
            'paced', 'save_video', 'tracker_max_age')
    result = {key: manifest[key] for key in keys}
    result['environment'] = _hardware_identity(manifest['environment'])
    return result


def _energy_savings(baseline: dict, candidate: dict):
    if (baseline.get('status') != 'measured' or candidate.get('status') != 'measured'
            or any(e.get('process_check') != 'no_foreign_process_observed'
                   for e in (baseline, candidate))
            or any(not baseline.get(k) or baseline[k] != candidate.get(k)
                   for k in ('device_uuid', 'scope', 'method'))):
        return None
    from .energy import savings_percent
    return savings_percent(baseline['joules_per_frame'], candidate['joules_per_frame'])


def _row(path, m):
    p, quality, env = m['policy'], m['quality'], m['environment']
    row = {'run': str(path.resolve()), 'policy': p['name'], 'frames': m['frames'],
           'calls_fraction': m['call_fraction'], 'gt_precision_pilot': quality['precision'],
           'gt_recall_pilot': quality['recall'], 'gt_f1_pilot': quality['f1'],
           'event_recall_3f': quality['events']['event_recall_3f'],
           'never_detected': quality['events']['never_detected'],
           'detector_name': env['detector_name'], 'checkpoint_hash': env['checkpoint_hash']}
    for k in ('interval', 'novelty_threshold', 'uncertainty_threshold', 'max_refresh'):
        row[k] = p[k]
    for k in ('gpu_detector_ms_per_frame', 'cpu_prediction_gate_ms_per_frame',
              'cpu_tracking_gate_ms_per_frame', 'offline_effective_fps', 'peak_gpu_memory_mb',
              'mean_latency_ms', 'p50_latency_ms', 'p95_latency_ms',
              'paced_deadline_miss_fraction', 'run_dataset_wall_s'):
        row[k] = m.get(k)
    confirmed = quality['events']['entrants']['detector_confirmed']
    row['new_objects'] = confirmed['eligible']
    for horizon in (0, 1, 3, 5):
        row[f'new_objects_confirmed_recall_{horizon}f'] = confirmed[f'event_recall_{horizon}f']
        row[f'new_objects_eligible_{horizon}f'] = confirmed[f'eligible_{horizon}f']
    row['p95_new_object_confirmed_delay_frames'] = confirmed['p95_detected_delay_frames']
    row['new_objects_never_confirmed'] = confirmed['never_detected']
    row['mean_new_object_confirmed_delay_frames'] = confirmed['mean_detected_delay_frames']
    row['energy_status'] = m['energy']['status']
    row['energy_method'] = m['energy'].get('method')
    row['energy_process_check'] = m['energy'].get('process_check', 'unknown')
    row['gpu_joules_per_frame'] = m['energy']['joules_per_frame']
    return row


def _comparison_input(path):
    metrics, manifest, _ = read_bundle(path)
    require_unprofiled(manifest)
    return metrics, _identity(manifest)


def _paired_rows(inputs, matched_gpu, tolerance):
    if not math.isfinite(tolerance) or not 0 <= tolerance < 1:
        raise ValueError('GPU time match tolerance must be in [0, 1)')
    if not inputs:
        raise ValueError('Provide a nonempty list of distinct run bundles')
    if len({metrics['run_id'] for metrics, _ in inputs}) != len(inputs):
        raise ValueError('Repeated run identity: copies of one run are the same observation')
    first, reference = inputs[0]
    for m, current in inputs:
        differences = [k for k in reference if reference[k] != current[k]]
        if differences or m['frames'] != first['frames']:
            path = m['run_dir']
            raise ValueError(f'Incompatible run {path}: {", ".join(differences) or "frame count"}')
    if matched_gpu:
        times = [m['gpu_detector_ms_per_frame'] for m, _ in inputs]
        if (len(times) < 2 or reference['environment']['device'] != 'cuda'
                or not reference['environment']['gpu_uuid']
                or any(not _positive(t) for t in times) or max(times) > min(times) * (1 + tolerance)):
            raise ValueError('Runs do not satisfy the declared measured GPU ms/frame tolerance')
    baselines = [m for m, _ in inputs if m['policy']['name'] == 'full']
    rows = []
    for m, _ in inputs:
        row = _row(Path(m['run_dir']), m)
        row['gpu_energy_savings_pct_vs_full'] = (_energy_savings(baselines[0]['energy'], m['energy'])
                                                  if len(baselines) == 1 else None)
        if len(baselines) == 1:
            base = baselines[0]
            row['f1_change_vs_full'] = m['quality']['f1'] - base['quality']['f1']
            row['p95_latency_change_ms_vs_full'] = m['p95_latency_ms'] - base['p95_latency_ms']
        else:
            row['f1_change_vs_full'] = row['p95_latency_change_ms_vs_full'] = None
        row['matched_gpu'] = matched_gpu
        rows.append(row)
    return rows


def _write_csv(out: Path, rows):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f'.{out.name}-{uuid4().hex}.tmp')
    try:
        with tmp.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


def analyze(paths, out: Path, *, matched_gpu=False, tolerance=0.05) -> dict:
    paths = [Path(p).resolve() for p in paths]
    if len(set(paths)) != len(paths):
        raise ValueError('Provide a nonempty list of distinct run bundles')
    rows = _paired_rows([_comparison_input(p) for p in paths], matched_gpu, tolerance)
    _write_csv(out, rows)
    return {'saved': str(Path(out).resolve()), 'rows': len(rows), 'matched_gpu': matched_gpu,
            'tolerance': tolerance, 'scoring': 'class-restricted pilot IoU'}


def compare(config: dict, data: Path, out: Path, *, dry_run=False, group='development',
            detector_factory=None, qualification=None) -> dict:
    plan = _plan(config, group)
    if dry_run:
        return dict(plan, dry_run=True)
    factory = detector_factory or detector_from_config
    directory = reserve_directory(Path(out))
    atomic_json(directory / 'plan.json', plan)
    receipt = {'status': 'running', 'run_dir': str(directory.resolve()), 'completed_runs': []}
    atomic_json(directory / 'campaign.json', receipt)
    try:
        from .data import window_inventory
        inventory = [window_inventory(Path(data), w, config['model']['evaluated_visdrone_ids'])
                     for w in plan['windows']] if group == 'development' else []
        if group == 'development':
            receipt['development_clip_inventory'] = inventory
            if (config['experiment'] == 'visdrone_vid_coco_pilot'
                    and not any(clip['new_after_start'] for clip in inventory)):
                raise ValueError('The development pilot must contain an annotated new object after frame one')
        if config['model']['backend'] == 'torchvision' and qualification is None:
            qualification = qualify(config, data, directory / 'qualification', factory)['run_dir']
        detector = factory(config)
        if config['model']['backend'] == 'torchvision':
            receipt['qualification'] = _validate_qualification(qualification, config, data, detector)
        policies = {p['name']: Policy(**p) for p in plan['policies']}
        rows = []
        reference = None
        for block in plan['schedule']:
            inputs = []
            for name in block['order']:
                path = directory / f"repeat-{block['repeat']:02d}" / name
                metrics = _run(config, data, path, detector, policies[name], group)
                path = Path(metrics['run_dir'])
                measurement = _comparison_input(path)
                _, identity = measurement
                if ('qualification' in receipt
                        and identity['environment'] != receipt['qualification']['environment']):
                    raise ValueError('Measured run environment differs from its GPU qualification')
                if reference is not None and identity != reference:
                    raise ValueError('Experiment inputs, software, or hardware changed between runs')
                reference = identity
                inputs.append(measurement)
                receipt['completed_runs'].append(str(path.relative_to(directory.resolve())))
                atomic_json(directory / 'campaign.json', receipt)
            for row in _paired_rows(inputs, False, plan['gpu_match_tolerance']):
                row['run'] = str(Path(row['run']).relative_to(directory))
                rows.append(dict(repeat=block['repeat'], **row))
        _write_csv(directory / 'comparison.csv', rows)
        summary = {}
        for name in policies:
            selected = [r for r in rows if r['policy'] == name]
            savings = [r['gpu_energy_savings_pct_vs_full'] for r in selected]
            summary[name] = {'repeats': len(selected), 'mean_gpu_ms_per_input_frame':
                             mean(r['gpu_detector_ms_per_frame'] for r in selected),
                             'energy_pairs_measured': sum(s is not None for s in savings),
                             'mean_paired_gpu_energy_savings_pct':
                                 mean(savings) if all(s is not None for s in savings) else None}
            summary[name]['mean_paired_f1_change_vs_full'] = mean(r['f1_change_vs_full'] for r in selected)
            summary[name]['mean_paired_p95_latency_change_ms_vs_full'] = mean(
                r['p95_latency_change_ms_vs_full'] for r in selected)
        receipt.update(status='complete', schedule=plan['schedule'], research_benchmark_valid=config['model']['backend'] == 'torchvision',
                       comparison_csv=str((directory / 'comparison.csv').resolve()), summary=summary)
    except BaseException as exc:
        receipt.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        atomic_json(directory / 'campaign.json', receipt)
        raise
    atomic_json(directory / 'campaign.json', receipt)
    return receipt


def verify(out: Path) -> dict:
    from .rescore import rescore_run
    from .synthetic import generate
    directory = reserve_directory(Path(out))
    data = generate(directory / 'data', frames=14, size=160)
    names = ['full', 'fixed', 'frame_diff', 'uncertainty', 'predictive']
    window = [{'sequence': 'toy_drone_001', 'start': 1, 'end': 14}]
    config = {'experiment': 'release-fixture', 'model': {'backend': 'toy', 'device': 'cpu',
              'architecture': 'toy', 'weights': 'toy', 'evaluated_visdrone_ids': [4, 9],
              'precision': 'fp32', 'score_threshold': 0.4}, 'windows': {'development': window},
              'run': {'warmup': 0, 'fps': 15., 'paced': False, 'tracker_max_age': 16},
              'policies': [{'name': n} for n in names], 'comparison': {'policies': names,
                            'repeats': 1, 'gpu_match_tolerance': .05}}
    result = compare(config, data, directory / 'campaign')
    for relative in result['completed_runs']:
        bundle = Path(result['run_dir']) / relative
        report = rescore_run(bundle, data)
        if not report['matches_saved_quality']:
            raise ValueError(f'Recomputed quality differs in {bundle}')
        if relative.endswith('/full') and (report['quality']['tp'], report['quality']['fp'],
                                           report['quality']['fn']) != (22, 0, 0):
            raise ValueError('Full detector failed fixture with 14 car and 8 bus observations')
    return {'verified': True, 'run_dir': str(directory.resolve()), 'campaign': result['run_dir'],
            'policies': names, 'frames_per_policy': 14, 'research_benchmark_valid': False}
