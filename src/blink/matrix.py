"""Benchmark the eight detector execution variants with fixed policy settings."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from .artifacts import atomic_json, read_bundle, reserve_directory
from .campaign import _hardware_identity, _run, _write_csv, detector_from_config
from .policies import Policy


DEFAULT_POLICIES = ('full', 'fixed', 'predictive')
VARIANTS = {
    'baseline': ('fp32', 'fp32', 'eager'),
    'A': ('amp', 'fp32', 'eager'),
    'B': ('fp32', 'uint8', 'eager'),
    'C': ('fp32', 'fp32', 'compiled'),
    'AB': ('amp', 'uint8', 'eager'),
    'AC': ('amp', 'fp32', 'compiled'),
    'BC': ('fp32', 'uint8', 'compiled'),
    'ABC': ('amp', 'uint8', 'compiled'),
}
MODEL_AXES = ('precision', 'upload_dtype', 'backbone_mode')


def _average_power(energy: dict) -> float | None:
    if energy['status'] != 'measured':
        return None
    seconds = sum(interval['end_monotonic_s'] - interval['start_monotonic_s']
                  for interval in energy['intervals'])
    return energy['joules'] / seconds if seconds > 0 else None


def benchmark_matrix(config: dict, data: Path, out: Path, *, group='development',
                     policies=(), variants=(), repeats=1, dry_run=False) -> dict:
    base_model = config['model']
    if base_model['backend'] != 'torchvision' or base_model['device'] != 'cuda':
        raise ValueError('The detector matrix requires TorchVision with device=cuda')
    if repeats < 1:
        raise ValueError('Matrix repetitions must be positive')
    if group not in ('development', 'heldout'):
        raise ValueError('Choose development or heldout windows for the detector matrix')
    configured = {p['name']: Policy(**p) for p in config['policies']}
    policies = tuple(policies or DEFAULT_POLICIES)
    variants = tuple(variants or VARIANTS)
    if any(name not in configured for name in policies) or len(set(policies)) != len(policies):
        raise ValueError('Select distinct policy names present in the experiment config')
    if any(name not in VARIANTS for name in variants) or len(set(variants)) != len(variants):
        raise ValueError('Select distinct matrix run names')
    if config['run']['warmup'] == 0 and any('C' in name for name in variants):
        raise ValueError('Compiled matrix runs need at least one warmup frame')

    cases = [(policy, variant) for policy in policies for variant in variants]
    jobs = []
    for repeat in range(repeats):
        offset = repeat % len(cases)
        for policy, variant in cases[offset:] + cases[:offset]:
            run = variant if repeats == 1 else f'{variant}-{repeat + 1:02d}'
            axes = dict(zip(MODEL_AXES, VARIANTS[variant]))
            jobs.append({'policy': policy, 'run': run, 'variant': variant,
                         'repeat': repeat + 1, 'model': {**base_model, **axes}})
    plan = {'group': group, 'windows': config['windows'][group], 'settings': config['run'],
            'policies': [asdict(configured[name]) for name in policies],
            'runs': len(jobs), 'jobs': jobs}
    if dry_run:
        return {'dry_run': True, **plan}

    directory = reserve_directory(out)
    csv_path = directory / 'matrix.csv'
    receipt_path = directory / 'matrix.json'
    receipt = {**plan, 'status': 'running', 'csv': str(csv_path), 'completed': []}
    atomic_json(receipt_path, receipt)
    rows = []
    reference = None
    try:
        for job in jobs:
            policy, run, model = job['policy'], job['run'], job['model']
            effective = deepcopy(config)
            effective['model'] = model
            detector = detector_from_config(effective)
            result = _run(effective, data, directory / policy / run, detector, configured[policy], group)
            del detector
            path = Path(result['run_dir'])
            metrics, manifest, _ = read_bundle(path)
            identity = (manifest['input_sha256'], _hardware_identity(manifest['environment']))
            if reference is not None and reference != identity:
                raise ValueError('Inputs, checkpoint, hardware, or software changed during the matrix')
            reference = identity
            rows.append({
                'policy': policy,
                'run': run,
                'forward precision': model['precision'],
                'cpu-> gpu upload': model['upload_dtype'],
                'backbone': model['backbone_mode'],
                'overall latency': metrics['mean_latency_ms'],
                'p95 latency': metrics['p95_latency_ms'],
                'boxes': metrics['boxes'],
                'detector calls': metrics['detector_calls'],
                'GPU power usage': _average_power(metrics['energy']),
                'accuracy': metrics['quality']['f1'],
            })
            _write_csv(csv_path, rows)
            receipt['completed'].append(str(path.relative_to(directory)))
            atomic_json(receipt_path, receipt)
    except BaseException as exc:
        receipt.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        atomic_json(receipt_path, receipt)
        raise
    receipt['status'] = 'complete'
    atomic_json(receipt_path, receipt)
    return {'runs': len(rows), 'csv': str(csv_path), 'run_dir': str(directory)}