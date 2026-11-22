"""Collect a diagnostic trace of the same frame loop used for benchmark runs."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path

import ijson

from .artifacts import atomic_json, read_bundle, reserve_directory
from .campaign import detector_from_config
from .data import sha256
from .policies import Policy
from .runner import run_dataset


class PipelineProfiler:
    """The runner controls capture boundaries; normal runs do not load the profiler."""

    def __init__(self, device: str):
        from torch import profiler

        activities = [profiler.ProfilerActivity.CPU]
        if device == 'cuda':
            if profiler.ProfilerActivity.CUDA not in profiler.supported_activities():
                raise RuntimeError('CUDA kernel tracing is unavailable in this PyTorch environment')
            activities.append(profiler.ProfilerActivity.CUDA)
        self._session = profiler.profile(activities=activities, record_shapes=True, profile_memory=True)
        self.span = profiler.record_function

    def capture(self):
        return self._session

    def step(self):
        self._session.step()

    def export(self, path: Path):
        partial = path.with_suffix('.partial.json')
        self._session.export_chrome_trace(str(partial))
        partial.replace(path)


def _trace_evidence(path: Path, frames: int, calls: int, device: str) -> dict:
    stages = Counter()
    kernels = 0
    # A short operator trace can occupy hundreds of MB. Read one event at a time.
    with path.open('rb') as stream:
        for event in ijson.items(stream, 'traceEvents.item'):
            if event.get('ph') != 'X':
                continue
            name = event.get('name', '')
            if event.get('cat') == 'user_annotation' and name.startswith('blink.'):
                stages[name] += 1
            elif event.get('cat') == 'kernel':
                kernels += 1
    for stage, expected in (('decode', frames), ('gate', frames), ('detect', calls), ('journal', frames)):
        if stages[f'blink.frame.{stage}'] != expected:
            raise ValueError(f'Incomplete profile: expected {expected} {stage} ranges, '
                             f'found {stages[f"blink.frame.{stage}"]}')
    if device == 'cuda' and not kernels:
        raise ValueError('The CUDA trace contains no device kernel events. Check CUPTI availability.')
    return {'stage_counts': dict(stages), 'cuda_kernel_events': kernels}


def profile_pipeline(config: dict, data: Path, out: Path, policy_name: str, frames: int) -> dict:
    if type(frames) is not int or frames < 1:
        raise ValueError('--frames must be a positive integer')
    selected = next((p for p in config['policies'] if p['name'] == policy_name), None)
    if selected is None:
        raise ValueError(f'Policy {policy_name!r} is missing from the experiment config')
    policy = Policy(**selected)
    window = dict(config['windows']['development'][0])
    window['end'] = min(window['end'], window['start'] + frames - 1)
    count = window['end'] - window['start'] + 1
    output = reserve_directory(out)
    record = {
        'schema_version': 1, 'status': 'running', 'profiled': True, 'output_dir': str(output),
        'experiment': config['experiment'], 'group': 'development', 'window': window,
        'requested_frames': frames, 'frames': count, 'policy': asdict(policy),
        'run_dir': 'run', 'trace': 'trace.json',
        'scope': 'Active frame loop after warm-up, including frame processing and journaling',
        'warning': 'Profiler overhead affects timings and board energy. Use unprofiled benchmark runs for comparisons.',
    }
    report = output / 'profile.json'
    atomic_json(report, record)
    try:
        detector = detector_from_config(config)
        profiler = PipelineProfiler(detector.device)
        settings = config['run']
        run = run_dataset(data, output / 'run', detector, policy, windows=[window], config=config,
                          fps=settings['fps'], paced=settings['paced'], warmup=settings['warmup'],
                          tracker_max_age=settings['tracker_max_age'], profiler=profiler)
        trace = output / record['trace']
        profiler.export(trace)
        del profiler
        metrics, manifest, receipt = read_bundle(run['run_dir'])
        if (not manifest.get('profiled') or not metrics.get('profiled')
                or manifest['windows'] != [window] or metrics['frames'] != count):
            raise ValueError('Profile workload differs from the completed diagnostic run')
        record.update(run_dir=str(Path(run['run_dir']).relative_to(output)),
                      run_id=receipt['run_id'], input_sha256=manifest['input_sha256'],
                      model=manifest['model'], environment=manifest['environment'],
                      detector_calls=metrics['detector_calls'], warmup=manifest['warmup'],
                      trace_sha256=sha256(trace))
        record.update(_trace_evidence(trace, count, metrics['detector_calls'], detector.device))
        record['status'] = 'complete'
        atomic_json(report, record)
        return record
    except BaseException as exc:
        atomic_json(report, {**record, 'status': 'failed', 'error_type': type(exc).__name__,
                             'error': str(exc)})
        raise
