"""Run each profiler through the CLI and check the actual Kineto trace events."""
import json
import os
from collections import Counter
from pathlib import Path

import pytest
import yaml

from blink.artifacts import read_bundle
from blink.campaign import analyze
from blink.cli import _reference_config, main
from blink.data import discover_sequences, input_fingerprint, sha256
from blink.synthetic import generate


pytestmark = pytest.mark.skipif(os.environ.get('BLINK_TEST_TORCHVISION') != '1',
                                reason='Set BLINK_TEST_TORCHVISION=1 for native profiler tests')


def _trace_spans(path):
    events = json.loads(path.read_bytes())['traceEvents']
    spans = [e for e in events if e.get('ph') == 'X']
    assert any(e.get('name', '').startswith('aten::') and e['dur'] > 0 for e in spans)
    return spans


@pytest.mark.parametrize(('name', 'requested', 'actions'), [
    ('full', 2, [1, 1]),
    ('predictive', 12, [1, 0, 1]),
])
def test_profile_pipeline_captures_policy_on_frozen_window(tmp_path, capsys, name, requested, actions):
    data = generate(tmp_path / 'data', frames=7, size=96)
    config = yaml.safe_load(_reference_config().read_text())
    config['model']['device'] = 'cpu'
    config['run']['warmup'] = 1
    window = {'sequence': 'toy_drone_001', 'start': 3, 'end': 5}
    config['windows']['development'] = [window]
    # Exercise prediction, propagation and a refresh independently of the COCO model's accuracy.
    predictive = next(policy for policy in config['policies'] if policy['name'] == 'predictive')
    predictive.update(max_refresh=2, novelty_threshold=1.0, uncertainty_threshold=3.0)
    config_path = tmp_path / 'frozen.yaml'
    config_path.write_text(yaml.safe_dump(config))
    out = tmp_path / 'diagnostics'
    main(['profile-pipeline', '--config', str(config_path), '--data', str(data),
          '--policy', name, '--frames', str(requested), '--out', str(out)])
    result = json.loads(capsys.readouterr().out)
    profile = json.loads((out / 'profile.json').read_text())
    trace = out / profile['trace']
    bundle = out / profile['run_dir']
    metrics, manifest, _ = read_bundle(bundle)
    frames = [json.loads(line) for line in (bundle / 'frames.jsonl').read_text().splitlines()]

    assert result == profile
    assert profile['status'] == 'complete'
    assert profile['profiled'] and manifest['profiled'] and metrics['profiled']
    assert metrics['warmup_calls'] == 1
    assert profile['requested_frames'] == requested
    assert profile['frames'] == metrics['frames'] == len(actions)
    actual_window = {**window, 'end': window['start'] + len(actions) - 1}
    assert profile['window'] == actual_window and manifest['windows'] == [actual_window]
    assert [event['frame_index'] for event in frames] == list(range(3, 3 + len(actions)))
    assert [event['timing']['action'] for event in frames] == actions
    assert profile['policy']['name'] == manifest['policy']['name'] == name
    assert profile['environment'] == manifest['environment']
    assert profile['model'] == manifest['model']
    fingerprint = input_fingerprint(data, discover_sequences(data, windows=[actual_window]))
    assert profile['input_sha256'] == manifest['input_sha256'] == fingerprint
    assert profile['trace_sha256'] == sha256(trace)
    assert profile['cuda_kernel_events'] == 0

    spans = _trace_spans(trace)
    counts = Counter(event['name'] for event in spans if event['name'].startswith('blink.'))
    assert profile['stage_counts'] == dict(counts)
    for stage in ('decode', 'gate', 'journal'):
        assert counts['blink.frame.' + stage] == len(actions)
    assert counts['blink.frame.detect'] == sum(actions)
    for stage in ('preprocess', 'forward', 'post'):
        assert counts['blink.detector.' + stage] == sum(actions)
    for stage in ('predict', 'novelty'):
        assert counts['blink.frame.' + stage] == (len(actions) - 1 if name == 'predictive' else 0)
    assert counts['blink.frame.association'] == (sum(actions) if name == 'predictive' else 0)
    assert counts['blink.detector.h2d'] == 0

    with pytest.raises(ValueError, match='(?i)profiled'):
        analyze([bundle], tmp_path / 'comparison.csv')
    assert not (tmp_path / 'comparison.csv').exists()


def test_legacy_detector_profile_exports_native_cpu_operators(tmp_path, capsys):
    data = generate(tmp_path / 'data', frames=2, size=96)
    trace = tmp_path / 'single-forward.json'
    main(['profile', '--device', 'cpu', '--arch', 'mobile320', '--data', str(data),
          '--out', str(trace)])
    result = json.loads(capsys.readouterr().out)
    assert Path(result['trace']) == trace
    _trace_spans(trace)


def test_cuda_capture_requires_actual_device_activity(tmp_path):
    from blink.profiling import _trace_evidence

    trace = tmp_path / 'trace.json'
    events = [{'ph': 'X', 'cat': 'user_annotation', 'name': f'blink.frame.{name}'}
              for name in ('decode', 'gate', 'detect', 'journal')]
    trace.write_text(json.dumps({'traceEvents': events}))
    with pytest.raises(ValueError, match='no device kernel events'):
        _trace_evidence(trace, 1, 1, 'cuda')
