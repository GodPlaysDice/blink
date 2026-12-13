import csv
from pathlib import Path
from statistics import mean

import pytest

from blink import performance
from blink.detectors import ToyDetector
from blink.policies import Policy
from blink.runner import run_dataset
from blink.synthetic import generate


@pytest.mark.parametrize('policy, expected_refreshes', [(Policy('fixed', interval=2), 3), (Policy('full'), 6)])
def test_report_reconciles_per_frame_stages_and_empty_cohorts(tmp_path, policy, expected_refreshes):
    data = generate(tmp_path / 'data', frames=6, size=96)
    bundle = tmp_path / 'run'
    metrics = run_dataset(data, bundle, ToyDetector(), policy, warmup=0)
    report = performance.performance_report(bundle)
    summary = report['summary']
    assert summary['frames'] == 6
    assert summary['detector_calls'] == expected_refreshes
    assert summary['offline_effective_fps'] == pytest.approx(6 / summary['active_pipeline_wall_s'])
    assert summary['p95_latency_ms'] == metrics['p95_latency_ms']
    assert summary['run_dataset_wall_s'] == metrics['run_dataset_wall_s']
    assert summary['energy']['status'] == 'unavailable' and summary['energy']['joules_per_frame'] is None
    assert summary['pilot_quality']['f1'] == metrics['quality']['f1']
    confirmed = metrics['quality']['events']['entrants']['detector_confirmed']
    assert summary['pilot_quality']['new_objects_never_confirmed'] == confirmed['never_detected']
    assert summary['peak_gpu_memory_mb'] is None
    assert report['windows'][0]['end'] == 6 and report['policy']['name'] == policy.name

    with (bundle / 'timings.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    for name, action in [('all', None), ('refresh', '1'), ('propagated', '0')]:
        selected = [row for row in rows if action is None or row['action'] == action]
        cohort = report['cohorts'][name]
        assert cohort['frames'] == len(selected)
        stages = cohort['mean_stage_wall_ms']
        assert cohort['mean_detector_cuda_ms'] is None
        if not selected:
            assert all(value is None for value in stages.values())
            assert all(value is None for value in cohort['mean_detector_stage_wall_ms'].values())
            continue
        assert sum(stages.values()) == pytest.approx(mean(float(r['frame_processing_ms']) for r in selected))
        for key in ('decode_ms', 'predict_ms', 'gate_ms', 'association_ms', 'detect_call_ms'):
            assert stages[key] == pytest.approx(mean(float(r[key]) for r in selected))
        assert cohort['mean_detector_stage_wall_ms']['detector_wall_ms'] == pytest.approx(
            mean(float(r['detector_wall_ms']) for r in selected))
    costs = report['cohorts']['all']['mean_stage_wall_ms']
    assert report['stage_rank_by_mean_wall_ms'] == sorted(costs, key=costs.get, reverse=True)


def test_cuda_and_nested_detector_times_remain_separate():
    totals = dict(decode_ms=2, predict_ms=0, association_ms=1, gate_ms=2,
                  detect_call_ms=19, frame_processing_ms=25, unattributed_ms=1,
                  preprocess_ms=2, h2d_ms=3, gpu_input_conversion_ms=2,
                  detector_wall_ms=8, post_ms=3,
                  detector_cuda_ms=8)
    values = performance._cohort(totals, 2, has_cuda=True)
    assert sum(values['mean_stage_wall_ms'].values()) == values['mean_frame_processing_ms'] == 12.5
    assert values['mean_stage_wall_ms']['detect_call_ms'] == 9.5
    assert sum(values['mean_detector_stage_wall_ms'].values()) == 9
    assert values['mean_detector_stage_wall_ms']['gpu_input_conversion_ms'] == 1
    assert values['mean_detector_cuda_ms'] == 4


def test_report_requires_same_csv_bytes_that_were_validated(tmp_path, monkeypatch):
    data = generate(tmp_path / 'data', frames=4, size=96)
    bundle = tmp_path / 'run'
    run_dataset(data, bundle, ToyDetector(), Policy('full'), warmup=0)
    original = performance.read_bundle

    def change_after_validation(directory):
        checked = original(directory)
        with (Path(directory) / 'timings.csv').open('ab') as stream:
            stream.write(b'\n')
        return checked

    monkeypatch.setattr(performance, 'read_bundle', change_after_validation)
    with pytest.raises(ValueError, match='Timing checksum mismatch'):
        performance.performance_report(bundle)


def test_report_rejects_diagnostic_timings(monkeypatch):
    monkeypatch.setattr(performance, 'read_bundle', lambda _: ({}, {'profiled': True}, {}))
    with pytest.raises(ValueError):
        performance.performance_report('diagnostic')
