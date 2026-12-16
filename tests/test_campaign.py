import csv
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from blink.campaign import analyze, compare, qualify, verify
from blink.config import load_config
from blink.synthetic import generate


def fixture_config():
    return {
        'experiment': 'test',
        'model': {'backend': 'toy', 'device': 'cpu', 'precision': 'fp32',
                  'score_threshold': .4, 'architecture': 'toy', 'weights': 'toy',
                  'evaluated_visdrone_ids': [4, 9]},
        'run': {'fps': 15., 'paced': False, 'warmup': 0, 'tracker_max_age': 16},
        'windows': {'development': [{'sequence': 'toy_drone_001', 'start': 2, 'end': 6}]},
        'policies': [{'name': 'full'}, {'name': 'fixed', 'interval': 2}, {'name': 'predictive'}],
        'comparison': {'policies': ['full', 'fixed', 'predictive'], 'repeats': 3,
                       'gpu_match_tolerance': .05}}


def test_dry_plan_resolves_reference_without_creating_files(tmp_path):
    config = load_config(Path(__file__).resolve().parents[1] / 'configs/reference.yaml')
    plan = compare(config, tmp_path / 'missing-data', tmp_path / 'result', dry_run=True)
    assert not (tmp_path / 'result').exists()
    assert plan['runs'] == 3 and plan['frames_per_run'] == 180
    assert plan['policies'][0]['compensate_camera'] is False
    assert plan['schedule'] == [{'repeat': 1, 'order': ['full', 'fixed', 'predictive']}]


def test_custom_comparison_repeats_rotate_policies(tmp_path):
    config = load_config(Path(__file__).resolve().parents[1] / 'configs/reference.yaml')
    config['comparison']['repeats'] = 3
    plan = compare(config, tmp_path / 'missing-data', tmp_path / 'result', dry_run=True)
    assert plan['runs'] == 9 and len(plan['schedule']) == 3
    for pos in range(3):
        assert {r['order'][pos] for r in plan['schedule']} == {'full', 'fixed', 'predictive'}


def test_cpu_verify_and_rescore(tmp_path):
    first = verify(tmp_path / 'verify')
    second = verify(tmp_path / 'verify')
    assert first['verified'] and len(first['policies']) == 5
    assert first['run_dir'] != second['run_dir']
    assert first['research_benchmark_valid'] is False


def test_repeats_pair_and_reject_incompatible_windows(tmp_path):
    data = generate(tmp_path / 'frames', frames=12, size=160)
    config = fixture_config()
    result = compare(config, data, tmp_path / 'study')
    assert result['status'] == 'complete'
    assert result['summary']['fixed']['repeats'] == 3
    assert result['summary']['fixed']['energy_pairs_measured'] == 0
    with Path(result['comparison_csv']).open() as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 9
    assert all(r['gpu_energy_savings_pct_vs_full'] == '' for r in rows)
    assert all(r['f1_change_vs_full'] == '0.0' for r in rows if r['policy'] == 'full')
    first_bundle = Path(result['run_dir']) / result['completed_runs'][0]
    copied = tmp_path / 'copied'
    shutil.copytree(first_bundle, copied)
    with pytest.raises(ValueError, match='Repeated run identity'):
        analyze([first_bundle, copied], tmp_path / 'duplicates.csv')
    config['windows']['development'][0]['start'] = 1
    config['comparison']['repeats'] = 1
    other = compare(config, data, tmp_path / 'study')
    first, second = Path(result['run_dir']), Path(other['run_dir'])
    paths = [first / result['completed_runs'][0], second / other['completed_runs'][0]]
    with pytest.raises(ValueError, match='Incompatible run'):
        analyze(paths, tmp_path / 'incompatible.csv')
    assert not (tmp_path / 'incompatible.csv').exists()
    with pytest.raises(ValueError, match='measured GPU ms/frame'):
        analyze([first / p for p in result['completed_runs'][:2]], tmp_path / 'out.csv', matched_gpu=True)


def test_interrupted_comparison_preserves_progress(tmp_path, monkeypatch):
    import blink.campaign as campaign
    data = generate(tmp_path / 'frames', frames=8, size=160)
    original = campaign._run

    def interrupt(config, data, path, detector, policy, group):
        if policy.name == 'fixed':
            raise KeyboardInterrupt
        return original(config, data, path, detector, policy, group)

    monkeypatch.setattr(campaign, '_run', interrupt)
    with pytest.raises(KeyboardInterrupt):
        compare(fixture_config(), data, tmp_path / 'study')
    receipt = json.loads((tmp_path / 'study' / 'campaign.json').read_text())
    assert receipt['status'] == 'failed' and receipt['completed_runs'] == ['repeat-01/full']
    assert not (tmp_path / 'study' / 'comparison.csv').exists()
    monkeypatch.setattr(campaign, '_run', original)
    completed = compare(fixture_config(), data, tmp_path / 'study')
    assert completed['status'] == 'complete'
    assert Path(completed['run_dir']) != tmp_path / 'study'


def test_qualification_needs_real_cuda(tmp_path):
    with pytest.raises(ValueError, match='TorchVision'):
        qualify(fixture_config(), tmp_path, tmp_path / 'result')


def test_missing_sensor_and_signed_savings():
    from blink.campaign import _energy_savings
    base = {'status': 'measured', 'method': 'nvml_counter', 'device_uuid': 'GPU-abc',
            'scope': 'gpu_board', 'process_check': 'no_foreign_process_observed',
            'joules_per_frame': 2.0}
    assert _energy_savings(base, {**base, 'joules_per_frame': 3}) == pytest.approx(-50)
    assert _energy_savings(base, {**base, 'joules_per_frame': 0.5}) == pytest.approx(75)
    assert _energy_savings(base, {**base, 'method': 'nvml_sampled_power'}) is None
    assert _energy_savings(base, {**base, 'status': 'unavailable'}) is None
    assert _energy_savings(base, {**base, 'process_check': 'unknown'}) is None
    legacy = {k: v for k, v in base.items() if k != 'process_check'}
    assert _energy_savings(legacy, base) is None


def test_qualification_checks_each_cuda_event(tmp_path):
    import blink.campaign as campaign

    env = {'device': 'cuda', 'detector_name': 'torchvision-mobile320', 'gpu_name': 'test',
           'gpu_uuid': 'GPU-test', 'gpu_driver': 'test-driver',
           'git_commit': 'a' * 40, 'git_dirty': False}
    metrics = {'policy': {'name': 'full'}, 'detector_calls': 30, 'frames': 30, 'environment': env,
               'energy': {'status': 'unavailable', 'reason': 'test sensor unsupported'}}
    manifest = {'warmup': 3, 'paced': False, 'save_video': False, 'input_sha256': 'test-input'}
    timings = tmp_path / 'timings.csv'
    timings.write_text('action,detector_cuda_ms\n' + '1,1.1\n' * 30)
    hashes = {'timings.csv': hashlib.sha256(timings.read_bytes()).hexdigest()}
    bundle = metrics, manifest, {'files_sha256': hashes}
    assert campaign._qualification_report(tmp_path, bundle)['energy_status'] == 'unavailable'
    timings.write_text('action,detector_cuda_ms\n' + '1,1.1\n' * 29 + '1,0\n')
    with pytest.raises(ValueError, match='validated completion receipt'):
        campaign._qualification_report(tmp_path, bundle)
    hashes['timings.csv'] = hashlib.sha256(timings.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='30 timed'):
        campaign._qualification_report(tmp_path, bundle)


def test_equal_compute_analysis_uses_measured_ms_per_input_frame(tmp_path, monkeypatch):
    from copy import deepcopy
    import blink.campaign as campaign
    first, second = (tmp_path / name for name in ('first', 'second'))
    manifests = dict(windows=[], warmup=0, save_video=False, paced=False, fps=15, model={},
                     scoring={}, input_sha256='abc', supported_classes=[4], tracker_max_age=16,
                     environment={'device': 'cuda', 'gpu_uuid': 'GPU-test'})
    record = {'run_id': 'first', 'run_dir': str(first), 'policy': {'name': 'fixed'}, 'frames': 100,
              'gpu_detector_ms_per_frame': 1.0}
    records = {first: record, second: deepcopy(record)}
    records[second]['run_id'] = 'second'
    records[second]['run_dir'] = str(second)
    records[second]['gpu_detector_ms_per_frame'] = 1.04
    monkeypatch.setattr(campaign, 'read_bundle', lambda p: (records[p], manifests, {}))
    monkeypatch.setattr(campaign, '_row', lambda p, m: {'run': str(p)})
    def evaluate_pair():
        return campaign.analyze([first, second], tmp_path / 'pairs.csv', matched_gpu=True)

    assert evaluate_pair()['matched_gpu']
    records[second]['gpu_detector_ms_per_frame'] = 1.06
    with pytest.raises(ValueError, match='tolerance'):
        evaluate_pair()
    records[second]['gpu_detector_ms_per_frame'] = 1.0
    manifests['environment']['gpu_uuid'] = None
    with pytest.raises(ValueError, match='measured GPU'):
        evaluate_pair()


def test_first_measurement_must_match_qualification(tmp_path, monkeypatch):
    import blink.campaign as campaign
    from blink.detectors import ToyDetector

    config = fixture_config()
    config['model']['backend'] = 'torchvision'
    data = generate(tmp_path / 'frames', frames=8, size=160)
    monkeypatch.setattr(campaign, '_validate_qualification',
                        lambda *args: {'environment': {'gpu_uuid': 'changed'}})
    with pytest.raises(ValueError, match='differs from its GPU qualification'):
        compare(config, data, tmp_path / 'study', qualification=tmp_path / 'qualification',
                detector_factory=lambda _: ToyDetector())
    receipt = json.loads((tmp_path / 'study' / 'campaign.json').read_text())
    assert receipt['status'] == 'failed' and receipt['completed_runs'] == []


def test_qualification_follows_checkpoint_bytes_across_mounts(tmp_path, monkeypatch):
    import blink.campaign as campaign
    import blink.data as data_module
    import blink.runner as runner

    config = fixture_config()
    config['windows']['qualification'] = config['windows']['development']
    config['model'].update(checkpoint='/new/model.pt', sha256='b' * 64)
    previous = dict(config['model'], checkpoint='/old/model.pt')
    env = {'device': 'cuda', 'checkpoint_hash': 'b' * 64}
    monkeypatch.setattr(campaign, '_qualification_report', lambda path, bundle: {
        'environment': campaign._hardware_identity(env), 'input_sha256': 'data'})
    monkeypatch.setattr(campaign, 'read_bundle', lambda _: ({}, {'config': {'model': previous}}, {}))
    monkeypatch.setattr(runner, 'device_info', lambda _: env)
    monkeypatch.setattr(data_module, 'discover_sequences', lambda *args, **kwargs: [])
    monkeypatch.setattr(data_module, 'input_fingerprint', lambda *args: 'data')
    assert campaign._validate_qualification(tmp_path, config, tmp_path, None)['input_sha256'] == 'data'
    previous['score_threshold'] = .9
    with pytest.raises(ValueError, match='different detector settings'):
        campaign._validate_qualification(tmp_path, config, tmp_path, None)


def test_analysis_uses_the_manifest_from_its_validated_snapshot(tmp_path, monkeypatch):
    import blink.campaign as campaign

    data = generate(tmp_path / 'frames', frames=8, size=160)
    config = fixture_config()
    config['comparison'].update(policies=['full', 'fixed'], repeats=1)
    study = compare(config, data, tmp_path / 'study')
    paths = [Path(study['run_dir']) / p for p in study['completed_runs']]
    original = campaign.read_bundle
    reads = []

    def change_after_validation(path):
        bundle = original(path)
        reads.append(path)
        if path == paths[1]:
            file = path / 'manifest.json'
            file.write_text(json.dumps(dict(bundle[1], input_sha256='changed-after-read')))
        return bundle

    monkeypatch.setattr(campaign, 'read_bundle', change_after_validation)
    assert analyze(paths, tmp_path / 'pairs.csv')['rows'] == 2
    assert reads == paths
    with pytest.raises(ValueError, match='checksum mismatch'):
        analyze(paths, tmp_path / 'changed.csv')


@pytest.mark.parametrize('commit,dirty', [(None, False), ('a' * 40, True), ('a' * 40, None)])
def test_gpu_qualification_rejects_unknown_or_dirty_code(commit, dirty):
    from blink.campaign import _require_release_source
    with pytest.raises(ValueError, match='clean benchmark source'):
        _require_release_source({'git_commit': commit, 'git_dirty': dirty})
