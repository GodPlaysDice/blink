import csv
import json
from itertools import product
from pathlib import Path

import pytest

from blink import matrix
from blink.cli import main
from blink.config import load_config
from blink.detectors import ToyDetector, TorchvisionDetector
from blink.runner import device_info
from blink.synthetic import generate


def test_matrix_cli_plan_and_filters(tmp_path, capsys):
    out = tmp_path / 'unused'
    main(['matrix', '--dry-run', '--out', str(out)])
    plan = json.loads(capsys.readouterr().out)
    assert not out.exists()
    assert plan['runs'] == 24 and plan['repeats'] == 1
    assert [(j['variant'], j['policy']) for j in plan['jobs']] == list(
        product(matrix.VARIANTS, ('full', 'fixed', 'predictive')))
    assert all(j['repeat'] == 1 and j['run'] == j['variant'] for j in plan['jobs'])
    axes = set(product(('fp32', 'amp'), ('fp32', 'uint8'), ('eager', 'compiled')))
    for policy in ('full', 'fixed', 'predictive'):
        models = [job['model'] for job in plan['jobs'] if job['policy'] == policy]
        assert {tuple(model[key] for key in matrix.MODEL_AXES) for model in models} == axes

    main(['matrix', '--dry-run', '--policy', 'fixed', '--run', 'ABC', '--repeats', '2'])
    selected = json.loads(capsys.readouterr().out)
    assert [(j['policy'], j['run']) for j in selected['jobs']] == [
        ('fixed', 'ABC-01'), ('fixed', 'ABC-02')]


def test_custom_matrix_repeats_rotate_policies_and_reverse_variants(capsys):
    main(['matrix', '--dry-run', '--repeats', '3'])
    plan = json.loads(capsys.readouterr().out)
    assert plan['runs'] == 72 and plan['repeats'] == 3
    variants = list(matrix.VARIANTS)
    orders = [('full', 'fixed', 'predictive'), ('fixed', 'predictive', 'full'),
              ('predictive', 'full', 'fixed')]
    for i, policies in enumerate(orders, 1):
        jobs = [j for j in plan['jobs'] if j['repeat'] == i]
        order = variants if i % 2 else variants[::-1]
        assert [(j['variant'], j['policy']) for j in jobs] == list(product(order, policies))


@pytest.fixture
def toy_matrix(tmp_path, monkeypatch):
    config = load_config(Path(__file__).resolve().parents[1] / 'configs/reference.yaml')
    config['windows']['development'] = [{'sequence': 'toy_drone_001', 'start': 1, 'end': 8}]
    data = generate(tmp_path / 'data', frames=8, size=160)

    def toy_factory(effective):
        detector = ToyDetector()
        for key in matrix.MODEL_AXES:
            setattr(detector, key, effective['model'][key])
        return detector

    monkeypatch.setattr(matrix, 'detector_from_config', toy_factory)
    def validate(path, base, inputs, detector):
        assert base['model'] == config['model']
        assert inputs == data
        return {'environment': matrix._hardware_identity(device_info(detector)), 'run_dir': str(path)}

    monkeypatch.setattr(matrix, '_validate_qualification', validate)
    return config, data, tmp_path / 'matrix'


def test_matrix_writes_24_rows_using_the_existing_runner(toy_matrix, monkeypatch):
    calls = []

    def qualify(config, data, path):
        calls.append(path)
        return {'run_dir': str(path)}

    monkeypatch.setattr(matrix, 'qualify', qualify)
    result = matrix.benchmark_matrix(*toy_matrix)
    assert calls == [toy_matrix[2] / 'qualification']
    with Path(result['csv']).open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 24
    assert {'variant', 'repeat', 'precision', 'upload_dtype', 'backbone_mode',
            'gpu_detector_ms_per_frame', 'calls_fraction', 'energy_status',
            'new_objects_confirmed_recall_3f', 'mean_new_object_confirmed_delay_frames',
            'new_objects_never_confirmed'} <= rows[0].keys()
    for row in rows:
        bundle = Path(result['run_dir']) / row['policy'] / row['run']
        metrics = json.loads((bundle / 'metrics.json').read_text())
        journal = (bundle / 'frames.jsonl').read_text().splitlines()
        assert int(row['boxes']) == sum(len(json.loads(line)['objects']) for line in journal)
        assert int(row['detector_calls']) == metrics['detector_calls']
        assert float(row['gt_f1_pilot']) == metrics['quality']['f1']
        assert row['gpu_board_power_w'] == row['gpu_joules_per_frame'] == ''
        assert float(row['p50_latency_ms']) <= float(row['p95_latency_ms'])
        assert int(row['new_objects']) == metrics['quality']['events']['entrants']['detector_confirmed']['eligible']
    assert {r['detector_calls'] for r in rows if r['policy'] == 'full'} == {'8'}
    assert {r['detector_calls'] for r in rows if r['policy'] == 'fixed'} == {'2'}
    receipt = json.loads((Path(result['run_dir']) / 'matrix.json').read_text())
    assert receipt['status'] == 'complete' and len(receipt['completed']) == 24


def test_matrix_checks_first_job_against_qualification(toy_matrix, monkeypatch):
    config, data, out = toy_matrix
    monkeypatch.setattr(matrix, '_validate_qualification',
                        lambda *args: {'environment': {'gpu_uuid': 'another-device'}})
    with pytest.raises(ValueError, match='differs from its GPU qualification'):
        matrix.benchmark_matrix(config, data, out, variants=['ABC'], qualification=out / 'prior')
    receipt = json.loads((out / 'matrix.json').read_text())
    assert receipt['status'] == 'failed' and receipt['completed'] == []
    assert not (out / 'matrix.csv').exists()


def test_matrix_requires_gpu_timings_on_cuda(toy_matrix, monkeypatch):
    config, data, out = toy_matrix
    read = matrix.read_bundle

    def missing_time(path):
        metrics, manifest, receipt = read(path)
        manifest['environment']['device'] = 'cuda'
        metrics['gpu_detector_ms_per_frame'] = 0
        return metrics, manifest, receipt

    def validate(path, base, data, detector):
        return {'environment': matrix._hardware_identity(dict(device_info(detector), device='cuda'))}

    monkeypatch.setattr(matrix, 'read_bundle', missing_time)
    monkeypatch.setattr(matrix, '_validate_qualification', validate)
    with pytest.raises(ValueError, match='GPU forward time'):
        matrix.benchmark_matrix(config, data, out, qualification=out / 'prior')
    assert not (out / 'matrix.csv').exists()


def test_matrix_stops_before_recording_a_mislabeled_variant(toy_matrix, monkeypatch):
    config, data, out = toy_matrix
    original = matrix.detector_from_config

    def wrong_upload(effective):
        detector = original(effective)
        detector.upload_dtype = 'fp32'
        return detector

    monkeypatch.setattr(matrix, 'detector_from_config', wrong_upload)
    with pytest.raises(ValueError, match='planned variant'):
        matrix.benchmark_matrix(config, data, out, variants=['baseline', 'B'], repeats=1,
                                policies=['fixed'], qualification=out / 'prior')
    receipt = json.loads((out / 'matrix.json').read_text())
    assert receipt['status'] == 'failed' and receipt['completed'] == ['fixed/baseline']
    assert receipt['qualification']['run_dir'] == str(out / 'prior')
    with (out / 'matrix.csv').open() as f:
        assert [r['variant'] for r in csv.DictReader(f)] == ['baseline']


def test_matrix_checks_warmup_for_all_compiled_combinations(toy_matrix):
    config, data, out = toy_matrix
    config['run']['warmup'] = 0
    for variant in ['C', 'AC', 'BC', 'ABC']:
        with pytest.raises(ValueError, match='warmup'):
            matrix.benchmark_matrix(config, data, out, variants=[variant], dry_run=True)
    assert not out.exists()


def test_matrix_power_weights_scored_intervals_by_duration():
    intervals = [{'start_monotonic_s': 1, 'end_monotonic_s': 3},
                 {'start_monotonic_s': 8, 'end_monotonic_s': 9}]
    assert matrix._average_power({'status': 'measured', 'joules': 60, 'intervals': intervals}) == 20
    assert matrix._average_power({'status': 'unavailable'}) is None


def test_uint8_upload_preserves_detector_input_with_quarter_payload():
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('Input transfer verification requires CUDA')
    import numpy as np

    detector = TorchvisionDetector.__new__(TorchvisionDetector)
    detector.torch, detector.device = torch, 'cuda'
    frame = np.arange(256, dtype=np.uint8).reshape(16, 16, 1).repeat(3, axis=2)
    detector.upload_dtype = 'fp32'
    baseline = detector._preprocess(frame)
    detector.upload_dtype = 'uint8'
    compact = detector._preprocess(frame)
    assert compact.dtype == torch.uint8 and baseline.element_size() == 4 * compact.element_size()
    actual = detector._convert_input(detector._to_device(compact))
    torch.testing.assert_close(actual, detector._to_device(baseline), rtol=0, atol=1e-7)
