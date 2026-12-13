import csv
import json
from itertools import product
from pathlib import Path

import pytest

from blink import matrix
from blink.cli import main
from blink.config import load_config
from blink.detectors import ToyDetector, TorchvisionDetector
from blink.synthetic import generate


def test_matrix_cli_plan_and_filters(tmp_path, capsys):
    out = tmp_path / 'unused'
    main(['matrix', '--dry-run', '--out', str(out)])
    plan = json.loads(capsys.readouterr().out)
    assert not out.exists()
    assert plan['runs'] == 24
    axes = set(product(('fp32', 'amp'), ('fp32', 'uint8'), ('eager', 'compiled')))
    for policy in ('full', 'fixed', 'predictive'):
        models = [job['model'] for job in plan['jobs'] if job['policy'] == policy]
        assert {tuple(model[key] for key in matrix.MODEL_AXES) for model in models} == axes

    main(['matrix', '--dry-run', '--policy', 'fixed', '--run', 'ABC', '--repeats', '2'])
    selected = json.loads(capsys.readouterr().out)
    assert [(j['policy'], j['run']) for j in selected['jobs']] == [
        ('fixed', 'ABC-01'), ('fixed', 'ABC-02')]


def test_matrix_writes_24_rows_using_the_existing_runner(tmp_path, monkeypatch):
    config = load_config(Path(__file__).resolve().parents[1] / 'configs/reference.yaml')
    config['windows']['development'] = [{'sequence': 'toy_drone_001', 'start': 1, 'end': 8}]
    data = generate(tmp_path / 'data', frames=8, size=160)

    def toy_factory(effective):
        detector = ToyDetector()
        for key in matrix.MODEL_AXES:
            setattr(detector, key, effective['model'][key])
        return detector

    monkeypatch.setattr(matrix, 'detector_from_config', toy_factory)
    result = matrix.benchmark_matrix(config, data, tmp_path / 'matrix')
    with Path(result['csv']).open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 24
    expected = ['policy', 'run', 'forward precision', 'cpu-> gpu upload', 'backbone',
                'overall latency', 'p95 latency', 'boxes', 'detector calls',
                'GPU power usage', 'accuracy']
    assert list(rows[0]) == expected
    for row in rows:
        bundle = Path(result['run_dir']) / row['policy'] / row['run']
        metrics = json.loads((bundle / 'metrics.json').read_text())
        journal = (bundle / 'frames.jsonl').read_text().splitlines()
        assert int(row['boxes']) == sum(len(json.loads(line)['objects']) for line in journal)
        assert int(row['detector calls']) == metrics['detector_calls']
        assert float(row['accuracy']) == metrics['quality']['f1']
        assert row['GPU power usage'] == ''
    assert {r['detector calls'] for r in rows if r['policy'] == 'full'} == {'8'}
    assert {r['detector calls'] for r in rows if r['policy'] == 'fixed'} == {'2'}
    receipt = json.loads((Path(result['run_dir']) / 'matrix.json').read_text())
    assert receipt['status'] == 'complete' and len(receipt['completed']) == 24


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