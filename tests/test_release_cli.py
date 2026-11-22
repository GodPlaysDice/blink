import json
import yaml

from blink.cli import main
from blink.synthetic import generate


def test_run_and_sweep_use_the_same_frozen_inputs(tmp_path, capsys):
    import pytest
    data = generate(tmp_path / 'data', 14, 160)
    window = [{'sequence': 'toy_drone_001', 'start': 3, 'end': 10}]
    config = {
        'experiment': 'cli-fixture',
        'model': {'backend': 'toy', 'weights': 'toy', 'architecture': 'toy', 'device': 'cpu',
                  'precision': 'fp32', 'score_threshold': .4, 'evaluated_visdrone_ids': [4, 9]},
        'windows': {'development': window, 'qualification': window,
                    'heldout': [{'sequence': 'reserved', 'start': 1, 'end': 8}]},
        'run': {'fps': 12, 'paced': False, 'warmup': 3, 'tracker_max_age': 16},
        'policies': [{'name': 'full'}, {'name': 'fixed', 'interval': 3}],
        'comparison': {'policies': ['full', 'fixed'], 'repeats': 2, 'gpu_match_tolerance': .05},
        'sweep': {'intervals': [3, 4], 'novelty_thresholds': [.04], 'uncertainty_thresholds': [.5]}}
    path = tmp_path / 'experiment.yaml'
    path.write_text(yaml.safe_dump(config))
    args = ['--config', str(path), '--data', str(data)]
    main(['run', *args, '--out', str(tmp_path / 'run')])
    result = json.loads(capsys.readouterr().out)
    assert (result['frames'], result['warmup_calls'], result['detector_calls']) == (8, 3, 8)
    main(['sweep', *args, '--out', str(tmp_path / 'sweep')])
    assert json.loads(capsys.readouterr().out)['rows'] == 3
    for bundle in [tmp_path / 'run/full', tmp_path / 'sweep/00_full', tmp_path / 'sweep/02_fixed']:
        receipt = json.loads((bundle / 'manifest.json').read_text())
        assert receipt['windows'] == window and receipt['tracker_max_age'] == 16
    with pytest.raises(SystemExit) as failed:
        main(['run', *args, '--warmup', '0'])
    assert failed.value.code == 2


def test_shorter_synthetic_retry_preserves_first_fixture(tmp_path, capsys):
    from pathlib import Path
    out = tmp_path / 'fixture'
    for frames in (12, 8):
        main(['synthetic', '--out', str(out), '--frames', str(frames), '--size', '120',
              '--policies', 'full'])
        summary = json.loads(capsys.readouterr().out)
        assert summary['policies']['full']['calls'] == frames
        result_dir = Path(summary['artifacts'])
        assert len(list((result_dir / 'toy_data/sequences/toy_drone_001').glob('*.jpg'))) == frames
    assert len(list((out / 'toy_data/sequences/toy_drone_001').glob('*.jpg'))) == 12
