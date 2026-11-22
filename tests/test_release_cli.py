import json
from pathlib import Path

import pytest
import yaml

from blink.cli import main
from blink.synthetic import generate


def test_run_and_sweep_use_the_same_frozen_inputs(tmp_path, capsys):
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
    out = tmp_path / 'fixture'
    for frames in (12, 8):
        main(['synthetic', '--out', str(out), '--frames', str(frames), '--size', '120',
              '--policies', 'full'])
        summary = json.loads(capsys.readouterr().out)
        assert summary['policies']['full']['calls'] == frames
        result_dir = Path(summary['artifacts'])
        assert len(list((result_dir / 'toy_data/sequences/toy_drone_001').glob('*.jpg'))) == frames
    assert len(list((out / 'toy_data/sequences/toy_drone_001').glob('*.jpg'))) == 12


def test_named_group_cannot_be_replaced_by_prefix_or_toy_default(tmp_path, monkeypatch, capsys):
    from blink.cli import _reference_config
    config = yaml.safe_load(_reference_config().read_text())
    window = [{'sequence': 'toy_drone_001', 'start': 3, 'end': 5}]
    config['windows']['heldout'] = window
    monkeypatch.chdir(tmp_path)
    Path('configs').mkdir()
    Path('configs/reference.yaml').write_text(yaml.safe_dump(config))
    data = generate(tmp_path / 'data', 8, 160)
    args = ['run', '--detector', 'toy', '--group', 'heldout', '--data', str(data)]
    main([*args, '--out', 'good'])
    result = json.loads(capsys.readouterr().out)
    manifest = json.loads((Path(result['run_dir']) / 'manifest.json').read_text())
    assert manifest['windows'] == window and result['frames'] == 3
    with pytest.raises(SystemExit):
        main([*args, '--limit-frames', '1', '--out', 'ambiguous'])
    assert 'prefix limits' in capsys.readouterr().err and not Path('ambiguous').exists()


def test_explicit_sweep_axes_run_each_candidate_once(tmp_path, capsys):
    data = generate(tmp_path / 'data', 8, 160)
    out = tmp_path / 'sweep'
    main(['sweep', '--detector', 'toy', '--data', str(data), '--out', str(out),
          '--limit-frames', '2', '--warmup', '0', '--interval', '7',
          '--novelty', '.07', '--uncertainty', '.3'])
    assert json.loads(capsys.readouterr().out)['rows'] == 5
    manifest = json.loads((out / '01_fixed' / 'manifest.json').read_text())
    assert manifest['policy']['interval'] == 7
    assert manifest['config']['sweep'] == dict(intervals=[7], novelty_thresholds=[.07],
                                              uncertainty_thresholds=[.3])


@pytest.mark.parametrize('options', [['--score', '2'], ['--novelty', 'nan'],
                                     ['--device', 'cuda'], ['--limit-frames', '-1']])
def test_invalid_one_off_options_fail_before_running(tmp_path, options):
    out = tmp_path / 'invalid'
    with pytest.raises(SystemExit):
        main(['run', '--detector', 'toy', '--out', str(out), *options])
    assert not out.exists()


def test_default_config_available_outside_checkout(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    main(['compare', '--dry-run'])
    assert json.loads(capsys.readouterr().out)['experiment'] == 'visdrone_vid_coco_pilot'
    with pytest.raises(SystemExit):
        main(['compare', '--dry-run', '--config', 'missing.yaml'])


@pytest.mark.parametrize('policies', ['', 'full,full', 'invalid'])
def test_synthetic_requires_distinct_valid_policies(tmp_path, policies):
    out = tmp_path / 'synthetic'
    with pytest.raises(SystemExit):
        main(['synthetic', '--out', str(out), '--policies', policies])
    assert not out.exists()
