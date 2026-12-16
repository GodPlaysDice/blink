from pathlib import Path

import pytest
import yaml

from blink.config import load_config

CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'reference.yaml'


def test_reference_is_executable():
    config = load_config(CONFIG)
    assert config['run']['warmup'] == 3
    assert config['windows']['qualification'][0]['end'] == 30
    assert len(config['policies']) == 5
    assert config['comparison']['policies'] == ['full', 'fixed', 'predictive']
    assert config['comparison']['repeats'] == 1


def test_compiled_backbone_requires_untimed_warmup(tmp_path):
    config = yaml.safe_load(CONFIG.read_text())
    path = tmp_path / 'config.yaml'
    config['run']['warmup'] = 0
    path.write_text(yaml.safe_dump(config))
    assert load_config(path)['run']['warmup'] == 0

    config['model']['backbone_mode'] = 'compiled'
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match='warmup'):
        load_config(path)

    config['run']['warmup'] = 1
    path.write_text(yaml.safe_dump(config))
    assert load_config(path)['model']['backbone_mode'] == 'compiled'


@pytest.mark.parametrize('defect', ['leak', 'invalid_window', 'duplicate_policy', 'unknown_method',
                                    'missing_weight', 'wrong_class_map', 'typo', 'empty_grid'])
def test_bad_configs_fail_explicitly(tmp_path, defect):
    config = yaml.safe_load(CONFIG.read_text())
    if defect == 'leak':
        config['windows']['heldout'] = config['windows']['qualification']
    elif defect == 'invalid_window':
        config['windows']['development'][0]['start'] = -1
    elif defect == 'duplicate_policy':
        config['policies'].append(config['policies'][0])
    elif defect == 'unknown_method':
        config['comparison']['policies'] = ['nonexistent']
    elif defect == 'missing_weight':
        config['model']['weights'] = 'custom'
    elif defect == 'wrong_class_map':
        config['model']['evaluated_visdrone_ids'] = [1, 2]
    elif defect == 'typo':
        config['run']['fpps'] = 20
    elif defect == 'empty_grid':
        config['sweep']['intervals'] = []
    target = tmp_path / 'config.yaml'
    target.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        load_config(target)


@pytest.mark.parametrize('comparison', [
    {'policies': ['full']}, {'policies': ['fixed', 'predictive']}, {'gpu_match_tolerance': 1},
])
def test_rejects_unusable_campaign_before_start(tmp_path, comparison):
    config = yaml.safe_load(CONFIG.read_text())
    config['comparison'].update(comparison)
    path = tmp_path / 'campaign.yaml'
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        load_config(path)


def test_duplicate_keys_do_not_override_the_frozen_protocol(tmp_path):
    path = tmp_path / 'campaign.yaml'
    path.write_text(CONFIG.read_text().replace('  repeats: 1', '  repeats: 1\n  repeats: 2'))
    with pytest.raises(ValueError, match='Duplicate configuration key.*repeats'):
        load_config(path)
