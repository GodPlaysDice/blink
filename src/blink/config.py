"""Validate the experiment before touching the detector or the data."""
from __future__ import annotations

import math
import re
from dataclasses import fields
from pathlib import Path

import yaml

from .data import COCO_PILOT_CLASSES, validate_window
from .policies import Policy


class _ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = set()
        for key_node, _ in node.value:
            if key_node.tag == 'tag:yaml.org,2002:merge':
                continue
            key = self.construct_object(key_node, deep=deep)
            line = key_node.start_mark.line + 1
            if not isinstance(key, str):
                raise ValueError(f'Configuration keys must be strings (line {line})')
            if key in keys:
                raise ValueError(f'Duplicate configuration key {key!r} on line {line}')
            keys.add(key)
        return super().construct_mapping(node, deep=deep)


def _mapping(value, required, optional=()):
    if not isinstance(value, dict):
        raise ValueError('Expected a configuration mapping')
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(f'Invalid configuration keys (missing={sorted(missing)}, unknown={sorted(unknown)})')
    return value


def _positive_int(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')


def _number(value, name, minimum=0, maximum=None):
    if (type(value) not in (int, float) or not math.isfinite(value) or value < minimum
            or (maximum is not None and value > maximum)):
        raise ValueError(f'Invalid {name}: {value!r}')


def load_config(path: str | Path) -> dict:
    """Read one complete benchmark configuration. All ranges use source frame IDs."""
    path = Path(path)
    try:
        # _ConfigLoader inherits SafeLoader and adds duplicate-key checks only.
        cfg = yaml.load(path.read_text(encoding='utf-8'), Loader=_ConfigLoader)  # noqa: S506
    except yaml.YAMLError as exc:
        raise ValueError(f'Malformed YAML in {path}: {exc}') from exc
    return validate_config(cfg, path)


def validate_config(cfg: dict, path: str | Path) -> dict:
    """Validate effective settings and resolve checkpoint paths relative to the config file."""
    path = Path(path)
    _mapping(cfg, ('experiment', 'model', 'run', 'windows', 'policies', 'comparison'), ('sweep',))
    if not isinstance(cfg['experiment'], str) or not cfg['experiment'].strip():
        raise ValueError('experiment must be a nonempty name')

    m = _mapping(cfg['model'], ('backend', 'architecture', 'weights', 'device', 'precision',
                                 'score_threshold', 'evaluated_visdrone_ids'),
                 ('checkpoint', 'sha256', 'upload_dtype', 'backbone_mode'))
    if m['backend'] not in ('torchvision', 'toy') or m['device'] not in ('cpu', 'cuda', 'auto'):
        raise ValueError('Unknown model backend or device')
    if m['precision'] not in ('fp32', 'amp') or (m['precision'] == 'amp' and m['device'] != 'cuda'):
        raise ValueError('AMP requires an explicit CUDA device')
    upload = m.get('upload_dtype', 'fp32')
    backbone = m.get('backbone_mode', 'eager')
    if upload not in ('fp32', 'uint8') or backbone not in ('eager', 'compiled'):
        raise ValueError('Expected fp32/uint8 upload and eager/compiled backbone')
    if (upload == 'uint8' or backbone == 'compiled') and (
            m['backend'] != 'torchvision' or m['device'] != 'cuda'):
        raise ValueError('uint8 upload and backbone compilation require TorchVision with CUDA')
    _number(m['score_threshold'], 'score_threshold', maximum=1)
    if m['backend'] == 'toy':
        if (m['weights'] != 'toy' or m['device'] != 'cpu' or m['precision'] != 'fp32'
                or m['architecture'] not in ('toy', 'mobile320')):
            raise ValueError('Toy fixtures use toy weights, CPU and fp32')
        classes = [4, 9]
    else:
        if m['architecture'] not in ('mobile320', 'resnet50fpnv2'):
            raise ValueError('Unknown TorchVision architecture')
        if m['weights'] not in ('COCO_V1', 'custom'):
            raise ValueError('Use named COCO_V1 weights or a custom checkpoint')
        classes = list(range(1, 11)) if m['weights'] == 'custom' else list(COCO_PILOT_CLASSES)
    if m['weights'] == 'custom':
        if not isinstance(m.get('checkpoint'), str) or not m['checkpoint']:
            raise ValueError('Custom weights require a checkpoint path')
        if not isinstance(m.get('sha256'), str) or not re.fullmatch('[0-9a-f]{64}', m['sha256']):
            raise ValueError('Custom weights require a SHA-256 checksum')
        m['checkpoint'] = str((path.parent / Path(m['checkpoint']).expanduser()).resolve())
    elif 'checkpoint' in m or 'sha256' in m:
        raise ValueError('Only custom weights accept a checkpoint or sha256 override')
    ids = m['evaluated_visdrone_ids']
    if ids != classes or not all(type(value) is int for value in ids):
        raise ValueError(f'The model requires this evaluated class list: {classes}')

    windows = _mapping(cfg['windows'], ('qualification', 'development', 'heldout'))
    names = {}
    for split, items in windows.items():
        if not isinstance(items, list) or not items:
            raise ValueError(f'{split} must contain at least one window')
        selected = [validate_window(w)[0] for w in items]
        if len(selected) != len(set(selected)):
            raise ValueError(f'Duplicate sequence in {split}')
        names[split] = set(selected)
    if (names['development'] | names['qualification']) & names['heldout']:
        raise ValueError('Held-out sequences must be disjoint from development and qualification')

    run = _mapping(cfg['run'], ('warmup', 'fps', 'paced', 'tracker_max_age'))
    _positive_int(run['warmup'], 'warmup', minimum=1 if backbone == 'compiled' else 0)
    _positive_int(run['tracker_max_age'], 'tracker_max_age')
    _number(run['fps'], 'fps')
    if run['fps'] == 0 or type(run['paced']) is not bool:
        raise ValueError('fps must be positive and paced must be true or false')

    policies = cfg['policies']
    if not isinstance(policies, list) or not policies:
        raise ValueError('policies must be a nonempty list')
    names = set()
    for entry in policies:
        _mapping(entry, ('name',), {f.name for f in fields(Policy)} - {'name'})
        policy = Policy(**entry)
        if policy.name in names:
            raise ValueError(f'Duplicate policy: {policy.name}')
        names.add(policy.name)

    comparison = _mapping(cfg['comparison'], ('policies', 'repeats', 'gpu_match_tolerance'))
    methods = comparison['policies']
    if (not isinstance(methods, list) or len(methods) < 2 or 'full' not in methods
            or any(not isinstance(x, str) for x in methods) or len(set(methods)) != len(methods)
            or not set(methods) <= names):
        raise ValueError('Comparison needs distinct configured policies including full and a candidate')
    _positive_int(comparison['repeats'], 'repeats')
    _number(comparison['gpu_match_tolerance'], 'gpu_match_tolerance', maximum=1)
    if comparison['gpu_match_tolerance'] == 1:
        raise ValueError('gpu_match_tolerance must be below 1')
    if 'sweep' in cfg:
        grid = _mapping(cfg['sweep'], ('intervals', 'novelty_thresholds', 'uncertainty_thresholds'))
        for key, values in grid.items():
            if not isinstance(values, list) or not values:
                raise ValueError(f'sweep.{key} must be a nonempty list')
            for value in values:
                if key == 'intervals':
                    _positive_int(value, key)
                else:
                    _number(value, key, maximum=1 if key == 'novelty_thresholds' else None)
            if len(set(values)) != len(values):
                raise ValueError(f'Duplicate sweep.{key} values')
    return cfg
