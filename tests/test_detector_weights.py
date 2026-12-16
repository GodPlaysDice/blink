import hashlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from blink.detectors import TorchvisionDetector, _builtin_weight_digest
from blink.campaign import qualify


def test_first_download_keeps_stdout_valid_json(tmp_path, capsys):
    payload = b'example weights'
    digest = hashlib.sha256(payload).hexdigest()
    path = tmp_path / 'checkpoints' / f'pilot-{digest[:8]}.pth'
    weights = SimpleNamespace(url=f'https://download.pytorch.org/models/{path.name}')

    def download(url, *, check_hash, map_location, weights_only):
        assert url == weights.url and check_hash and weights_only and map_location == 'cpu'
        print(f'Downloading: "{url}" to {path}')
        path.parent.mkdir()
        path.write_bytes(payload)

    hub = SimpleNamespace(get_dir=lambda: tmp_path, load_state_dict_from_url=download)
    actual = _builtin_weight_digest(SimpleNamespace(hub=hub), weights)
    print(json.dumps({'checkpoint_hash': actual}))
    output = capsys.readouterr()
    assert json.loads(output.out) == {'checkpoint_hash': digest}
    assert 'Downloading:' in output.err


@pytest.mark.parametrize('score_cutoff', [0.0, 0.01, 0.05, 0.4])
def test_custom_checkpoint_identity_and_native_score_cutoff(monkeypatch, tmp_path, score_cutoff):
    published = tmp_path / 'model.pth'
    published.write_bytes(b'checkpoint A')
    def load(source, *, map_location, weights_only):
        assert map_location == 'cpu'
        assert weights_only is True
        contents = source.read()
        published.write_bytes(b'checkpoint B')
        return {'state_dict': {'weights': contents}}

    def load_state_dict(state, *, strict):
        assert strict
        assert state == {'weights': b'checkpoint A'}

    model = SimpleNamespace(roi_heads=SimpleNamespace(score_thresh=0.05),
                            load_state_dict=load_state_dict, to=lambda device: model, eval=lambda: model)

    def builder(*, weights, weights_backbone, num_classes):
        assert weights is weights_backbone is None
        assert num_classes == 11
        return model

    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(load=load))
    monkeypatch.setitem(sys.modules, 'torchvision.models.detection', SimpleNamespace(
        fasterrcnn_mobilenet_v3_large_320_fpn=builder, FasterRCNN_MobileNet_V3_Large_320_FPN_Weights=None))
    expected = hashlib.sha256(b'checkpoint A').hexdigest()
    detector = TorchvisionDetector(device='cpu', checkpoint=str(published), score_threshold=score_cutoff,
                                   checkpoint_sha256=expected)
    assert detector.checkpoint_hash == expected
    # The ROI heads use strict greater-than, while Blink accepts equality.
    assert model.roi_heads.score_thresh < detector.threshold
    if score_cutoff > 0.05:
        assert model.roi_heads.score_thresh == 0.05


def test_compilation_wraps_only_backbone(monkeypatch, tmp_path):
    checkpoint = tmp_path / 'model.pth'
    checkpoint.write_bytes(b'checkpoint')
    model = Mock()
    model.roi_heads.score_thresh = 0.05
    original_backbone = model.backbone
    compile_backbone = Mock()
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        load=Mock(return_value={}), compile=compile_backbone,
        cuda=SimpleNamespace(is_available=lambda: True)))
    monkeypatch.setitem(sys.modules, 'torchvision.models.detection', SimpleNamespace(
        fasterrcnn_mobilenet_v3_large_320_fpn=Mock(return_value=model),
        FasterRCNN_MobileNet_V3_Large_320_FPN_Weights=None))
    detector = TorchvisionDetector(device='cuda', checkpoint=str(checkpoint), backbone_mode='compiled')
    compile_backbone.assert_called_once_with(original_backbone)
    assert detector.model is model and model.backbone is compile_backbone.return_value


def test_pinned_checkpoint_mismatch_stops_before_loading_or_allocating(monkeypatch, tmp_path):
    checkpoint = tmp_path / 'model.pth'
    checkpoint.write_bytes(b'new checkpoint')
    load, builder = Mock(), Mock()
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        load=load, cuda=SimpleNamespace(is_available=lambda: True)))
    monkeypatch.setitem(sys.modules, 'torchvision.models.detection', SimpleNamespace(
        fasterrcnn_mobilenet_v3_large_320_fpn=builder, FasterRCNN_MobileNet_V3_Large_320_FPN_Weights=None))
    config = {
        'model': {'backend': 'torchvision', 'architecture': 'mobile320', 'device': 'cuda', 'precision': 'fp32',
                  'score_threshold': 0.4, 'checkpoint': str(checkpoint), 'evaluated_visdrone_ids': list(range(1, 11)),
                  'sha256': hashlib.sha256(b'expected checkpoint').hexdigest()},
        'windows': {'qualification': [{'sequence': 'test', 'start': 1, 'end': 30}]},
    }
    out = tmp_path / 'run'
    with pytest.raises(ValueError, match='differs from pinned SHA-256'):
        qualify(config, tmp_path / 'data', out)
    load.assert_not_called()
    builder.assert_not_called()
    assert not out.exists()
