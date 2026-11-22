import hashlib
import sys
from types import SimpleNamespace

import pytest

from blink.detectors import TorchvisionDetector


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
    detector = TorchvisionDetector(device='cpu', checkpoint=str(published), score_threshold=score_cutoff)
    assert detector.checkpoint_hash == hashlib.sha256(b'checkpoint A').hexdigest()
    # The ROI heads use strict greater-than, while Blink accepts equality.
    assert model.roi_heads.score_thresh < detector.threshold
    if score_cutoff > 0.05:
        assert model.roi_heads.score_thresh == 0.05
