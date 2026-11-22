"""Opt-in integration test using the published COCO weights and native CPU operators."""
import csv
import json
import os
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import pytest

from blink.artifacts import read_bundle
from blink.data import COCO_TO_VISDRONE, sha256
from blink.detectors import TorchvisionDetector
from blink.policies import Policy
from blink.rescore import rescore_run
from blink.runner import run_dataset
from blink.synthetic import generate


pytestmark = pytest.mark.skipif(os.environ.get('BLINK_TEST_TORCHVISION') != '1',
                                reason='Set BLINK_TEST_TORCHVISION=1 to run the native CPU models')


@pytest.mark.parametrize(('architecture', 'frames', 'weight_enum'), [
    ('mobile320', 3, 'FasterRCNN_MobileNet_V3_Large_320_FPN_Weights'),
    ('resnet50fpnv2', 2, 'FasterRCNN_ResNet50_FPN_V2_Weights'),
])
def test_pretrained_cpu_detector_pipeline_and_replay(tmp_path, architecture, frames, weight_enum):
    import torch
    from torchvision.models import detection

    data = generate(tmp_path / 'data', frames=frames, size=96)
    # VisDrone input is typically landscape. Padding on the right preserves every label.
    for path in data.glob('sequences/*/*.jpg'):
        frame = cv2.copyMakeBorder(cv2.imread(str(path)), 0, 0, 0, 32, cv2.BORDER_CONSTANT)
        assert cv2.imwrite(str(path), frame)
    bundle = tmp_path / 'run'
    detector = TorchvisionDetector(device='cpu', architecture=architecture, score_threshold=0.0)
    native_outputs = []

    def record_native_output(module, inputs, output):
        assert tuple(inputs[0][0].shape) == (3, 96, 128)
        native_outputs.append(output[0])

    with detector.model.register_forward_hook(record_native_output):
        result = run_dataset(data, bundle, detector, Policy('full'), warmup=1)
    metrics, manifest, status = read_bundle(bundle)
    assert len(native_outputs) == frames + 1
    assert result['frames'] == result['detector_calls'] == frames
    assert metrics['warmup_calls'] == 1 and metrics['warmup_wall_s'] > 0
    assert status['run_dataset_wall_s'] >= metrics['active_pipeline_wall_s'] > 0
    assert metrics['gpu_detector_ms_per_frame'] == 0
    assert metrics['energy']['status'] == 'unavailable'
    assert metrics['energy']['joules_per_frame'] is None
    env = manifest['environment']
    assert env['device'] == 'cpu'
    assert env['torch_threads'] == torch.get_num_threads()
    assert env['torch_interop_threads'] == torch.get_num_interop_threads()
    assert env['float32_matmul_precision'] == torch.get_float32_matmul_precision()
    assert env['opencv_threads'] == cv2.getNumThreads()
    assert manifest['model']['architecture'] == architecture
    filename = Path(urlparse(getattr(detection, weight_enum).COCO_V1.url).path).name
    digest = sha256(Path(torch.hub.get_dir()) / 'checkpoints' / filename)
    assert digest.startswith(Path(filename).stem.rsplit('-', 1)[1])
    assert manifest['model']['checkpoint_hash'] == digest

    with (bundle / 'timings.csv').open() as stream:
        timings = list(csv.DictReader(stream))
    events = [json.loads(line) for line in (bundle / 'frames.jsonl').read_text().splitlines()]
    assert len(timings) == len(events) == frames
    for index, (trace, event, native) in enumerate(zip(timings, events, native_outputs[1:]), 1):
        assert int(trace['frame_index']) == event['frame_index'] == index
        assert trace['action'] == '1'
        assert float(trace['frame_processing_ms']) >= float(trace['detect_call_ms'])
        assert float(trace['detect_call_ms']) >= float(trace['detector_wall_ms']) > 0
        assert float(trace['preprocess_ms']) > 0 and float(trace['post_ms']) > 0
        assert float(trace['detector_cuda_ms']) == 0
        assert len(native['boxes']) > 0
        expected = [(COCO_TO_VISDRONE[label], box, score)
                    for label, box, score in zip(native['labels'].tolist(), native['boxes'].tolist(),
                                                 native['scores'].tolist())
                    if label in COCO_TO_VISDRONE]
        objects = event['objects']
        assert int(trace['objects']) == len(objects) == len(expected)
        for obj, (label, box, score) in zip(objects, expected):
            assert obj['source'] == 'detector' and obj['label'] == label
            assert obj['box'] == pytest.approx(box)
            assert obj['score'] == pytest.approx(score)
            x1, y1, x2, y2 = obj['box']
            assert 0 <= x1 < x2 <= 128 and 0 <= y1 < y2 <= 96

    replay = rescore_run(bundle, data)
    assert replay['matches_saved_quality'] and replay['quality'] == result['quality']


def test_custom_visdrone_checkpoint_preserves_native_class_ids(tmp_path):
    import torch
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn

    checkpoint = tmp_path / 'visdrone-classes.pth'
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(73)
        source = fasterrcnn_mobilenet_v3_large_320_fpn(weights=None, weights_backbone=None,
                                                        num_classes=11)
        with torch.no_grad():
            # Only VisDrone tricycle (7) can pass the score cutoff. COCO 7 has no pilot mapping.
            head = source.roi_heads.box_predictor
            head.cls_score.weight.zero_()
            head.cls_score.bias.zero_()
            head.cls_score.bias[7] = 12
            head.bbox_pred.weight.zero_()
            head.bbox_pred.bias.zero_()
        torch.save(source.state_dict(), checkpoint)
        del source, head

    detector = TorchvisionDetector(device='cpu', checkpoint=str(checkpoint), score_threshold=0.9)
    assert detector.checkpoint_hash == sha256(checkpoint)
    assert set(detector.supported_classes) == set(range(1, 11))
    assert detector.label_map == {index: index for index in range(1, 11)}
    items, timing = detector.detect(np.zeros((96, 128, 3), dtype=np.uint8))
    assert {item.label for item in items} == {7}
    assert all(item.score >= 0.9 for item in items)
    assert timing.detector_wall_ms > 0
