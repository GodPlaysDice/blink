"""Opt-in integration test using the published COCO weights and native CPU operators."""
import csv
import json
import os
from pathlib import Path
from urllib.parse import urlparse

import pytest

from blink.artifacts import read_bundle
from blink.data import COCO_TO_VISDRONE, sha256
from blink.detectors import TorchvisionDetector
from blink.policies import Policy
from blink.rescore import rescore_run
from blink.runner import run_dataset
from blink.synthetic import generate


@pytest.mark.skipif(os.environ.get('BLINK_TEST_TORCHVISION') != '1',
                    reason='Set BLINK_TEST_TORCHVISION=1 to run the pretrained CPU model')
def test_pretrained_cpu_detector_pipeline_and_replay(tmp_path):
    import torch
    from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_320_FPN_Weights

    data = generate(tmp_path / 'data', frames=3, size=96)
    bundle = tmp_path / 'run'
    detector = TorchvisionDetector(device='cpu', architecture='mobile320', score_threshold=0.0)
    native_outputs = []

    def record_native_output(module, inputs, output):
        native_outputs.append(output[0])

    with detector.model.register_forward_hook(record_native_output):
        result = run_dataset(data, bundle, detector, Policy('full'), warmup=1)
    metrics, manifest, status = read_bundle(bundle)
    assert len(native_outputs) == 4  # One warm-up, then one neural forward per frame.
    assert result['frames'] == result['detector_calls'] == 3
    assert metrics['warmup_calls'] == 1 and metrics['warmup_wall_s'] > 0
    assert status['run_dataset_wall_s'] >= metrics['active_pipeline_wall_s'] > 0
    assert metrics['gpu_detector_ms_per_frame'] == 0
    assert metrics['energy']['status'] == 'unavailable'
    assert metrics['energy']['joules_per_frame'] is None
    assert manifest['environment']['device'] == 'cpu'
    filename = Path(urlparse(FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1.url).path).name
    digest = sha256(Path(torch.hub.get_dir()) / 'checkpoints' / filename)
    assert digest.startswith(Path(filename).stem.rsplit('-', 1)[1])
    assert manifest['model']['checkpoint_hash'] == digest

    with (bundle / 'timings.csv').open() as stream:
        timings = list(csv.DictReader(stream))
    events = [json.loads(line) for line in (bundle / 'frames.jsonl').read_text().splitlines()]
    assert len(timings) == len(events) == 3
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

    replay = rescore_run(bundle, data)
    assert replay['matches_saved_quality'] and replay['quality'] == result['quality']
