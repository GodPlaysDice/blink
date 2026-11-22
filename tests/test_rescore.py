import csv

import pytest

from blink.detectors import ToyDetector
from blink.policies import Policy
from blink.rescore import rescore_run
from blink.runner import run_dataset
from blink.synthetic import generate


def test_offline_rescore_and_changed_annotation_rejection(tmp_path):
    data = generate(tmp_path / 'data', frames=12, size=160)
    bundle = tmp_path / 'run'
    saved = run_dataset(data, bundle, ToyDetector(), Policy('fixed', interval=4), warmup=0)
    replay = rescore_run(bundle, data)
    assert replay['matches_saved_quality']
    assert replay['quality'] == saved['quality']
    # Discovery rows match the original source frame IDs, including delayed objects.
    objects = replay['per_sequence_quality'][0]['objects']
    discovered = {row['target_id']: row['first_detector_frame'] for row in objects}
    with (bundle / 'timings.csv').open() as traces:
        refreshes = [int(row['frame_index']) for row in csv.DictReader(traces) if int(row['action'])]
    assert discovered[1] == 1
    assert discovered[2] == next(index for index in refreshes if index >= 6)
    annotation = data / 'annotations' / 'toy_drone_001.txt'
    annotation.write_text('', encoding='utf-8')
    with pytest.raises(ValueError, match='fingerprint'):
        rescore_run(bundle, data)
