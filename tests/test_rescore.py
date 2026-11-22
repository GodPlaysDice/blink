import csv
import json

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


def test_replay_rejects_frame_events_replaced_after_validation(tmp_path, monkeypatch):
    from blink import rescore

    data = generate(tmp_path / 'data', frames=8, size=96)
    bundle = tmp_path / 'run'
    run_dataset(data, bundle, ToyDetector(), Policy('full'), limit_frames=2, warmup=0)
    read_bundle = rescore.read_bundle

    def change_event(run):
        result = read_bundle(run)
        events = run / 'frames.jsonl'
        records = [json.loads(line) for line in events.read_text().splitlines()]
        records[0]['frame_path'] = 'different-image.jpg'
        events.write_text(''.join(json.dumps(record) + '\n' for record in records))
        return result

    monkeypatch.setattr(rescore, 'read_bundle', change_event)
    with pytest.raises(ValueError, match='checksum mismatch'):
        rescore_run(bundle, data)
