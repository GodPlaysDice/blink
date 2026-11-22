import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from blink.artifacts import validate_bundle
from blink.detectors import ToyDetector
from blink.policies import Policy
from blink.runner import run_dataset
from blink.synthetic import generate


def _status(path):
    return json.loads((path / 'status.json').read_text())


def test_killed_process_keeps_completed_frames_and_retry_isolated(tmp_path):
    data = generate(tmp_path / 'data', frames=8, size=96)
    original = tmp_path / 'run'
    script = """
import sys, time
from pathlib import Path
from blink.detectors import ToyDetector
from blink.runner import run_dataset
from blink.policies import Policy
class BlockOnSecond(ToyDetector):
    calls = 0
    def detect(self, image):
        self.calls += 1
        if self.calls == 2:
            time.sleep(60)
        return super().detect(image)
run_dataset(Path(sys.argv[1]), Path(sys.argv[2]), BlockOnSecond(), Policy('full'), warmup=0)
"""
    proc = subprocess.Popen([sys.executable, '-c', script, str(data), str(original)])
    try:
        events = original / 'frames.jsonl'
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if events.is_file() and events.stat().st_size > 0:
                break
            assert proc.poll() is None, 'fixture child exited before producing its first record'
            time.sleep(0.01)
        assert events.is_file() and events.stat().st_size > 0
        assert json.loads(events.read_text())['frame_index'] == 1
    finally:
        proc.kill()
        proc.wait(timeout=5)
    assert _status(original)['status'] == 'running'
    with pytest.raises(ValueError, match='Incomplete'):
        validate_bundle(original)
    retry = run_dataset(data, original, ToyDetector(), Policy('full'), limit_frames=3, warmup=0)
    path = Path(retry['run_dir'])
    assert path != original
    assert validate_bundle(path)['frames'] == 3
    assert json.loads(events.read_text())['frame_index'] == 1


def test_bundle_integrity_and_inclusive_timing(tmp_path, monkeypatch):
    from blink import runner
    data = generate(tmp_path / 'data', frames=8, size=96)
    output = tmp_path / 'run'
    original_export = runner._export_visdrone
    def slow_export(path, preds):
        time.sleep(.015)
        original_export(path, preds)
    monkeypatch.setattr(runner, '_export_visdrone', slow_export)
    result = run_dataset(data, output, ToyDetector(), Policy('fixed', interval=3), warmup=1)
    checked = validate_bundle(output)
    assert checked['run_dataset_wall_s'] == result['run_dataset_wall_s']
    assert result['prediction_export_wall_s'] >= .014
    assert (result['run_dataset_wall_s'] >= result['active_pipeline_wall_s']
            + result['prediction_export_wall_s'] + result['warmup_wall_s'])
    assert result['offline_effective_fps'] == pytest.approx(8 / result['active_pipeline_wall_s'])
    with (output / 'timings.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            assert float(row['detect_call_ms']) >= float(row['detector_wall_ms'])
            assert (float(row['detect_call_ms']) > 0) == bool(int(row['action']))
    with (output / 'frames.jsonl').open('a') as stream:
        stream.write('{}\n')
    with pytest.raises(ValueError, match='checksum mismatch'):
        validate_bundle(output)


def test_source_window_keeps_ids_and_local_clock(tmp_path):
    data = generate(tmp_path / 'data', frames=8, size=96)
    seq = next((data / 'sequences').iterdir())
    for image in seq.iterdir():
        number = int(image.stem.removeprefix('img'))
        image.rename(image.with_name(f'img{number + 100:07d}{image.suffix}'))
    annotation = data / 'annotations' / f'{seq.name}.txt'
    lines = []
    for line in annotation.read_text().splitlines():
        index, rest = line.split(',', 1)
        lines.append(f'{int(index) + 100},{rest}')
    annotation.write_text('\n'.join(lines) + '\n')
    out = tmp_path / 'clip'
    result = run_dataset(data, out, ToyDetector(), Policy('fixed', interval=2), warmup=0,
                         windows=[{'sequence': seq.name, 'start': 101, 'end': 104}])
    assert validate_bundle(out)['frames'] == 4
    assert result['detector_calls'] == 2
    rows = [json.loads(line) for line in (out / 'frames.jsonl').read_text().splitlines()]
    assert [r['frame_index'] for r in rows] == [101, 102, 103, 104]
    assert [r['timing']['action'] for r in rows] == [1, 0, 1, 0]
    assert rows[0]['timing']['reason'] == 'initial'
    assert rows[0]['timing']['clip_timestamp_s'] == 0
    assert rows[0]['timing']['source_timestamp_s'] == pytest.approx(100 / 15)
    assert (data / rows[0]['frame_path']).is_file()


def test_changed_dataset_cannot_produce_a_complete_receipt(tmp_path):
    data = generate(tmp_path / 'data', frames=8, size=96)
    annotation = next((data / 'annotations').glob('*.txt'))

    class EditingDetector(ToyDetector):
        def detect(self, image):
            with annotation.open('a') as stream:
                stream.write('\n')
            return super().detect(image)

    out = tmp_path / 'run'
    with pytest.raises(ValueError, match='Input changed'):
        run_dataset(data, out, EditingDetector(), Policy('full'), warmup=0)
    assert _status(out)['status'] == 'failed'
    with pytest.raises(ValueError, match='Incomplete'):
        validate_bundle(out)


def test_runner_rejects_shape_change_before_processing_new_frame(tmp_path):
    import cv2

    data = generate(tmp_path / 'data', frames=8, size=96)
    sequence = next((data / 'sequences').iterdir())
    second = sorted(sequence.glob('*'))[1]
    image = cv2.imread(str(second))
    assert cv2.imwrite(str(second), image[:-1])
    out = tmp_path / 'run'
    with pytest.raises(ValueError, match=rf'Frame dimensions changed in {sequence.name} at frame 2'):
        run_dataset(data, out, ToyDetector(), Policy('predictive'), warmup=0)
    assert _status(out)['status'] == 'failed'
    assert len((out / 'frames.jsonl').read_text().splitlines()) == 1


def test_video_preserves_odd_source_frame_dimensions(tmp_path):
    import cv2

    data = generate(tmp_path / 'data', frames=8, size=97)
    out = tmp_path / 'run'
    run_dataset(data, out, ToyDetector(), Policy('full'), limit_frames=2, warmup=0, save_video=True)
    video = cv2.VideoCapture(str(next(out.glob('*.mp4'))))
    try:
        for _ in range(2):
            ok, frame = video.read()
            assert ok and frame.shape[:2] == (98, 98)
        assert not video.read()[0]
    finally:
        video.release()


def test_validator_checks_shared_frame_fields_and_measured_phase_durations(tmp_path):
    from blink.data import sha256

    data = generate(tmp_path / 'data', frames=8, size=96)
    out = tmp_path / 'run'
    run_dataset(data, out, ToyDetector(), Policy('full'), limit_frames=2, warmup=0)
    receipt = _status(out)
    trace = out / 'frames.jsonl'
    original = trace.read_bytes()
    records = [json.loads(line) for line in original.splitlines()]
    records[0]['timing']['latency_ms'] += 1
    trace.write_text(''.join(json.dumps(record) + '\n' for record in records))
    receipt['files_sha256'][trace.name] = sha256(trace)
    (out / 'status.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='Frame records disagree'):
        validate_bundle(out)
    trace.write_bytes(original)
    receipt['files_sha256'][trace.name] = sha256(trace)
    metrics_path = out / 'metrics.json'
    metrics = json.loads(metrics_path.read_text())
    metrics['scoring_wall_s'] = -1
    metrics_path.write_text(json.dumps(metrics))
    receipt['files_sha256'][metrics_path.name] = sha256(metrics_path)
    (out / 'status.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='Invalid duration'):
        validate_bundle(out)


def test_reset_memory_even_when_warmup_disabled(tmp_path):
    class Detector(ToyDetector):
        peak_memory_bytes = 321
        resets = 0

        def reset_peak_memory(self):
            self.peak_memory_bytes = 0
            self.resets += 1

    data = generate(tmp_path / 'data', frames=8, size=96)
    det = Detector()
    for refresh in (4, 12):
        result = run_dataset(data, tmp_path / 'run', det, Policy('fixed', max_refresh=refresh),
                             warmup=0)
        assert result['peak_gpu_memory_mb'] == 0
        manifest = json.loads((Path(result['run_dir']) / 'manifest.json').read_text())
        assert manifest['tracker_max_age'] == 16
    assert det.resets == 2


def test_concurrent_reservations_get_independent_directories(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from blink.artifacts import reserve_directory

    requested = tmp_path / 'full'
    with ThreadPoolExecutor(max_workers=4) as pool:
        names = list(pool.map(reserve_directory, [requested] * 4))
    assert requested in names
    assert len(set(names)) == len(names)
    assert all(path.is_dir() for path in names)


def test_preexisting_default_weights_are_verified_before_loading(tmp_path):
    import hashlib
    from types import SimpleNamespace
    from blink.detectors import _builtin_weight_digest

    expected = hashlib.sha256(b'original weights').hexdigest()
    name = f'pilot-{expected[:8]}.pth'
    target = tmp_path / 'checkpoints' / name
    target.parent.mkdir()
    target.write_bytes(b'original weights')
    torch = SimpleNamespace(hub=SimpleNamespace(get_dir=lambda: str(tmp_path)))
    weights = SimpleNamespace(url=f'https://download.pytorch.org/models/{name}')
    assert _builtin_weight_digest(torch, weights) == expected
    target.write_bytes(b'changed weights')
    with pytest.raises(ValueError, match='SHA-256'):
        _builtin_weight_digest(torch, weights)


def test_diagnostic_ranges_cover_only_the_active_sequence(tmp_path):
    from collections import Counter
    from contextlib import contextmanager

    from blink.artifacts import read_bundle
    from blink.campaign import _qualification_report, analyze

    events = []

    class Profiler:
        @contextmanager
        def capture(self):
            events.append('capture')
            try:
                yield
            finally:
                events.append('stop')

        @contextmanager
        def span(self, name):
            events.append(name)
            yield

        def step(self):
            events.append('step')

    class Detector(ToyDetector):
        def warmup(self, image, repetitions):
            events.append('warmup')
            super().warmup(image, repetitions)

    data = generate(tmp_path / 'data', frames=8, size=96)
    out = tmp_path / 'diagnostic'
    policy = Policy('frame_diff', novelty_threshold=1.0, max_refresh=3)
    run_dataset(data, out, Detector(), policy, warmup=2, limit_frames=5, profiler=Profiler())
    metrics, manifest, receipt = read_bundle(out)
    assert metrics['profiled'] is manifest['profiled'] is True
    assert events[:2] == ['warmup', 'capture'] and events[-1] == 'stop'
    calls = metrics['detector_calls']
    assert 0 < calls < 5
    assert Counter(events[2:-1]) == {
        'blink.frame.decode': 5, 'blink.frame.gate': 5, 'blink.frame.journal': 5, 'step': 5,
        'blink.frame.predict': 4, 'blink.frame.novelty': 4,
        'blink.frame.detect': calls, 'blink.frame.association': calls,
    }
    with pytest.raises(ValueError, match='Profiled runs'):
        analyze([out], tmp_path / 'comparison.csv')
    with pytest.raises(ValueError, match='Profiled runs'):
        _qualification_report(out, (metrics, manifest, receipt))
