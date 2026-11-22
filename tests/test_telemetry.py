"""Both monitors operate on the same journal, including while a run is active."""

import io
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from http.server import ThreadingHTTPServer
from threading import Event, Thread
from unittest.mock import Mock

import pytest

from blink.artifacts import validate_bundle
from blink.detectors import ToyDetector
from blink.policies import Policy
from blink.runner import run_dataset
from blink.synthetic import generate
from blink.watch import FrameLog, _handler


def record(index, *, sequence="A", latency=10, action=1, power=None):
    return {"sequence": sequence, "frame_index": index, "objects": [],
            "timing": {"action": action, "latency_ms": latency, "power_w": power}}


def get(log, path, status=200):
    stream = io.BytesIO(f"GET {path} HTTP/1.0\r\nHost: localhost\r\n\r\n".encode())
    wire = Mock()
    wire.makefile.return_value = stream
    _handler(log)(wire, ("127.0.0.1", 1234), Mock())
    response = b"".join(call.args[0] for call in wire.sendall.call_args_list)
    head, body = response.split(b"\r\n\r\n", 1)
    assert int(head.split()[1]) == status, response[:350]
    return body


def test_both_monitors_observe_one_inflight_fixture(tmp_path):
    data = generate(tmp_path / "data", frames=6, size=96)
    run = tmp_path / "run"
    blocked, resume = Event(), Event()

    class PausingDetector(ToyDetector):
        calls = 0

        def detect(self, frame):
            self.calls += 1
            if self.calls == 2:
                blocked.set()
                assert resume.wait(15)
            return super().detect(frame)

    detector = PausingDetector()
    with ThreadPoolExecutor(max_workers=1) as pool:
        executing = pool.submit(run_dataset, data, run, detector, Policy("full"), warmup=0)
        try:
            assert blocked.wait(15)
            log = FrameLog(run)
            trace = run / "frames.jsonl"
            initial = trace.read_bytes()
            video = json.loads(get(log, "/state"))
            telemetry = json.loads(get(log, "/telemetry.json"))
            assert video["status"] == telemetry["status"] == "running"
            assert video["count"] == telemetry["count"] == 1
            first = telemetry["points"][0]
            assert first["frame_index"] == video["event"]["frame_index"] == 1
            assert first["latency_ms"] == video["event"]["timing"]["latency_ms"]
            assert first["call_fraction"] == 1 and first["power_w"] is None
            assert get(log, "/image?at=1") == (data / video["event"]["frame_path"]).read_bytes()
            assert b"/telemetry" in get(log, "/")
            assert trace.read_bytes() == initial
        finally:
            resume.set()
        executing.result(timeout=15)

    assert validate_bundle(run)["detector_calls"] == detector.calls == 6
    final = json.loads(get(log, "/telemetry.json"))
    assert final["status"] == "complete" and final["count"] == 6
    assert json.loads(get(FrameLog(run), "/telemetry.json?at=1"))["points"] == [first]


def test_wait_partial_line_and_power_gaps(tmp_path):
    log = FrameLog(tmp_path)
    empty = json.loads(get(log, "/telemetry.json"))
    assert empty["count"] == 0 and not empty["points"] and empty["position"] is None
    assert empty["status"] == "waiting"
    rows = [record(101, latency=12, power=40),
            record(102, latency=18, action=0, power=None),
            record(103, latency=15, action=0, power=44)]
    trace = tmp_path / "frames.jsonl"
    partial = json.dumps(rows[-1])
    trace.write_text("".join(json.dumps(r) + "\n" for r in rows[:2]) + partial[:10])
    midway = json.loads(get(log, "/telemetry.json"))
    assert midway["count"] == 2
    assert [p["power_w"] for p in midway["points"]] == [40, None]
    with trace.open("a") as handle:
        handle.write(partial[10:] + "\n")
    finished = json.loads(get(log, "/telemetry.json"))
    assert [p["power_w"] for p in finished["points"]] == [40, None, 44]
    assert finished["points"][-1]["call_fraction"] == pytest.approx(1 / 3)
    assert finished["points"][-1]["p95_latency_ms"] == pytest.approx(17.7)
    assert json.loads(get(log, "/telemetry.json?at=2"))["points"] == midway["points"]
    get(log, "/telemetry.json?at=99", status=404)
    get(log, "/telemetry.json?at=no", status=400)


def test_bounded_history_keeps_rolling_context_and_resets_at_next_sequence(tmp_path):
    rows = [record(i + 100, latency=i, action=int(i % 3 == 0)) for i in range(1, 151)]
    rows.append(record(501, sequence="B", latency=500, action=0, power=50))
    (tmp_path / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    log = FrameLog(tmp_path)
    first = json.loads(get(log, "/telemetry.json?at=150"))
    assert first["window"] == 30 and len(first["points"]) == 120
    assert [p["frame_index"] for p in first["points"]] == list(range(131, 251))
    # The first plotted frame also uses the preceding, off-screen observations.
    for point, expected in [(first["points"][0], 29.55), (first["points"][-1], 148.55)]:
        assert point["p95_latency_ms"] == pytest.approx(expected)
        assert point["call_fraction"] == pytest.approx(1 / 3)
    second = json.loads(get(log, "/telemetry.json"))
    assert second["count"] == 151 and second["sequence"] == "B"
    assert len(second["points"]) == 1
    point = second["points"][0]
    assert point["frame_index"] == 501 and point["p95_latency_ms"] == 500
    assert point["call_fraction"] == 0 and point["power_w"] == 50


def test_telemetry_reads_legacy_csv_without_a_sensor(tmp_path):
    events = [{"sequence": "old", "frame_index": i, "objects": []} for i in (1, 2)]
    (tmp_path / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in events))
    (tmp_path / "metrics.json").write_text("{}")
    (tmp_path / "timings.csv").write_text("sequence,frame_index,action,latency_ms\n"
                                          "old,1,1,50\nold,2,0,10\n")
    result = json.loads(get(FrameLog(tmp_path), "/telemetry.json"))
    assert result["status"] == "legacy"
    assert [p["power_w"] for p in result["points"]] == [None, None]
    assert result["points"][-1]["call_fraction"] == .5
    assert result["points"][-1]["p95_latency_ms"] == pytest.approx(48)


def test_unknown_decision_leaves_a_gap_until_it_leaves_the_window(tmp_path):
    rows = [record(i, action=None if i == 2 else 0) for i in range(1, 33)]
    (tmp_path / "frames.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    points = FrameLog(tmp_path).telemetry()["points"]
    assert points[0]["call_fraction"] == 0
    assert all(point["call_fraction"] is None for point in points[1:31])
    assert points[-1]["call_fraction"] == 0


class ElementAttributes(HTMLParser):
    def __init__(self):
        super().__init__()
        self.by_id = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.by_id[attrs["id"]] = attrs


@pytest.mark.skipif(not os.environ.get("BLINK_TEST_BROWSER"), reason="Set BLINK_TEST_BROWSER to Chrome")
def test_browser_draws_telemetry_from_trace_alone(tmp_path):
    # No source images or manifest are available to this second display.
    rows = [record(i, action=i % 2, power=w) for i, w in enumerate((24, 25, None, 39, 50), start=1)]
    (tmp_path / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "status.json").write_text('{"status":"complete"}')
    with ThreadingHTTPServer(("127.0.0.1", 0), _handler(FrameLog(tmp_path))) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            rendered = subprocess.run(
                [os.environ["BLINK_TEST_BROWSER"], "--headless", "--no-sandbox", "--disable-gpu",
                 "--disable-dev-shm-usage", f"--user-data-dir={tmp_path / 'chrome'}",
                 "--virtual-time-budget=5000", "--dump-dom",
                 f"http://127.0.0.1:{server.server_port}/telemetry#at=4"],
                capture_output=True, text=True, check=True, timeout=30)
        finally:
            server.shutdown()
            worker.join()
    dom = ElementAttributes()
    dom.feed(rendered.stdout)
    assert dom.by_id["video-link"]["href"] == "/#at=4"
    assert dom.by_id["power-chart"]["data-samples"] == "3"
    assert dom.by_id["power-chart"]["data-segments"] == "2"
    assert dom.by_id["calls-chart"]["data-samples"] == "4"
    assert dom.by_id["latency-chart"]["data-samples"] == "4"
