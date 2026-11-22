import io
import json
import os
import subprocess
from http.server import ThreadingHTTPServer
from threading import Thread
from unittest.mock import Mock

import pytest

from blink.watch import FrameLog, _handler


def write_event(index, latency, action):
    return {"sequence": "camera", "frame_index": index,
            "frame_path": f"sequences/camera/img{index:07d}.jpg", "objects": [
                {"label": 4, "track_id": 12, "source": "detector" if action else "propagated",
                 "box": [12, 16, 24, 36], "score": .75}],
            "timing": {"latency_ms": latency, "action": action,
                       "reason": "initial" if action else "predict", "power_w": None}}


def request(log, path):
    # Exercise the HTTP request parser and response bytes without a listening socket.
    source = io.BytesIO(f"GET {path} HTTP/1.0\r\nHost: localhost\r\n\r\n".encode())
    wire = Mock()
    wire.makefile.return_value = source
    _handler(log)(wire, ("127.0.0.1", 1234), Mock())
    return b"".join(call.args[0] for call in wire.sendall.call_args_list)


def test_live_attach_partial_record_seek_and_detach(tmp_path):
    (tmp_path / "status.json").write_text('{"status": "running"}')
    first, second = write_event(101, 5, 1), write_event(102, 15, 0)
    log = FrameLog(tmp_path)
    assert log.snapshot()["event"] is None
    trace = tmp_path / "frames.jsonl"
    trace.write_text(json.dumps(first) + "\n")
    assert log.snapshot()["event"] == first
    split = json.dumps(second)
    with trace.open("a") as out:
        out.write(split[:10])
    assert log.snapshot()["count"] == 1
    with trace.open("a") as out:
        out.write(split[10:] + "\n")
    result = log.snapshot()
    assert result["status"] == "running" and result["count"] == 2
    assert result["p95_latency_ms"] == pytest.approx(14.5)
    assert result["call_fraction"] == .5
    assert log.snapshot(1)["event"] == first
    before = trace.read_bytes()
    del log
    (tmp_path / "status.json").write_text('{"status": "complete"}')
    replay = FrameLog(tmp_path).snapshot(2)
    assert replay["status"] == "complete" and replay["event"] == second
    assert replay["event"]["timing"]["power_w"] is None
    assert trace.read_bytes() == before


def test_completion_during_poll_never_returns_a_terminal_partial_trace(tmp_path, monkeypatch):
    status = tmp_path / "status.json"
    status.write_text('{"status":"running"}')
    trace = tmp_path / "frames.jsonl"
    trace.write_text(json.dumps(write_event(1, 5, 1)) + "\n")
    log = FrameLog(tmp_path)
    refresh = log._refresh

    def finish_after_reader_hits_eof():
        refresh()
        with trace.open("a") as stream:
            stream.write(json.dumps(write_event(2, 15, 0)) + "\n")
        status.write_text('{"status":"complete"}')
        monkeypatch.setattr(log, "_refresh", refresh)

    monkeypatch.setattr(log, "_refresh", finish_after_reader_hits_eof)
    partial = log.telemetry()
    assert (partial["status"], partial["count"]) == ("running", 1)
    final = log.telemetry()
    assert (final["status"], final["count"]) == ("complete", 2)


def test_open_legacy_monitor_rejoins_timings_when_writer_finishes(tmp_path):
    rows = [{"sequence": "old", "frame_index": i, "objects": []} for i in (1, 2)]
    (tmp_path / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    timing = tmp_path / "timings.csv"
    timing.write_text("sequence,frame_index,action,latency_ms\nold,1,1,10\nold,")
    log = FrameLog(tmp_path)
    assert log.snapshot()["p95_latency_ms"] == 10
    assert log.telemetry()["points"][-1]["action"] is None
    with timing.open("a") as stream:
        stream.write("2,0,20\n")
    (tmp_path / "metrics.json").write_text("{}")
    state = log.snapshot()
    assert (state["status"], state["detector_calls"], state["p95_latency_ms"]) == (
        "legacy", 1, 19.5)
    assert log.telemetry()["points"][-1]["call_fraction"] == .5


def test_image_relocation_and_api(tmp_path):
    from blink.synthetic import generate
    data = generate(tmp_path / "relocated", frames=2, size=100)
    img = next((data / "sequences" / "toy_drone_001").glob("*1.jpg"))
    event = write_event(1, 5, 1)
    event.update(sequence="toy_drone_001", frame_path=str(img.relative_to(data)))
    run = tmp_path / "out"
    run.mkdir()
    (run / "frames.jsonl").write_text(json.dumps(event) + "\n")
    (run / "manifest.json").write_text('{"dataset": "/previous/location"}')
    log = FrameLog(run, data)
    headers, image = request(log, "/image?at=1").split(b"\r\n\r\n", 1)
    assert b"200 OK" in headers and b"image/jpeg" in headers
    assert image == img.read_bytes()
    assert b"200 OK" in request(log, "/")
    assert b"Follow live" in request(log, "/")
    state = json.loads(request(log, "/state?at=1").split(b"\r\n\r\n")[1])
    assert state["event"] == event
    assert b"404 " in request(log, "/image?at=2")
    assert b"400 " in request(log, "/state?at=invalid")
    assert b"404 " in request(FrameLog(run), "/image?at=1")


def test_prearm_monitors_before_runner_reserves_output(tmp_path):
    from blink.artifacts import reserve_directory
    from blink.cli import make_parser
    from blink.watch import run_watch

    run = tmp_path / "upcoming"
    with pytest.raises(FileNotFoundError):
        FrameLog(run)
    log = FrameLog(run, wait=True)
    assert log.snapshot()["status"] == log.telemetry()["status"] == "waiting"
    assert not run.exists()
    assert reserve_directory(run) == run.resolve()
    (run / "status.json").write_text('{"status": "running"}')
    first = write_event(101, 8, 1)
    (run / "frames.jsonl").write_text(json.dumps(first) + "\n")
    assert log.snapshot()["event"] == first
    assert log.telemetry()["points"][0]["frame_index"] == 101
    args = make_parser().parse_args(["watch", str(run), "--wait", "--once"])
    with pytest.raises(ValueError):
        run_watch(args)


def test_source_path_is_confined_to_data_root(tmp_path):
    run = tmp_path / "bundle"
    data = tmp_path / "data"
    run.mkdir()
    data.mkdir()
    event = write_event(1, 3, 1)
    event["frame_path"] = "../outside.jpg"
    (tmp_path / "outside.jpg").write_bytes(b"private")
    (run / "frames.jsonl").write_text(json.dumps(event) + "\n")
    with pytest.raises(ValueError, match="under the data root"):
        FrameLog(run, data).image(1)


def test_legacy_replay_joins_original_timings(tmp_path):
    from blink.synthetic import generate
    data = generate(tmp_path / "data", frames=2, size=100)
    source = data / "sequences" / "toy_drone_001" / "img0000001.jpg"
    source = source.rename(source.with_name("0000001.jpeg"))
    row = {"sequence": "toy_drone_001", "frame_index": 1, "objects": []}
    (tmp_path / "metrics.json").write_text(json.dumps({"dataset": str(data)}))
    (tmp_path / "frames.jsonl").write_text(json.dumps(row) + "\n")
    (tmp_path / "timings.csv").write_text("sequence,frame_index,action,reason,latency_ms\ntoy_drone_001,1,1,initial,9.0\n")
    log = FrameLog(tmp_path)
    state = log.snapshot()
    assert state["status"] == "legacy" and state["p95_latency_ms"] == 9
    assert state["event"]["timing"]["reason"] == "initial"
    assert log.image(1) == ("image/jpeg", source.read_bytes())


@pytest.mark.skipif(not os.environ.get("BLINK_TEST_BROWSER"), reason="Set BLINK_TEST_BROWSER to a Chrome executable")
def test_browser_renders_bookmarked_overlay(tmp_path):
    from blink.synthetic import generate
    data = generate(tmp_path / "data", frames=2, size=100)
    events = [write_event(i, 10, int(i == 1)) for i in (1, 2)]
    for event in events:
        event["sequence"] = "toy_drone_001"
        event["frame_path"] = f"sequences/toy_drone_001/img{event['frame_index']:07d}.jpg"
    run = tmp_path / "run"
    run.mkdir()
    (run / "frames.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (run / "status.json").write_text('{"status":"complete"}')
    log = FrameLog(run, data)
    log.snapshot = Mock(wraps=log.snapshot)
    with ThreadingHTTPServer(("127.0.0.1", 0), _handler(log)) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            render = subprocess.run(
                [os.environ["BLINK_TEST_BROWSER"], "--headless", "--no-sandbox",
                 "--disable-gpu", "--disable-dev-shm-usage",
                 f"--user-data-dir={tmp_path / 'browser'}", "--virtual-time-budget=5000",
                 "--dump-dom", f"http://127.0.0.1:{server.server_port}/#at=1"],
                capture_output=True, text=True, check=True, timeout=30,
            )
        finally:
            server.shutdown()
            worker.join()
    assert 'aria-label="toy_drone_001 source frame 1, 1 recorded boxes"' in render.stdout
    assert 'id="reason">Detect · initial</dd>' in render.stdout
    assert 'id="power">Unavailable</dd>' in render.stdout
    assert log.snapshot.call_count == 2  # One state request and one image request.
