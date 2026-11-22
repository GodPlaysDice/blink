"""Read a live or completed run. Image decoding and drawing happen in the browser."""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import deque
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit


WINDOW = 30
HISTORY = 120


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def _reading(value) -> float | None:
    """Optional measurements also appear as strings or empty cells in legacy CSV."""
    try:
        reading = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return reading if math.isfinite(reading) and reading >= 0 else None


@dataclass(frozen=True, slots=True)
class _Entry:
    offset: int
    sequence: str
    frame_index: int
    action: int | None
    latency_ms: float | None
    power_w: float | None
    calls: int | None
    p95_latency_ms: float | None
    window_frames: int
    call_fraction: float | None


class FrameLog:
    """Index complete lines once. Store offsets so boxes stay on disk during replay."""

    def __init__(self, run: Path, data: Path | None = None, *, wait: bool = False):
        self.run = Path(run)
        if not self.run.is_dir() and (not wait or self.run.exists()):
            raise FileNotFoundError(f"Run directory does not exist: {self.run}")
        self.data = Path(data).resolve() if data is not None else None
        self.trace = self.run / "frames.jsonl"
        self.entries: list[_Entry] = []
        self.next_offset = 0
        self.lock = Lock()
        self.legacy_timings: dict[tuple[str, int], dict] | None = None
        self.legacy_complete = False
        self.legacy_image_sequence: tuple[Path, str] | None = None
        self.legacy_images: dict[int, Path] = {}
        self.recent: deque[tuple[int | None, float | None]] = deque(maxlen=WINDOW)

    def _timing(self, event: dict) -> dict:
        if "timing" in event:
            return event["timing"]
        # Original bundles put all timing fields in a separate CSV.
        if self.legacy_timings is None:
            path = self.run / "timings.csv"
            if path.is_file():
                with path.open(encoding="utf-8", newline="") as stream:
                    lines = stream if self.legacy_complete else (
                        line for line in stream if line.endswith("\n"))
                    self.legacy_timings = {(r["sequence"], int(r["frame_index"])): r
                                           for r in csv.DictReader(lines)}
            else:
                self.legacy_timings = {}
        return self.legacy_timings.get((event["sequence"], event["frame_index"]), {})

    def _refresh(self) -> None:
        if not self.trace.exists():
            return
        with self.trace.open("rb") as stream:
            stream.seek(self.next_offset)
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line.endswith(b"\n"):
                    break  # A later poll can consume the writer's complete line.
                event = json.loads(line)
                timing = self._timing(event)
                previous = self.entries[-1] if self.entries else None
                if previous is not None and previous.sequence != event["sequence"]:
                    self.recent.clear()
                prior_calls = previous.calls if previous else 0
                raw_action = _reading(timing.get("action"))
                action = int(raw_action) if raw_action in (0, 1) else None
                calls = None if action is None or prior_calls is None else prior_calls + int(action)
                latency = _reading(timing.get("latency_ms"))
                self.recent.append((action, latency))
                actions = [a for a, _ in self.recent if a is not None]
                call_fraction = sum(actions) / len(self.recent) if len(actions) == len(self.recent) else None
                latencies = sorted(ms for _, ms in self.recent if ms is not None)
                p95 = None
                if latencies:
                    rank = .95 * (len(latencies) - 1)
                    lo, hi = math.floor(rank), math.ceil(rank)
                    p95 = latencies[lo] + (latencies[hi] - latencies[lo]) * (rank - lo)
                self.entries.append(_Entry(
                    offset, event["sequence"], event["frame_index"], action, latency,
                    _reading(timing.get("power_w")), calls, p95, len(latencies),
                    call_fraction))
                self.next_offset = stream.tell()

    def _cursor(self, at: int | None) -> dict:
        # Read the receipt before EOF. A terminal response then includes every
        # frame the writer flushed before publishing that receipt.
        status = _read_json(self.run / "status.json").get("status")
        if status is None:
            status = "legacy" if (self.run / "metrics.json").is_file() else "waiting"
        if status == "legacy" and not self.legacy_complete:
            self.legacy_complete = True
            # The original writer emitted frames first, timings second, metrics
            # last. Rejoin once if we attached before its timing table was ready.
            if self.legacy_timings is not None:
                self.legacy_timings = None
                self.entries.clear()
                self.recent.clear()
                self.next_offset = 0
        self._refresh()
        count = len(self.entries)
        position = at if at is not None else (count or None)
        if position is not None and not 1 <= position <= count:
            raise IndexError(f"Frame position {position} outside 1..{count}")
        return {"status": status, "count": count, "position": position}

    def snapshot(self, at: int | None = None) -> dict:
        """Return a single frame, or the most recent complete frame when at is omitted."""
        with self.lock:
            result = {**self._cursor(at), "event": None}
            position = result["position"]
            if position is None:
                return result
            entry = self.entries[position - 1]
            with self.trace.open("rb") as stream:
                stream.seek(entry.offset)
                event = json.loads(stream.readline())
            timing = self._timing(event)
            event["timing"] = timing
            result.update(event=event, p95_latency_ms=entry.p95_latency_ms,
                          window_frames=entry.window_frames, detector_calls=entry.calls,
                          call_fraction=entry.calls / position if entry.calls is not None else None)
            return result

    def telemetry(self, at: int | None = None) -> dict:
        """Return sequence-local rolling measurements ending at a journal position."""
        with self.lock:
            cursor = self._cursor(at)
            position = cursor["position"]
            points = []
            sequence = None
            if position is not None:
                sequence = self.entries[position - 1].sequence
                for index in range(position - 1, max(-1, position - HISTORY - 1), -1):
                    entry = self.entries[index]
                    if entry.sequence != sequence:
                        break
                    points.append({"position": index + 1, "frame_index": entry.frame_index,
                                   "action": entry.action, "latency_ms": entry.latency_ms,
                                   "p95_latency_ms": entry.p95_latency_ms,
                                   "call_fraction": entry.call_fraction, "power_w": entry.power_w})
                points.reverse()
            return {**cursor, "sequence": sequence, "window": WINDOW, "points": points}

    def image(self, at: int) -> tuple[str, bytes]:
        event = self.snapshot(at)["event"]
        root = self.data
        if root is None:
            manifest = _read_json(self.run / "manifest.json")
            dataset = manifest.get("dataset") or _read_json(self.run / "metrics.json").get("dataset")
            if not dataset:
                raise FileNotFoundError("Source frames unavailable. Supply the data root with --data.")
            root = Path(dataset).resolve()
        if event.get("frame_path"):
            path = (root / event["frame_path"]).resolve()
        else:
            from .data import index_sequence_images, resolve_visdrone_root
            key = (root, event["sequence"])
            with self.lock:
                if key != self.legacy_image_sequence:
                    directory = (resolve_visdrone_root(root) / "sequences" / event["sequence"]).resolve()
                    if not directory.is_relative_to(root):
                        raise ValueError("Frame must be under the data root")
                    self.legacy_images = index_sequence_images(directory)
                    self.legacy_image_sequence = key
                if event["frame_index"] not in self.legacy_images:
                    raise FileNotFoundError("Recorded source frame missing from the matching dataset.")
                path = self.legacy_images[event["frame_index"]].resolve()
        media = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
        if not path.is_relative_to(root) or path.suffix.lower() not in media:
            raise ValueError("Frame must be a recorded JPEG or PNG under the data root")
        if not path.is_file():
            raise FileNotFoundError("Source image missing. Supply the matching data root with --data.")
        return media[path.suffix.lower()], path.read_bytes()


def _handler(log: FrameLog):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            try:
                query = parse_qs(url.query)
                at = int(query["at"][0]) if "at" in query else None
                if url.path in ("/", "/telemetry"):
                    page = "watch.html" if url.path == "/" else "telemetry.html"
                    mime, body = "text/html; charset=utf-8", files("blink").joinpath(page).read_bytes()
                elif url.path == "/state":
                    mime, body = "application/json", json.dumps(log.snapshot(at), allow_nan=False).encode()
                elif url.path == "/telemetry.json":
                    mime, body = "application/json", json.dumps(log.telemetry(at), allow_nan=False).encode()
                elif url.path == "/image" and at is not None:
                    mime, body = log.image(at)
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
            except (FileNotFoundError, IndexError) as exc:
                self.send_error(HTTPStatus.NOT_FOUND, str(exc))
                return
            except (ValueError, KeyError) as exc:
                self.send_error(HTTPStatus.BAD_REQUEST, str(exc))
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # Normal when the operator seeks or closes the tab.

        def log_message(self, format, *args):
            pass  # Poll requests would obscure the terminal instructions.

    return Handler


def add_watch_parser(subparsers):
    parser = subparsers.add_parser("watch", help="Watch a live run or replay a recorded one")
    parser.add_argument("run", type=Path, help="A single run's output directory")
    parser.add_argument("--data", type=Path, help="Replacement data root when replaying on another machine")
    parser.add_argument("--port", type=int, default=8765, help="Local viewer port (default 8765)")
    parser.add_argument("--wait", action="store_true",
                        help="Serve the viewer immediately and follow this exact directory when it appears")
    parser.add_argument("--once", action="store_true", help="Print a single JSON snapshot and exit")
    parser.add_argument("--at", type=int, help="1-based trace position for --once (default latest)")


def run_watch(args):
    if args.wait and args.once:
        raise ValueError("--wait serves a live monitor and cannot be combined with --once")
    log = FrameLog(args.run, args.data, wait=args.wait)
    if args.once:
        try:
            return log.snapshot(args.at)
        except IndexError as exc:
            raise ValueError(str(exc)) from exc
    if args.at is not None:
        raise ValueError("--at requires --once. Use the browser slider to seek.")
    if not 0 <= args.port <= 65535:
        raise ValueError("Port must be between 0 and 65535")
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), _handler(log))
    except OSError as exc:
        raise RuntimeError(f"Could not start local viewer: {exc}") from exc
    with server:
        port = server.server_port
        print(f"Blink viewer: http://127.0.0.1:{port}/\n"
              f"Telemetry monitor: http://127.0.0.1:{port}/telemetry\n"
              f"For a remote host: ssh -L {port}:127.0.0.1:{port} USER@HOST\n"
              "Press Ctrl+C to close the viewer.", file=sys.stderr, flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return {"viewer": "closed"}
