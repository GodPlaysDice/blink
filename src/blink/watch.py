"""Read a live or completed run. Image decoding and drawing happen in the browser."""
from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit


WINDOW = 30


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


@dataclass(frozen=True)
class _Entry:
    offset: int
    sequence: str
    latency_ms: float | None
    calls: int | None


class FrameLog:
    """Index complete lines once. Store offsets so boxes stay on disk during replay."""

    def __init__(self, run: Path, data: Path | None = None):
        self.run = Path(run)
        if not self.run.is_dir():
            raise FileNotFoundError(f"Run directory does not exist: {self.run}")
        self.data = Path(data).resolve() if data is not None else None
        self.trace = self.run / "frames.jsonl"
        self.entries: list[_Entry] = []
        self.next_offset = 0
        self.lock = Lock()
        self.legacy_timings: dict[tuple[str, int], dict] | None = None

    def _timing(self, event: dict) -> dict:
        if "timing" in event:
            return event["timing"]
        # Original bundles put all timing fields in a separate CSV.
        if self.legacy_timings is None:
            path = self.run / "timings.csv"
            if not path.exists():
                return {}
            with path.open(encoding="utf-8", newline="") as stream:
                self.legacy_timings = {(r["sequence"], int(r["frame_index"])): r
                                       for r in csv.DictReader(stream)}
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
                prior_calls = self.entries[-1].calls if self.entries else 0
                action = timing.get("action")
                calls = None if action is None or prior_calls is None else prior_calls + int(action)
                latency = timing.get("latency_ms")
                self.entries.append(_Entry(offset, event["sequence"],
                                           float(latency) if latency is not None else None, calls))
                self.next_offset = stream.tell()

    def snapshot(self, at: int | None = None) -> dict:
        """Return a single frame, or the most recent complete frame when at is omitted."""
        with self.lock:
            self._refresh()
            status = _read_json(self.run / "status.json").get("status")
            if status is None:
                status = "legacy" if (self.run / "metrics.json").is_file() else "waiting"
            count = len(self.entries)
            result = {"status": status, "count": count, "position": None, "event": None}
            if not count and at is None:
                return result
            position = at if at is not None else count
            if not 1 <= position <= count:
                raise IndexError(f"Frame position {position} outside 1..{count}")
            entry = self.entries[position - 1]
            with self.trace.open("rb") as stream:
                stream.seek(entry.offset)
                event = json.loads(stream.readline())
            timing = self._timing(event)
            event["timing"] = timing
            recent = self.entries[max(0, position - WINDOW):position]
            latencies = sorted(e.latency_ms for e in recent
                               if e.sequence == entry.sequence and e.latency_ms is not None)
            p95 = None
            if latencies:
                rank = .95 * (len(latencies) - 1)
                i = int(rank)
                p95 = latencies[i] + (latencies[min(i + 1, len(latencies) - 1)] - latencies[i]) * (rank - i)
            result.update(position=position, event=event, p95_latency_ms=p95,
                          window_frames=len(latencies), detector_calls=entry.calls,
                          call_fraction=entry.calls / position if entry.calls is not None else None)
            return result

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
            # Old runs with imgNNNNNNN.jpg naming may store the enclosing archive folder.
            from .data import resolve_visdrone_root
            path = (resolve_visdrone_root(root) / "sequences" / event["sequence"]
                    / f"img{event['frame_index']:07d}.jpg").resolve()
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
                if url.path == "/":
                    mime, body = "text/html; charset=utf-8", files("blink").joinpath("watch.html").read_bytes()
                elif url.path == "/state":
                    mime, body = "application/json", json.dumps(log.snapshot(at), allow_nan=False).encode()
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
    parser.add_argument("--once", action="store_true", help="Print a single JSON snapshot and exit")
    parser.add_argument("--at", type=int, help="1-based trace position for --once (default latest)")


def run_watch(args):
    log = FrameLog(args.run, args.data)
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
              f"For a remote host: ssh -L {port}:127.0.0.1:{port} USER@HOST\n"
              "Press Ctrl+C to close the viewer.", file=sys.stderr, flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return {"viewer": "closed"}
