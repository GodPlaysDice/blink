import json
import os
import subprocess
from http.server import ThreadingHTTPServer
from threading import Event, Thread

import pytest

from blink.watch import _handler


@pytest.fixture
def observe_monitor(tmp_path):
    """Read the rendered monitor in a real Chrome tab, after its async work finishes."""
    browser = os.environ.get("BLINK_TEST_BROWSER")
    if not browser:
        pytest.skip("Set BLINK_TEST_BROWSER to a Chrome executable")

    def observe(log, url, inspect):
        result = {}
        observed = Event()
        probe = f"""<!doctype html><iframe id="monitor"></iframe><script>
        const monitor = document.querySelector("iframe");
        monitor.onload = () => {{
          const doc = monitor.contentDocument, deadline = Date.now() + 10000;
          const sample = () => {{
            let state;
            try {{ state = ({inspect})(doc); }}
            catch (error) {{ state = {{error: String(error)}}; }}
            if (!state.ready && Date.now() < deadline) {{ setTimeout(sample, 30); return; }}
            fetch("/observed", {{method:"POST",body:JSON.stringify(state)}});
          }};
          sample();
        }};
        monitor.src = {json.dumps(url)};
        </script>""".encode()

        class Handler(_handler(log)):
            def do_GET(self):
                if self.path != "/probe":
                    return super().do_GET()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(probe)))
                self.end_headers()
                self.wfile.write(probe)

            def do_POST(self):
                if self.path != "/observed":
                    return self.send_error(404)
                result.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(204)
                self.end_headers()
                observed.set()

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                with subprocess.Popen(
                    [browser, "--headless", "--no-sandbox", "--disable-gpu",
                     "--disable-dev-shm-usage", f"--user-data-dir={tmp_path / 'chrome'}",
                     f"http://127.0.0.1:{server.server_port}/probe"],
                ) as chrome:
                    try:
                        assert observed.wait(20), f"Chrome sent no observation (exit={chrome.poll()})"
                    finally:
                        chrome.terminate()
                        try:
                            chrome.wait(5)
                        except subprocess.TimeoutExpired:
                            chrome.kill()
            finally:
                server.shutdown()
                worker.join()
        assert result.get("ready"), result
        return result

    return observe
