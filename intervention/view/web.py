"""WebView: a small view-only web page with the robot's cameras side by side.

The open page asks for the next picture, gets it, then asks again. So nothing
is encoded while nobody watches, and the page recovers by itself after a
network drop. By default only this machine can open it; from another computer
use an SSH tunnel:  ``ssh -N -L 8009:localhost:8009 <server>``
"""
from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

import cv2
import numpy as np

from intervention.bus.base import Bus
from intervention.contracts.channels import MODE, NODE_STARTED, STATUS
from intervention.contracts.messages import Message
from intervention.robot.base import RobotAdapter
from intervention.view.base import LiveView

WAIT_S = 1.0          # how long one request waits for a new picture
CHECK_S = 0.01        # how often it looks

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Robot live view</title>
<style>
body{margin:0;padding:12px;background:#111;color:#eee;font:16px system-ui,sans-serif}
#mode{display:inline-block;padding:4px 12px;border-radius:6px;background:#555;font-weight:700}
#mode.AUTO{background:#1b7f3b}#mode.PAUSED{background:#b45309}#mode.HUMAN{background:#1d4ed8}
#node,#age{margin-left:12px}#age{color:#aaa}
img{display:block;width:100%;margin-top:12px}
</style>
<span id="mode">-</span><span id="node"></span><span id="age">connecting...</span>
<img id="pic" alt="">
<script>
const $ = id => document.getElementById(id);
let seen = 0, last = 0, online = false, url = null;
async function loop() {
  for (;;) {
    try {
      const r = await fetch("frame.jpg?seen=" + seen, {cache: "no-store", signal: AbortSignal.timeout(5000)});
      if (!r.ok) throw new Error(r.status);
      const mode = r.headers.get("X-Mode");
      $("mode").textContent = $("mode").className = mode;
      $("node").textContent = decodeURIComponent(r.headers.get("X-Node"));
      if (r.status === 200) {
        const next = URL.createObjectURL(await r.blob());
        $("pic").src = next;
        await $("pic").decode().catch(() => {});
        if (url) URL.revokeObjectURL(url);
        url = next; seen = r.headers.get("X-Seq"); last = Date.now();
      }
      online = true;
    } catch (e) {
      online = false;
      await new Promise(done => setTimeout(done, 1000));
    }
  }
}
setInterval(() => {
  const s = Math.round((Date.now() - last) / 1000);
  $("age").textContent = !online ? "no connection, trying again..."
    : !last ? "waiting for the first picture" : s < 2 ? "live" : "no new picture for " + s + " s (arm not moving)";
}, 250);
loop();
</script></html>"""


class WebView(LiveView):
    def __init__(self, robot: RobotAdapter, bus: Bus | None = None, port: int = 8009,
                 host: str = "127.0.0.1", max_fps: float = 10.0, quality: int = 80) -> None:
        self._robot = robot
        self._period = 1.0 / max_fps
        self._quality = quality
        self._lock = threading.Lock()
        self._images: dict[str, np.ndarray] | None = None    # the pictures in _jpeg
        self._jpeg = b""
        self._encoded_at = 0.0
        self.seq = 0                                          # pictures encoded so far
        self.mode, self.node = "AUTO", "-"
        self.closed = False
        self._server = _Server((host, port), _Handler)        # OSError if the port is taken
        self._server.view = self
        self._host = host
        if bus is not None:
            bus.subscribe(STATUS, self._on_status)
        self._thread = threading.Thread(target=self._server.serve_forever, name="web-view", daemon=True)
        self._thread.start()

    # ---- LiveView interface --------------------------------------------------
    @property
    def address(self) -> str:
        host = "localhost" if self._host == "127.0.0.1" else self._host
        return f"http://{host}:{self._server.server_address[1]}"

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=1.0)

    # ---- pictures --------------------------------------------------------------
    def next_jpeg(self, seen: int) -> tuple[int, bytes] | None:
        """Wait a moment for a picture other than number `seen`; None = nothing new."""
        end = time.monotonic() + WAIT_S
        while not self.closed:
            with self._lock:                                  # several pages share one JPEG
                if self._refresh() and self.seq != seen:
                    return self.seq, self._jpeg
            if time.monotonic() >= end:
                return None
            time.sleep(CHECK_S)
        return None

    def _refresh(self) -> bool:
        """Encode the newest pictures if they are new and due. False = nothing to show."""
        images = self._robot.get_images()
        if not images:
            return False
        now = time.monotonic()
        if images is self._images or now - self._encoded_at < self._period:
            return self.seq > 0                               # same object = no new picture
        self._jpeg = _to_jpeg(images, self._quality)
        self._images = images
        self._encoded_at = now
        self.seq += 1
        return True

    def _on_status(self, msg: Message) -> None:
        if msg.type == MODE:
            self.mode = msg.data["mode"]
        elif msg.type == NODE_STARTED:
            self.node = msg.data["node_id"]


def _to_jpeg(images: dict[str, np.ndarray], quality: int) -> bytes:
    """All cameras side by side, each with its name on it."""
    height = max(img.shape[0] for img in images.values())
    tiles = []
    for name, img in images.items():
        tile = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)           # a new array: the original stays untouched
        tile = cv2.copyMakeBorder(tile, 0, height - tile.shape[0], 0, 0, cv2.BORDER_CONSTANT)
        for color, width in (((0, 0, 0), 4), ((255, 255, 255), 1)):
            cv2.putText(tile, name, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, width, cv2.LINE_AA)
        tiles.append(tile)
    ok, data = cv2.imencode(".jpg", np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("could not make a JPEG")
    return data.tobytes()


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    view: WebView

    def handle_error(self, request: Any, client_address: Any) -> None:
        pass                                                  # a page was closed mid-answer


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"                             # keep one connection open

    def do_GET(self) -> None:
        view = self.server.view
        url = urlsplit(self.path)
        if view.closed:                                       # run over: let the page reconnect
            self.close_connection = True
            self._answer(503)
        elif url.path == "/":
            self._answer(200, PAGE.encode(), "text/html; charset=utf-8")
        elif url.path == "/frame.jpg":
            seen = parse_qs(url.query).get("seen", ["0"])[0]
            try:
                new = view.next_jpeg(int(seen) if seen.isdecimal() else 0)
            except Exception as exc:  # noqa: BLE001 - the view must never hurt the run
                print(f"[intervention.view] {exc!r}", flush=True)
                self._answer(500)
                return
            info = {"X-Mode": view.mode, "X-Node": quote(view.node)}
            if new is None:
                self._answer(204, headers=info)
            else:
                self._answer(200, new[1], "image/jpeg", {**info, "X-Seq": str(new[0])})
        else:
            self._answer(404)

    def _answer(self, code: int, body: bytes = b"", kind: str = "text/plain",
                headers: dict[str, str] | None = None) -> None:
        self.send_response(code)
        if code != 204:
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        pass                                                  # no line per picture in the run log
