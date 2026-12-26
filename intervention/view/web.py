"""WebView: a small web page with the robot's cameras side by side.

View-only, unless it is given a ``WebTeleop``: then the page also has the
takeover buttons and drives the arm with the keyboard.

The open page asks for the next picture, gets it, then asks again. So nothing
is encoded while nobody watches, and the page recovers by itself after a
network drop. By default only this machine can open it; from another computer
use an SSH tunnel:  ``ssh -N -L 8009:localhost:8009 <server>``
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

import cv2
import numpy as np

from intervention.bus.base import Bus
from intervention.contracts.channels import MODE, NODE_RESTARTED, NODE_STARTED, STATUS
from intervention.contracts.messages import Message
from intervention.robot.base import RobotAdapter
from intervention.teleop.web import WebTeleop
from intervention.view.base import LiveView

WAIT_S = 1.0          # how long one request waits for a new picture
CHECK_S = 0.01        # how often it looks
DRIVE_FPS = 20.0      # pictures per second at most while the human drives
MAX_BODY = 2000       # bytes in one request of the page

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Robot live view</title>
<style>
body{margin:0;padding:12px;background:#111;color:#eee;font:16px system-ui,sans-serif}
#mode{display:inline-block;padding:4px 12px;border-radius:6px;background:#555;font-weight:700}
#mode.AUTO{background:#1b7f3b}#mode.PAUSED{background:#b45309}#mode.HUMAN{background:#1d4ed8}#mode.RESYNC{background:#7e22ce}
#ai{height:5.6em;overflow:hidden;border:2px solid #7e22ce}#ai:disabled{opacity:.7}#choices #ai small{color:#ccc}
#choices[hidden]{display:none}#choices button{display:block;width:100%;text-align:left;margin:0 0 6px;padding:10px 14px}#choices small{display:block;color:#fbbf24;font-weight:400}
#choices{max-width:560px}
#node,#age{margin-left:12px}#age{color:#aaa}
img{display:block;width:100%;margin-top:12px}
#panel{margin-top:12px}#panel[hidden]{display:none}
button{font:inherit;padding:8px 16px;margin:0 8px 8px 0;border:0;border-radius:6px;background:#333;color:#eee;cursor:pointer}
button:hover{background:#444}button:disabled{opacity:.35;cursor:default}
#say{min-height:1.5em;font-weight:700}#say.bad{color:#f87171}
kbd{background:#333;border-radius:4px;padding:1px 7px;font:inherit}kbd.on{background:#1d4ed8}
#keys span{display:inline-block;margin:4px 20px 4px 0}
</style>
<span id="mode">-</span><span id="node"></span><span id="age">connecting...</span>
<img id="pic" alt="">
<div id="panel" hidden>
<button data-do="PAUSE">Pause (P)</button><button data-do="TAKEOVER">Take over (T)</button>
<button data-do="HANDBACK">Hand back (H)</button><button data-do="RESUME">Resume (R)</button>
<div id="say"></div><div id="choices" hidden></div>
<div id="keys">
<span><kbd data-key="KeyW">W</kbd> <kbd data-key="KeyS">S</kbd> away / towards you</span>
<span><kbd data-key="KeyA">A</kbd> <kbd data-key="KeyD">D</kbd> left / right</span>
<span><kbd data-key="KeyQ">Q</kbd> <kbd data-key="KeyE">E</kbd> up / down</span>
<span><kbd data-key="KeyJ">J</kbd> <kbd data-key="KeyL">L</kbd> turn the hand</span>
<span><kbd data-key="Shift">Shift</kbd> faster</span>
<span><kbd data-key="Space">Space</kbd> gripper: <b id="grip">-</b></span>
</div>Directions are as you see them in the left picture. Let go of the keys and the arm stops.
</div>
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

// ---- driving (only if the address holds the secret key) ----
const secret = new URLSearchParams(location.search).get("key");
const DIRS = {KeyW: ["away", 1], KeyS: ["away", -1], KeyD: ["right", 1], KeyA: ["right", -1],
              KeyQ: ["up", 1], KeyE: ["up", -1], KeyJ: ["turn", 1], KeyL: ["turn", -1]};
const DO = {KeyP: "PAUSE", KeyT: "TAKEOVER", KeyH: "HANDBACK", KeyR: "RESUME"};
const CAN = {AUTO: ["PAUSE", "TAKEOVER"], PAUSED: ["TAKEOVER", "HANDBACK", "RESUME"], HUMAN: ["PAUSE", "HANDBACK"],
             RESYNC: ["TAKEOVER"]};
const held = new Set();
let fast = false, state = {}, grip = null, wasHeld = false, bad = "";
async function post(path, body) {
  const r = await fetch(path, {method: "POST", cache: "no-store", signal: AbortSignal.timeout(path === "move" ? 1000 : 4000),
    headers: {"X-Key": secret, "Content-Type": "application/json"}, body: JSON.stringify(body)});
  if (!r.ok) throw new Error(r.status === 403 ? "wrong key in the address: open the address from the terminal" : "error " + r.status);
  return r.json();
}
// ---- after a hand-back: where to go on ----
let listed = "";
// The AI's box keeps its size, so the buttons below it stay where they are.
function showSuggestion(list, pick) {
  const box = $("ai"), s = state.suggestion;
  if (!box || !s) return;
  const c = list.find(c => c.id === s.choice);
  box.disabled = !c;
  box.onclick = c ? () => pick(c) : null;
  box.textContent = s.thinking ? "AI is looking at the scene" + (s.automatic ? ", then it goes on by itself..." : ". You can already choose below...")
    : c ? "AI suggests: " + c.label : "AI: no suggestion";
  const why = document.createElement("small");
  why.textContent = s.reason;
  box.append(why);
}
function showChoices(open, pick) {
  const list = open ? state.choices || [] : [], now = JSON.stringify(list);
  if (now === listed) return showSuggestion(list, pick);      // do not rebuild buttons under a finger
  listed = now;
  $("choices").hidden = !list.length;
  $("choices").replaceChildren(...list.map(c => {
    const b = document.createElement("button");
    b.textContent = c.label;
    if (c.warning) {
      const w = document.createElement("small");
      w.textContent = "\\u26a0 " + c.warning;
      b.append(w);
    }
    b.onclick = () => pick(c);
    return b;
  }));
  if (list.length && state.suggestion) {
    const box = document.createElement("button");
    box.id = "ai";
    $("choices").prepend(box);
    showSuggestion(list, pick);
  }
}
function show() {
  showChoices(state.mode === "RESYNC", c => command("CONTINUE", c.id));
  const allowed = (CAN[state.mode] || []).filter(c =>
    state.mode !== "PAUSED" || (c !== "RESUME" || !state.driven) && (c !== "HANDBACK" || state.driven));
  document.querySelectorAll("[data-do]").forEach(b => b.disabled = !allowed.includes(b.dataset.do));
  document.querySelectorAll("[data-key]").forEach(k =>
    k.classList.toggle("on", k.dataset.key === "Shift" ? fast : held.has(k.dataset.key)));
  $("grip").textContent = state.gripper === undefined ? "-" : state.gripper > 0.5 ? "open" : "closed";
  const waiting = "waiting for GaP to reach its next move...";
  $("say").className = bad ? "bad" : "";
  $("say").textContent = bad || (state.mode === "HUMAN" ? (state.ready ? "You are driving" : waiting)
    : state.mode === "PAUSED" ? (!state.ready ? waiting : state.driven ? "Paused. Hand back when you are done"
    : "Paused") : state.mode === "RESYNC" ? "Where should GaP go on? The arm holds still."
    + (state.warning ? " \\u26a0 " + state.warning : "") : "");
}
async function command(name, choice) {
  held.clear();
  try { const r = await post("command", {command: name, choice}); state = r; bad = r.ok ? "" : r.why; }
  catch (e) { bad = e.message; }
  show();
}
async function drive() {
  for (;;) {
    const t0 = performance.now(), human = state.mode === "HUMAN", holding = held.size > 0;
    try {
      if (human && (holding || wasHeld || grip !== null)) {
        const move = {drive: holding, gripper: grip, clock: state.clock};   // clock: shows how old this is
        for (const k of held) move[DIRS[k][0]] = (move[DIRS[k][0]] || 0) + DIRS[k][1] * (fast ? 1 : 1 / 2);
        grip = null; wasHeld = holding;
        state = await post("move", move);
      } else {
        state = await post("state", {});
        await new Promise(done => setTimeout(done, human ? 0 : 200));
      }
      if (bad.startsWith("no connection") || bad.startsWith("wrong")) bad = "";
    } catch (e) {
      bad = e.message.startsWith("wrong") || e.message.startsWith("error") ? e.message : "no connection, trying again...";
      await new Promise(done => setTimeout(done, 300));
    }
    show();
    await new Promise(done => setTimeout(done, Math.max(0, 50 - (performance.now() - t0))));
  }
}
if (secret) {
  $("panel").hidden = false;
  const letGo = () => { held.clear(); fast = false; show(); };
  addEventListener("blur", letGo);
  document.addEventListener("visibilitychange", () => document.hidden && letGo());
  addEventListener("keydown", e => {
    if (e.metaKey || e.ctrlKey || e.altKey) return letGo();     // a browser shortcut, not for us
    fast = e.shiftKey;
    if (!(e.code in DIRS || e.code in DO || e.code === "Space")) return show();
    e.preventDefault();
    if (e.repeat) return;
    if (e.code in DO) command(DO[e.code]);
    else if (state.mode !== "HUMAN") return;
    else if (e.code === "Space") grip = state.gripper > 0.5 ? 0 : 1;
    else held.add(e.code);
    show();
  });
  addEventListener("keyup", e => {
    fast = e.shiftKey;
    held.delete(e.code);
    if (e.code === "Space") e.preventDefault();
    show();
  });
  document.querySelectorAll("[data-do]").forEach(b => b.onclick = () => { b.blur(); command(b.dataset.do); });
  drive();
}
</script></html>"""


class WebView(LiveView):
    def __init__(self, robot: RobotAdapter, bus: Bus | None = None, port: int = 8009,
                 host: str = "127.0.0.1", max_fps: float = 10.0, quality: int = 80,
                 teleop: WebTeleop | None = None) -> None:
        self._robot = robot
        self.teleop = teleop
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
        address = f"http://{host}:{self._server.server_address[1]}"
        return address if self.teleop is None else f"{address}/?key={self.teleop.key}"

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
        period = min(self._period, 1.0 / DRIVE_FPS) if self.mode == "HUMAN" else self._period
        if images is self._images or now - self._encoded_at < period:
            return self.seq > 0                               # same object = no new picture
        self._jpeg = _to_jpeg(images, self._quality)
        self._images = images
        self._encoded_at = now
        self.seq += 1
        return True

    def _on_status(self, msg: Message) -> None:
        if msg.type == MODE:
            self.mode = msg.data["mode"]
        elif msg.type in (NODE_STARTED, NODE_RESTARTED):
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

    def do_POST(self) -> None:
        """A button or key of the page. Needs the secret key."""
        teleop = self.server.view.teleop
        size = self.headers.get("Content-Length", "")
        if not size.isdecimal() or int(size) > MAX_BODY:
            self.close_connection = True                      # the body stays unread
            self._answer(400)
            return
        body = self.rfile.read(int(size))
        if self.server.view.closed or teleop is None:
            self.close_connection = True
            self._answer(503 if teleop is not None else 404)
            return
        if not teleop.allowed(self.headers.get("X-Key")):
            self._answer(403)
            return
        try:
            data = json.loads(body)
            if self.path == "/move":
                reply = teleop.move(data)
            elif self.path == "/command":
                reply = teleop.command(data["command"], data.get("choice"))
            elif self.path == "/state":
                reply = teleop.state()
            else:
                self._answer(404)
                return
        except (ValueError, TypeError, KeyError, AttributeError):
            self._answer(400)
            return
        self._answer(200, json.dumps(reply).encode(), "application/json")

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
