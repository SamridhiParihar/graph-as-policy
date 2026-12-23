"""PhoneServer: a web page with two touch sticks and the takeover buttons.

Runs next to the human, usually on a laptop: the phone reaches it over Wi-Fi,
and it reaches the Switch over the Bus. Everything needs the secret key in the
page's address. The connection to the phone is not encrypted: use a network you trust.

The phone sends its sticks about 20 times per second and gets the Switch's
state back. It returns the newest clock from that state with its next sticks, so
sticks that got stuck anywhere on the way are too old for the Switch.
"""
from __future__ import annotations

import json
import secrets
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

from intervention.teleop.gamepad import GamepadTeleop, PhoneGamepad
from intervention.teleop.link import SwitchLink
from intervention.teleop.phone_page import PAGE

MAX_BODY = 2000               # bytes in one request of the page
PICTURE_HEADERS = ("X-Seq", "X-Mode", "X-Node")


class PhoneServer:
    def __init__(self, link: SwitchLink, host: str = "0.0.0.0", port: int = 8020,
                 view_url: str | None = None, key: str | None = None) -> None:
        """view_url: the live view to take pictures from. OSError if the port is taken."""
        self.link = link
        self.source = PhoneGamepad()
        self.teleop = GamepadTeleop(link, self.source)
        self.view_url = view_url
        self.key = key or secrets.token_urlsafe(12)
        self._sticks_lock = threading.Lock()
        self._server = _Server((host, port), _Handler)
        self._server.phone = self
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, name="phone-page", daemon=True)
        self._thread.start()

    def allowed(self, key: str | None) -> bool:
        return key is not None and secrets.compare_digest(key.encode(), self.key.encode())

    def sticks(self, pad: dict[str, Any]) -> dict[str, Any]:
        with self._sticks_lock:
            self.source.put(pad)
            self.teleop.send(pad.get("clock"))
        return self.link.state()

    def command(self, name: str, choice: str | None = None) -> dict[str, Any]:
        ok, why = self.link.command(name, choice)
        return {**self.link.state(), "ok": ok, "why": why}

    def picture(self, seen: int) -> tuple[int, bytes, dict[str, str]]:
        """The live view's answer. Status 503 = no live view."""
        if self.view_url is None:
            return 503, b"", {}
        try:
            with urllib.request.urlopen(f"{self.view_url}/frame.jpg?seen={seen}", timeout=4) as r:
                return r.status, r.read(), {h: r.headers[h] for h in PICTURE_HEADERS if r.headers[h]}
        except (OSError, ValueError):               # not running, or the tunnel is closed
            return 503, b"", {}

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=1.0)


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    phone: PhoneServer

    def handle_error(self, request: Any, client_address: Any) -> None:
        pass                                        # the phone went away mid-answer


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30                                    # do not keep dead connections

    def do_GET(self) -> None:
        phone = self.server.phone
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        if not phone.allowed(query.get("key", [None])[0]):
            self._answer(403, b"wrong key: open the address from the terminal")
        elif url.path == "/":
            self._answer(200, PAGE.encode(), "text/html; charset=utf-8")
        elif url.path == "/frame.jpg":
            seen = query.get("seen", ["0"])[0]
            status, body, headers = phone.picture(int(seen) if seen.isdecimal() else 0)
            self._answer(status, body, "image/jpeg", headers)
        else:
            self._answer(404)

    def do_POST(self) -> None:
        phone = self.server.phone
        size = self.headers.get("Content-Length", "")
        if not size.isdecimal() or int(size) > MAX_BODY:
            self.close_connection = True            # the body stays unread
            self._answer(400)
            return
        body = self.rfile.read(int(size))
        if not phone.allowed(self.headers.get("X-Key")):
            self._answer(403)
            return
        try:
            data = json.loads(body)
            if self.path == "/sticks":
                reply = phone.sticks(data)
            elif self.path == "/state":
                reply = phone.link.state()
            elif self.path == "/command":
                reply = phone.command(data["command"], data.get("choice"))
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
        self.send_header("Referrer-Policy", "no-referrer")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if code != 204:
            self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        pass
