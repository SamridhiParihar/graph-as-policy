"""WebTeleop: drive the arm and press the takeover buttons from the live-view web page.

The page tells us what is held down about 20 times per second. When the keys are
released, the page loses focus or the connection drops, the Moves stop or say
"not driving", and the arm holds still.

Other users of this machine can reach the page's port too, so every command
needs the secret key that is part of the page's address.
"""
from __future__ import annotations

import secrets
import threading
from typing import Any, Callable

from intervention.bus.base import Bus
from intervention.contracts.channels import CONTINUE, CONTROL, HANDBACK, MOVE, PAUSE, RESUME, TAKEOVER, TELEOP
from intervention.contracts.messages import MessageMaker
from intervention.contracts.move import Move
from intervention.teleop.base import TeleopDevice

COMMANDS = (PAUSE, TAKEOVER, HANDBACK, RESUME, CONTINUE)


class WebTeleop(TeleopDevice):
    """The web server calls `command` and `move` for each request of the page."""

    def __init__(self, bus: Bus, state: Callable[[], dict[str, Any]], key: str | None = None) -> None:
        """state: what the page shows next to the pictures (mode, gripper, ...) and the Switch's clock."""
        self.key = key or secrets.token_urlsafe(12)
        self._bus = bus
        self._mk = MessageMaker("web")
        self._state = state
        self._lock = threading.Lock()
        self._latest: Move | None = None

    def allowed(self, key: str | None) -> bool:
        return key is not None and secrets.compare_digest(key.encode(), self.key.encode())

    def command(self, name: str, choice: str | None = None) -> dict[str, Any]:
        """choice: where to go on, for CONTINUE."""
        if name not in COMMANDS:
            raise ValueError("unknown command")
        reply = self._bus.request(CONTROL, self._mk.make(CONTROL, name, {"reason": "web page", "choice": choice}), 2.0)
        ok = reply is not None and bool(reply.data["ok"])
        why = "no reply, press again" if reply is None else reply.data["info"]
        return {"ok": ok, "why": why, **self._state()}

    def move(self, data: dict[str, Any]) -> dict[str, Any]:
        move = Move.from_dict(data)
        with self._lock:
            self._latest = move
        self._bus.publish(TELEOP, self._mk.make(TELEOP, MOVE, {**move.to_dict(), "clock": data.get("clock")}))
        return self._state()

    def state(self) -> dict[str, Any]:
        return self._state()

    # ---- TeleopDevice interface ------------------------------------------------
    def read_move(self) -> Move | None:
        with self._lock:
            move, self._latest = self._latest, None
        return move
