"""SwitchLink: what a teleop program needs from the Switch, over any Bus."""
from __future__ import annotations

import secrets
import threading
import time
from typing import Any

from intervention.bus.base import Bus
from intervention.contracts.channels import (
    CONTINUE, CONTROL, HANDBACK, MOVE, NODE_RESTARTED, NODE_STARTED, PAUSE, RESUME, STATUS, SWITCH_STATE,
    TAKEOVER, TELEOP,
)
from intervention.contracts.messages import Message, MessageMaker
from intervention.contracts.move import Move

COMMANDS = (PAUSE, TAKEOVER, HANDBACK, RESUME, CONTINUE)
ONLINE_S = 1.0                # no word from the Switch for this long = no connection


class SwitchLink:
    def __init__(self, bus: Bus, name: str) -> None:
        self._bus = bus
        # replies are matched by sender name, so two programs must never share one
        self._mk = MessageMaker(f"{name}-{secrets.token_hex(3)}")
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {}
        self._heard_at = float("-inf")
        self._node = "-"
        bus.subscribe(SWITCH_STATE, self._on_state)
        bus.subscribe(STATUS, self._on_status)

    def state(self) -> dict[str, Any]:
        """The Switch's newest state (see channels.STATE), plus `online` and `node`."""
        with self._lock:
            online = time.monotonic() - self._heard_at < ONLINE_S
            return {**self._state, "online": online, "node": self._node}

    def command(self, name: str, choice: str | None = None, timeout_s: float = 2.0) -> tuple[bool, str]:
        """(done, why not). choice: where to go on, for CONTINUE."""
        if name not in COMMANDS:
            raise ValueError("unknown command")
        reply = self._bus.request(CONTROL, self._mk.make(CONTROL, name, {"reason": self._mk.source, "choice": choice}), timeout_s)
        if reply is None:
            return False, "no reply, press again"
        return bool(reply.data["ok"]), reply.data["info"]

    def send_move(self, move: Move, clock: float | None) -> None:
        """clock: from the `state` the human's device had when the Move was made.
        Always pass on the device's own one, or an old Move would look new."""
        self._bus.publish(TELEOP, self._mk.make(TELEOP, MOVE, {**move.to_dict(), "clock": clock}))

    def _on_state(self, msg: Message) -> None:
        with self._lock:
            self._state, self._heard_at = dict(msg.data), time.monotonic()

    def _on_status(self, msg: Message) -> None:
        if msg.type in (NODE_STARTED, NODE_RESTARTED):
            with self._lock:
                self._node = msg.data["node_id"]
