"""ScriptedPanel: pauses by itself at a chosen node (repeatable tests)."""
from __future__ import annotations

import threading
import time
from typing import Any

from intervention.bus.base import Bus
from intervention.contracts.channels import CONTROL, NODE_STARTED, PAUSE, RESUME, STATUS
from intervention.contracts.messages import Message, MessageMaker
from intervention.contracts.modes import Mode
from intervention.panel.base import ControlPanel
from intervention.switch.simple import SimpleSwitch


class ScriptedPanel(ControlPanel):
    """Sends PAUSE once, when a node whose id contains `node` starts, and
    RESUME `hold_s` seconds after the arm is really being held. If a human
    ends the pause first (resume or take over), no RESUME is sent."""

    def __init__(self, bus: Bus, switch: SimpleSwitch, node: str, hold_s: float) -> None:
        self._bus, self._switch = bus, switch
        self._node, self._hold_s = node, hold_s
        self._mk = MessageMaker("scripted-panel")
        self._stop = threading.Event()
        self._triggered = False
        self._thread: threading.Thread | None = None
        bus.subscribe(STATUS, self._on_status)

    def send(self, command: str) -> bool:
        reply = self._bus.request(CONTROL, self._mk.make(CONTROL, command), 2.0)
        ok = reply is not None and bool(reply.data["ok"])
        self.show({"command": command, "ok": ok})
        return ok

    def show(self, status: dict[str, Any]) -> None:
        print(f"[scripted-panel] {status}", flush=True)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _on_status(self, msg: Message) -> None:
        if msg.type == NODE_STARTED and not self._triggered and self._node in msg.data["node_id"]:
            self._triggered = True
            self._thread = threading.Thread(target=self._run, name="scripted-panel", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        ticks = self._switch.hold_ticks
        if not self.send(PAUSE):
            return
        while self._switch.hold_ticks == ticks:      # harness has not reached a move yet
            if not self._still_paused():
                return
        until = time.monotonic() + self._hold_s
        while time.monotonic() < until:
            if not self._still_paused():
                return
        self.send(RESUME)

    def _still_paused(self) -> bool:
        """Wait a moment. False = the run is over, or a human ended this pause."""
        return not self._stop.wait(0.05) and self._switch.mode is Mode.PAUSED
