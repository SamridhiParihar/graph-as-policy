"""SimpleSwitch: AUTO / PAUSED with active hold.

- AUTO: harness moves pass straight through (the gate only reads `mode`).
- PAUSED: the harness waits at its next move; a background thread sends
  "hold here" ticks to the robot so the arm keeps its pose and grip.
- Commands arrive on the "control" channel (PAUSE, RESUME) and are answered
  with an ACK; every mode change is announced on the "status" channel.
"""
from __future__ import annotations

import threading
import time

from intervention.bus.base import Bus
from intervention.contracts.channels import CONTROL, CONTROL_ACK, MODE, PAUSE, RESUME, STATUS
from intervention.contracts.messages import Message, MessageMaker
from intervention.contracts.modes import Mode
from intervention.robot.base import RobotAdapter
from intervention.switch.base import Switch


class SimpleSwitch(Switch):
    def __init__(self, bus: Bus | None = None, robot: RobotAdapter | None = None,
                 hold_hz: float = 20.0) -> None:
        self._mode = Mode.AUTO
        self._auto = threading.Event()
        self._auto.set()
        self._cv = threading.Condition()
        self._robot = robot
        self._hold_period = 1.0 / hold_hz if hold_hz > 0 else 0.0
        self._running = True
        self.hold_ticks = 0
        self._bus = bus
        self._mk = MessageMaker("switch")
        self._hold_thread = threading.Thread(target=self._hold_loop, name="switch-hold", daemon=True)
        self._hold_thread.start()
        if bus is not None:
            bus.subscribe(CONTROL, self._on_control)

    # ---- Switch interface ------------------------------------------------
    @property
    def mode(self) -> Mode:
        return self._mode

    def wait_until_auto(self) -> None:
        self._auto.wait()

    def set_mode(self, mode: Mode, reason: str = "") -> None:
        mode = Mode(mode)
        with self._cv:
            old = self._mode
            self._mode = mode
            if mode is Mode.AUTO:
                self._auto.set()
            else:
                self._auto.clear()
            self._cv.notify_all()
        if self._bus is not None and old is not mode:
            self._bus.publish(STATUS, self._mk.make(STATUS, MODE,
                              {"mode": mode.value, "prev": old.value, "reason": reason}))

    # ---- extras ------------------------------------------------------------
    def attach_robot(self, robot: RobotAdapter) -> None:
        """Give the Switch the robot it must hold while PAUSED."""
        self._robot = robot

    def close(self) -> None:
        with self._cv:
            self._running = False
            self._cv.notify_all()
        self._auto.set()  # never leave a harness thread stuck on shutdown
        self._hold_thread.join(timeout=1.0)

    # ---- internals ---------------------------------------------------------
    def _on_control(self, msg: Message) -> None:
        ok, info = True, ""
        if msg.type == PAUSE:
            if self._mode in (Mode.AUTO, Mode.PAUSED):
                self.set_mode(Mode.PAUSED, reason=msg.data.get("reason", "panel"))
            else:
                ok, info = False, f"cannot pause from {self._mode.value}"
        elif msg.type == RESUME:
            if self._mode in (Mode.PAUSED, Mode.AUTO):
                self.set_mode(Mode.AUTO, reason=msg.data.get("reason", "panel"))
            else:
                ok, info = False, f"cannot resume from {self._mode.value}"
        else:
            ok, info = False, f"unknown command {msg.type}"
        if self._bus is not None:
            self._bus.publish(CONTROL_ACK, self._mk.ack(msg, ok=ok, info=info))

    def _hold_loop(self) -> None:
        while True:
            with self._cv:
                while self._running and self._mode is not Mode.PAUSED:
                    self._cv.wait()
                if not self._running:
                    return
            robot = self._robot
            if robot is not None and self._hold_period > 0:
                t0 = time.perf_counter()
                try:
                    robot.hold()
                    self.hold_ticks += 1
                except Exception as exc:
                    print(f"[intervention.switch] hold failed: {exc!r}")
                rest = self._hold_period - (time.perf_counter() - t0)
                if rest > 0:
                    with self._cv:  # wake early if mode changes
                        self._cv.wait_for(lambda: self._mode is not Mode.PAUSED or not self._running,
                                          timeout=rest)
            else:
                with self._cv:
                    self._cv.wait_for(lambda: self._mode is not Mode.PAUSED or not self._running)
