"""SimpleSwitch: AUTO / PAUSED with active hold.

- AUTO: harness moves pass straight through (the gate only reads `mode`).
- PAUSED: the harness waits, before its next move or in the middle of one; the
  Switch sends "hold here" ticks so the arm keeps its pose and grip. They come from
  a background thread, or from the waiting harness thread if the robot asks
  for that (``hold_in_caller_thread``).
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
        self._caller_hold = threading.Lock()   # only one waiting thread sends ticks
        self._hold_error: str | None = None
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

    def wait_until_auto(self, owns_robot: bool = False) -> None:
        if not self._holds_in_caller():
            self._auto.wait()
            return
        while not self._auto.is_set():
            if self._mode is Mode.PAUSED and owns_robot:
                self._hold_tick()              # nobody else can reach the robot now
            elif self._mode is Mode.PAUSED and self._caller_hold.acquire(blocking=False):
                try:
                    self._hold_tick()
                finally:
                    self._caller_hold.release()
            else:
                self._auto.wait(self._hold_period)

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
            self._mode = Mode.AUTO  # never leave a harness thread stuck on shutdown
            self._cv.notify_all()
        self._auto.set()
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

    def _holds_in_caller(self) -> bool:
        return (self._robot is not None and self._hold_period > 0
                and self._robot.hold_in_caller_thread)

    def _hold_tick(self) -> None:
        """One hold tick, then rest until the next one is due (or mode changes)."""
        t0 = time.perf_counter()
        try:
            if self._robot.hold() is not False:
                self.hold_ticks += 1
        except Exception as exc:
            if repr(exc) != self._hold_error:      # same error every tick: print once
                self._hold_error = repr(exc)
                print(f"[intervention.switch] hold failed: {exc!r}")
        rest = self._hold_period - (time.perf_counter() - t0)
        if rest > 0:
            with self._cv:
                self._cv.wait_for(self._hold_over, timeout=rest)

    def _hold_over(self) -> bool:
        return self._mode is not Mode.PAUSED or not self._running

    def _hold_loop(self) -> None:
        while True:
            with self._cv:
                while self._running and self._mode is not Mode.PAUSED:
                    self._cv.wait()
                if not self._running:
                    return
            if self._robot is not None and self._hold_period > 0 and not self._holds_in_caller():
                self._hold_tick()
            else:
                with self._cv:
                    self._cv.wait_for(self._hold_over)
