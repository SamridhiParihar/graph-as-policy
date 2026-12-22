"""GamepadTeleop: sticks -> Move. The stick values come from any GamepadSource.

Raw values, the same for every source:
    left   [x, y]   right / left,  away from you / towards you      -1..1
    right  [x, y]   turn the hand, up / down                        -1..1
    drive  bool     a thumb is on a stick: without it the arm holds still
    gripper         0 = close, 1 = open, None = leave it
"""
from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from typing import Any

from intervention.contracts.modes import Mode
from intervention.contracts.move import Move
from intervention.teleop.base import GamepadSource, TeleopDevice
from intervention.teleop.link import SwitchLink

DEAD_ZONE = 0.12              # a resting thumb must not drive
SEND_S = 0.05


def _curve(value: Any) -> float:
    """Slow and precise near the middle, full speed at the edge."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("not a finite number")
    size = (min(1.0, abs(value)) - DEAD_ZONE) / (1.0 - DEAD_ZONE)
    return math.copysign(size * size, value) if size > 0 else 0.0


def to_move(pad: dict[str, Any]) -> Move:
    """ValueError / TypeError if the values make no sense: they may come from outside."""
    (lx, ly), (rx, ry) = pad.get("left", (0, 0)), pad.get("right", (0, 0))
    # stick to the right = the hand turns clockwise seen from above, which is a negative turn
    return Move.from_dict({"right": _curve(lx), "away": _curve(ly), "turn": -_curve(rx), "up": _curve(ry),
                           "drive": pad.get("drive"), "gripper": pad.get("gripper")})


class PhoneGamepad(GamepadSource):
    """Holds what the phone page sent last."""

    def __init__(self) -> None:
        self._pad: dict[str, Any] = {}

    def put(self, pad: dict[str, Any]) -> None:
        self._pad = pad

    def read(self) -> dict[str, Any]:
        return self._pad


class ScriptedGamepad(GamepadSource):
    """Plays a JSON file: a list of parts, each raw values + how many `seconds` they are held.

        [{"seconds": 1.0, "right": [0, 0.7]}, {"seconds": 0.5}, {"seconds": 0.5, "gripper": 1}]

    A part with a stick away from the middle drives; its gripper value is sent once.
    The time starts at the first `read`."""

    def __init__(self, path: str | Path) -> None:
        self._parts = json.loads(Path(path).read_text())
        if not isinstance(self._parts, list) or not self._parts:
            raise ValueError("a gamepad script is a list of parts")
        for part in self._parts:                    # find mistakes before the arm moves
            unknown = set(part) - {"seconds", "left", "right", "gripper"}
            if unknown or not 0 < float(part["seconds"]) < math.inf:
                raise ValueError(f"bad part in the gamepad script: {part}")
            to_move(part)
        self._start: float | None = None
        self._gripper_sent: set[int] = set()
        self.done = False

    def read(self) -> dict[str, Any]:
        now = time.monotonic()
        if self._start is None:
            self._start = now
        end = self._start
        for i, part in enumerate(self._parts):
            end += float(part["seconds"])
            if now < end:
                pad = {"left": part.get("left", [0, 0]), "right": part.get("right", [0, 0])}
                pad["drive"] = any((*pad["left"], *pad["right"]))
                if i not in self._gripper_sent:
                    self._gripper_sent.add(i)
                    pad["gripper"] = part.get("gripper")
                return pad
        self.done = True
        return {}


class GamepadTeleop(TeleopDevice):
    def __init__(self, link: SwitchLink, source: GamepadSource) -> None:
        self.link = link
        self.source = source
        self._lock = threading.Lock()

    def read_move(self) -> Move:
        return to_move(self.source.read())

    def send(self, clock: float | None) -> Move:
        with self._lock:
            move = self.read_move()
            self.link.send_move(move, clock)
        return move


def play(teleop: GamepadTeleop, wait_s: float = 60.0) -> str:
    """Take over, play a ScriptedGamepad to its end, hand back. Returns what went wrong, or ""."""
    link = teleop.link
    ok, why = link.command("TAKEOVER")
    if not ok:
        return f"could not take over: {why}"

    def driving() -> bool:
        s = link.state()
        return s["online"] and s.get("mode") == Mode.HUMAN.value and s["ready"]

    end = time.monotonic() + wait_s                 # the harness may still be thinking
    while not driving():
        if time.monotonic() > end:
            return "the arm did not get ready"
        time.sleep(SEND_S)
    while True:
        state = link.state()
        if not state["online"]:
            return "connection lost while driving: the arm holds still"
        if state["mode"] != Mode.HUMAN.value:
            return f"somebody changed the mode to {state['mode']}"
        teleop.send(state["clock"])                 # the last one says "let go"
        if teleop.source.done:
            break
        time.sleep(SEND_S)
    ok, why = link.command("HANDBACK")
    return "" if ok else f"could not hand back: {why}"
