"""HoldProbe: measures how far the arm moves while it should hold still.

Sits between the Switch and the real RobotAdapter. The drift during a pause
is the offset the harness meets when it continues, i.e. the possible "jump".
"""
from __future__ import annotations

from typing import Any

from intervention.contracts.move import Move
from intervention.robot.base import RobotAdapter


class HoldProbe(RobotAdapter):
    def __init__(self, robot: RobotAdapter) -> None:
        self._robot = robot
        self.hold_in_caller_thread = robot.hold_in_caller_thread
        self.pauses: list[dict[str, Any]] = []     # one entry per held pose
        self.drive_ticks = 0
        self._driven = False                       # since the last hold tick
        self._start: dict[str, Any] | None = None

    def get_state(self) -> dict[str, Any]:
        return self._robot.get_state()

    def get_images(self) -> dict[str, Any]:
        return self._robot.get_images()

    def hold(self) -> bool | None:
        before = self._robot.get_state()
        if self._robot.hold() is False:
            return False
        # Hold ticks do not advance sim_step: a new value = the harness moved
        # since the last hold, so this is a new pause.
        # After driving the arm holds a new pose too.
        if self._driven or self._start is None or before["sim_step"] != self._start["sim_step"]:
            self._start = before
            self.pauses.append({"sim_step": before["sim_step"], "ticks": 0, "max_drift_rad": 0.0,
                                "after_driving": self._driven})
            self._driven = False
        pause = self.pauses[-1]
        pause["ticks"] += 1
        a, b = self._start["joints"], self._robot.get_state()["joints"]
        if a is None or b is None:
            pause["max_drift_rad"] = None          # not measurable
        elif pause["max_drift_rad"] is not None:
            drift = max(abs(x - y) for x, y in zip(a, b))
            pause["max_drift_rad"] = max(pause["max_drift_rad"], drift)
        return True

    def apply_teleop(self, move: Move) -> bool | None:
        if self._robot.apply_teleop(move) is False:
            return False
        self.drive_ticks += 1
        self._driven = True
        return True
