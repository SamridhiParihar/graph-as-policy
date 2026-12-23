"""The signal that ends a harness move whose plan no longer fits."""
from __future__ import annotations

from typing import Any

from intervention.contracts.resume import SAME_STEP


class StepOutdated(BaseException):
    """A human drove the robot, so this move must not be finished.

    Not an ``Exception`` on purpose: harness code that catches errors to try a
    fallback move must not catch this one."""

    def __init__(self, text: str = "a human drove the robot", choice: str = SAME_STEP,
                 robot_state: dict[str, Any] | None = None) -> None:
        super().__init__(text)
        self.choice = choice                    # where to go on, see contracts/resume.py
        self.robot_state = robot_state or {}    # at the moment the move was dropped
