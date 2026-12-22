"""Move: one moment of human driving, the same for every teleop device."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


def _unit(value: Any) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("not a finite number")
    return max(-1.0, min(1.0, value))


@dataclass(frozen=True)
class Move:
    """Directions are as the human sees them in the robot's first camera.

    Each number is a share of the robot's top driving speed, -1..1. The robot
    decides what that top speed is."""

    right: float = 0.0
    away: float = 0.0               # away from the viewer, level with the ground
    up: float = 0.0
    turn: float = 0.0               # turn the hand, + = counter-clockwise from above
    drive: bool = False             # "I am holding a drive key": without it the arm holds still
    gripper: float | None = None    # 0 = close, 1 = open, None = leave it

    @property
    def moving(self) -> bool:
        return self.drive and any((self.right, self.away, self.up, self.turn))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Move":
        """Checks and clips everything: the data may come from outside. ValueError / TypeError if bad."""
        gripper = data.get("gripper")
        return cls(**{k: _unit(data.get(k, 0.0)) for k in ("right", "away", "up", "turn")},
                   drive=data.get("drive") is True,
                   gripper=None if gripper is None else max(0.0, _unit(gripper)))
