"""Teleop devices: human input -> standard Move."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class TeleopDevice(ABC):
    @abstractmethod
    def read_move(self) -> dict[str, Any] | None:
        """Latest Move: {dpos, drot, gripper, deadman}; None if nothing new."""


class GamepadSource(ABC):
    @abstractmethod
    def read(self) -> dict[str, Any]:
        """Raw stick + button values (scripted file / phone / hardware)."""
