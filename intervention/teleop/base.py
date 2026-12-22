"""Teleop devices: human input -> standard Move."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from intervention.contracts.move import Move


class TeleopDevice(ABC):
    @abstractmethod
    def read_move(self) -> Move | None:
        """Latest Move; None if nothing new."""


class GamepadSource(ABC):
    @abstractmethod
    def read(self) -> dict[str, Any]:
        """Raw stick + button values (scripted file / phone / hardware)."""
