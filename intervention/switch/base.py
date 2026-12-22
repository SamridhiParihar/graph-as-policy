"""Switch: decides who drives the arm."""
from __future__ import annotations

from abc import ABC, abstractmethod

from intervention.contracts.modes import Mode


class Switch(ABC):
    @property
    @abstractmethod
    def mode(self) -> Mode:
        """Current mode (cheap read; checked on every harness move)."""

    @abstractmethod
    def wait_until_auto(self, owns_robot: bool = False) -> None:
        """Block the calling harness thread until mode is AUTO.
        owns_robot: it is in the middle of a move, so no other thread can
        reach the robot until this one continues."""

    @abstractmethod
    def set_mode(self, mode: Mode, reason: str = "") -> None:
        """Change mode (from panel commands); thread-safe."""
