"""LiveView: shows the robot's cameras to the human while a run is going.

It may only READ pictures the robot already made (``RobotAdapter.get_images``).
It must never draw one or step the simulator: that belongs to the harness's
thread.
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class LiveView(ABC):
    @property
    @abstractmethod
    def address(self) -> str:
        """Where the human can watch, e.g. a web address."""

    @abstractmethod
    def close(self) -> None:
        """Stop showing pictures."""
