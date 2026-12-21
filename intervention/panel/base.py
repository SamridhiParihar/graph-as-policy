"""ControlPanel: buttons + status line."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class ControlPanel(ABC):
    @abstractmethod
    def send(self, command: str) -> bool:
        """PAUSE/TAKEOVER/HANDBACK/RESUME/ABORT; True only if ACKed."""

    @abstractmethod
    def show(self, status: dict[str, Any]) -> None:
        """Show mode, current node, failures."""
