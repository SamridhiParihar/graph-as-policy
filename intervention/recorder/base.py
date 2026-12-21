"""EpisodeWriter: saves each takeover."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class EpisodeWriter(ABC):
    @abstractmethod
    def begin(self, why: dict[str, Any]) -> None:
        """Start a takeover episode (flushes the ~10 s rolling buffer)."""

    @abstractmethod
    def add(self, sample: dict[str, Any]) -> None:
        """Add one timestamped sample (never blocks the robot)."""

    @abstractmethod
    def end(self, after: dict[str, Any]) -> None:
        """Close the episode: resume node, who chose, result."""
