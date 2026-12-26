"""EpisodeWriter: how a takeover is stored. The Recorder decides what belongs to one."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BEFORE, DURING, AFTER = "before", "during", "after"


@dataclass
class Episode:
    """One takeover. A step is one dict, see ``RobotAdapter.watch_steps``."""
    number: int                        # 1 = the first takeover of the run
    drove: float                       # time.time() when the human first moved the arm
    before: list[dict[str, Any]] = field(default_factory=list)      # steps of the harness
    during: list[dict[str, Any]] = field(default_factory=list)      # held or driven; `picture` = number of the newest one
    after: list[dict[str, Any]] = field(default_factory=list)       # steps of the harness again
    info: dict[str, Any] = field(default_factory=dict)              # everything that is not a step
    questions: list[dict[str, Any]] = field(default_factory=list)   # what an AI was asked, with pictures


    @property
    def steps(self) -> list[dict[str, Any]]:
        """All of them in order, as copies that also know their `phase`. `picture` = -1: none yet."""
        return [{"picture": -1, **step, "phase": phase}
                for phase, part in ((BEFORE, self.before), (DURING, self.during), (AFTER, self.after))
                for step in list(part)]


class EpisodeWriter(ABC):
    """Every call comes from the Recorder's own thread, so it may take its time."""

    @abstractmethod
    def open(self, episode: Episode) -> Path:
        """A new takeover. Returns the place where it will be."""

    @abstractmethod
    def add_picture(self, episode: Episode, images: dict[str, Any]) -> None:
        """The next moment of the human driving, {camera name: RGB array, top row first}."""

    @abstractmethod
    def save(self, episode: Episode, final: bool) -> None:
        """Store what is known so far. Called when the harness goes on, so that a crash
        later loses little (must be quick), and again at the end of the run (final)."""
