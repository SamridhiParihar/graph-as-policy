"""Switch: decides who drives the arm."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any

from intervention.contracts.modes import Mode
from intervention.contracts.resume import Choice, Story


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

    # A step = one unit of harness work that can start again from its beginning.
    def begin_step(self) -> None:
        """The calling thread starts a step, planned for the world as it is now."""

    def end_step(self) -> None:
        """The calling thread is done with its step."""

    def check_step(self) -> None:
        """Raise StepOutdated if a human drove since the calling thread began its step."""

    def set_choices(self, choices: Callable[[], Sequence[Choice]]) -> None:
        """Called at a hand-back after driving: where could the harness go on?"""

    def set_story(self, story: Callable[[], Story]) -> None:
        """Called at a hand-back, if the resume policy wants to know what the harness is doing."""

    def robot_state(self) -> dict[str, Any]:
        """See RobotAdapter.get_state. {} = no robot. Also `object_moved_m`: how far
        the human carried an object before letting it go, 0 = did not."""
        return {}

    @abstractmethod
    def set_mode(self, mode: Mode, reason: str = "") -> None:
        """Change mode (from panel commands); thread-safe."""
