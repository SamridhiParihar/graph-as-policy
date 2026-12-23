"""ResumePolicy: where to continue after hand-back."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from intervention.contracts.resume import Choice


class ResumePolicy(ABC):
    name: str                 # who chose, for the log

    @abstractmethod
    def choose(self, choices: Sequence[Choice]) -> Choice | None:
        """Pick one of the possible choices. None = ask the human.

        The arm is held still meanwhile. A choice with a warning is not
        followed blindly: the human is asked then too."""
