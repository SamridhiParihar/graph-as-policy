"""ResumePolicy: where to continue after hand-back."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from intervention.contracts.resume import Choice, Situation, Suggestion


class ResumePolicy(ABC):
    name: str                 # who chose, for the log
    thinks = False            # True = it needs time: `suggest` is used, not `choose`
    automatic = False         # with `thinks`: go on with the suggestion without asking the human

    @abstractmethod
    def choose(self, choices: Sequence[Choice]) -> Choice | None:
        """Pick one of the possible choices. None = ask the human.

        The arm is held still meanwhile. A choice with a warning is not
        followed blindly: the human is asked then too."""

    def suggest(self, choices: Sequence[Choice], situation: Situation) -> Suggestion:
        """Like `choose`, but may take seconds. Runs in its own thread while the
        human already sees the choices. An answer that comes too late is ignored."""
        raise NotImplementedError
