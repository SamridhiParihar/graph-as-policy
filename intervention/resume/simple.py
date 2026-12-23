"""The three simple rules: next move, restart the step, ask the human."""
from __future__ import annotations

from collections.abc import Sequence

from intervention.contracts.resume import NEXT_MOVE, SAME_STEP, Choice
from intervention.resume.base import ResumePolicy


class _Always(ResumePolicy):
    choice_id: str

    def choose(self, choices: Sequence[Choice]) -> Choice | None:
        return next((c for c in choices if c.id == self.choice_id), None)


class NextMove(_Always):
    """The human finished the stopped move, so go on with the one after it."""
    name, choice_id = "next", NEXT_MOVE


class RestartStep(_Always):
    """Start the step again, planned for the new scene."""
    name, choice_id = "restart", SAME_STEP


class AskHuman(ResumePolicy):
    """Show the human every possible place to go on."""
    name = "ask"

    def choose(self, choices: Sequence[Choice]) -> Choice | None:
        return None


POLICIES = {p.name: p for p in (NextMove, RestartStep, AskHuman)}
DEFAULT_POLICY = AskHuman.name
