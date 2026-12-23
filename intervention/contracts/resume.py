"""Where the harness goes on after a human drove."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

# A move = one robot command inside a step, e.g. "go straight to this pose".
NEXT_MOVE = "next_move"       # the human finished the stopped move: go on with the one after it.
                              # A move that had not begun is still to do: plan it from where the arm is
SKIP_MOVE = "skip_move"       # leave the move out, even if it had not begun
SAME_MOVE = "same_move"       # do the stopped move again, planned from where the arm is now
SAME_STEP = "same_step"       # start the whole step again
STEP = "step:"                # + a place in the harness's graph: go on there


@dataclass(frozen=True)
class Choice:
    id: str                   # one of the above
    label: str                # what the human reads
    warning: str = ""         # why this may go wrong

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


BASIC_CHOICES = (
    Choice(NEXT_MOVE, "next move"),
    Choice(SAME_MOVE, "same move again"),
    Choice(SAME_STEP, "same step again"),
)
