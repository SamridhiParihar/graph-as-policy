"""Where the harness goes on after a human drove."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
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
    old_places: bool = False  # it reaches for an object where that was before the human drove

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Suggestion:
    """What a policy that needs time to think came up with."""
    choice: str               # the id of a Choice, "" = no suggestion
    reason: str               # why, or why there is none


@dataclass(frozen=True)
class Story:
    """What the harness knows about its work, in words."""
    task: str = ""
    steps: str = ""           # all steps in order, and where they can lead
    done: tuple[str, ...] = ()        # steps finished so far, oldest first
    stopped_at: str = ""      # the step (and move) the human stopped


@dataclass(frozen=True)
class Scene:
    """The robot and what its cameras see at one moment."""
    images: dict[str, Any] = field(default_factory=dict)       # see RobotAdapter.get_images
    state: dict[str, Any] = field(default_factory=dict)        # see RobotAdapter.get_state


@dataclass(frozen=True)
class Situation:
    story: Story
    before: Scene             # just before the human drove
    now: Scene                # after the hand-back


BASIC_CHOICES = (
    Choice(NEXT_MOVE, "next move"),
    Choice(SAME_MOVE, "same move again"),
    Choice(SAME_STEP, "same step again"),
)
