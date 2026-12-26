"""MoveTools: GaP's tools, where a move dropped by a human can be skipped or done again.

Every robot command of a step goes through ``invoke``, also those inside a
script. So a script can go on in the middle, which no jump in the graph can do.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any

from intervention.contracts.restart import StepOutdated
from intervention.contracts.resume import NEXT_MOVE, SAME_MOVE, SKIP_MOVE
from intervention.switch.base import Switch

GRIPPER_MOVES = ("robot.open_gripper", "robot.close_gripper")

SIDEWAYS_M = 0.03             # a shorter way sideways is not worth a word


@dataclass(frozen=True)
class RunningMove:
    name: str
    goal: dict[str, Any] | None            # where the hand goes, if the move has one pose
    start: dict[str, Any] | None           # where the hand was
    began_at: Any                          # sim step
    old_path: bool = False                 # follows a path that was planned before this move began

    def describe(self) -> str:
        """In words, as the tool's name does not tell which of several moves this is."""
        if self.name in GRIPPER_MOVES:
            return self.name.removeprefix("robot.").replace("_", " the ")
        if self.old_path:
            return "follow the planned path"
        if self.goal is None:
            return self.name.removeprefix("robot.").replace("_", " ")
        text = f"go to height {self.goal['z']:.2f} m"
        if self.start is not None:
            way = math.hypot(self.goal["x"] - self.start["x"], self.goal["y"] - self.start["y"])
            if way > SIDEWAYS_M:
                text = f"go {way * 100:.0f} cm sideways, to height {self.goal['z']:.2f} m"
        return text


class MoveTools:
    """Stands in for GaP's tool registry; everything but ``invoke`` is passed on."""

    def __init__(self, tools: Any, switch: Switch) -> None:
        self._tools = tools
        self._switch = switch
        self._running: dict[int, RunningMove] = {}         # thread -> its move

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tools, name)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def current(self) -> tuple[str, bool] | None:
        """(the move going on now in words, has the arm moved for it yet?)"""
        running = list(self._running.values())
        if not running:
            return None
        return running[-1].describe(), self._switch.robot_state().get("sim_step") != running[-1].began_at

    def can_do_again(self) -> bool:
        """False: the move only fits the place where the arm was when its path was planned."""
        return not any(move.old_path for move in self._running.values())

    def _begin(self, name: str, kwargs: dict[str, Any], began: Any) -> RunningMove:
        goal = start = None
        try:
            goal = {k: float(kwargs["pose"]["position"][k]) for k in "xyz"}
            start = self._tools.invoke("robot.get_ee_pose")["pose"]["position"]
        except Exception:  # noqa: BLE001 - only for the words on the screen
            pass
        return RunningMove(name, goal, start, began, old_path="trajectory" in kwargs)

    def invoke(self, name: str, ctx: Any | None = None, **kwargs: Any) -> Any:
        if not name.startswith("robot."):
            return self._tools.invoke(name, ctx=ctx, **kwargs)
        me, moves = threading.get_ident(), "sim_step" in self._tools.get(name).tags
        while True:
            began = self._switch.robot_state().get("sim_step") if moves else None
            if moves:
                self._running[me] = self._begin(name, kwargs, began)
            try:
                return self._tools.invoke(name, ctx=ctx, **kwargs)
            except StepOutdated as stop:
                if stop.choice not in (NEXT_MOVE, SAME_MOVE, SKIP_MOVE):
                    raise
                self._switch.begin_step()              # the rest of the step is planned from now on
                begun = stop.robot_state.get("sim_step") != began
                if moves and (stop.choice == SKIP_MOVE or stop.choice == NEXT_MOVE and begun):
                    return self._result_of(name)       # the human did this move, or the rest of it
                # otherwise the arm had not begun it, or it must be done again
                if "trajectory" in kwargs:
                    raise                             # the whole step again: that plans a new path
            finally:
                self._running.pop(me, None)

    def _result_of(self, name: str) -> Any:
        """What a finished move would have returned."""
        return self._tools.invoke("robot.get_gripper") if name in GRIPPER_MOVES else None
