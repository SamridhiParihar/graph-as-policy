"""GaPAdapter: GaP's executor reports its nodes here -> Bus "status" channel.

Plug-in: ``gap.runtime.execute.execute(graph, conn, intervention=GaPAdapter(bus, switch))``

Each node is one step for the Switch. GaP calls these in the thread that runs the node.
Without a switch it only reports. After a hand-back it carries out the choice:
the next move or the same move (``moves.py``), the same node, or another node
(GaP's ``jump_target``).
"""
from __future__ import annotations

from typing import Any

from intervention.bus.base import Bus
from intervention.contracts.channels import NODE_FINISHED, NODE_RESTARTED, NODE_STARTED, STATUS
from intervention.contracts.messages import MessageMaker
from intervention.contracts.restart import StepOutdated
from intervention.contracts.resume import NEXT_MOVE, SAME_MOVE, SAME_STEP, SKIP_MOVE, STEP, Choice
from intervention.harness.base import HarnessAdapter
from intervention.harness.moves import GRIPPER_MOVES, MoveTools
from intervention.switch.base import Switch

OPEN, CLOSE = GRIPPER_MOVES
MAY_DROP = "the gripper is holding something and may drop it"
EMPTY = "the gripper is holding nothing, but it should by now"


class GaPAdapter(HarnessAdapter):
    def __init__(self, bus: Bus, switch: Switch | None = None) -> None:
        self._bus = bus
        self._switch = switch
        self._mk = MessageMaker("gap")
        self._executor: Any = None
        self._moves: MoveTools | None = None
        self._node = ""
        if switch is not None:
            switch.set_choices(self.choices)

    def run_started(self, executor: Any) -> None:
        if self._switch is not None:
            self._executor = executor
            self._moves = executor.tool_registry = MoveTools(executor.tool_registry, self._switch)

    def node_started(self, node_id: str) -> None:
        self._node = node_id
        if self._switch is not None:
            self._switch.begin_step()
        self._bus.publish(STATUS, self._mk.make(STATUS, NODE_STARTED, {"node_id": node_id}))

    def node_finished(self, node_id: str, success: bool, error: str | None) -> None:
        if self._switch is not None:
            self._switch.end_step()
        self._bus.publish(STATUS, self._mk.make(STATUS, NODE_FINISHED,
                          {"node_id": node_id, "success": success, "error": error}))

    def jump_target(self, node_id: str, stopped_by: BaseException) -> str | None:
        """Another node to go on at, or None."""
        if isinstance(stopped_by, StepOutdated) and stopped_by.choice.startswith(STEP):
            return stopped_by.choice.removeprefix(STEP)
        return None

    def wants_restart(self, node_id: str, stopped_by: BaseException) -> bool:
        if not isinstance(stopped_by, StepOutdated):
            return False
        self._bus.publish(STATUS, self._mk.make(STATUS, NODE_RESTARTED, {"node_id": node_id}))
        return True

    # ---- where can the run go on? ----------------------------------------------
    def choices(self) -> list[Choice]:
        """Called while GaP waits at the gate."""
        from gap.runtime.jump import possible_targets

        places = possible_targets(self._executor) if self._executor is not None else []
        here = next((i for i, p in enumerate(places) if p["node"] == self._node), None)
        holding = self._switch.robot_state().get("holding")
        move = self._moves.current() if self._moves is not None else None

        skip = redo = ""                                 # warnings for going on inside this step
        if here is not None and not set(GRIPPER_MOVES) & set(places[here]["tools"]):
            redo = _warning(places, here, holding)
            skip = EMPTY if redo == EMPTY else ""
        name = f"'{move[0]}'" if move else "this move"
        if move and not move[1]:
            inside = [Choice(SKIP_MOVE, f"skip {name} (I already did it)", skip),
                      Choice(NEXT_MOVE, f"do {name} now", redo)]
        else:
            inside = [Choice(NEXT_MOVE, f"skip {name} (I already did it)", skip),
                      Choice(SAME_MOVE, f"repeat {name}", redo)]
        return [
            *inside,
            Choice(SAME_STEP, f"same step again ({self._node})",
                   "" if here is None else _warning(places, here, holding)),
            *(Choice(STEP + p["target"], "the task is done" if p["end"]
                     else f"start over ({p['node']})" if i == 0 else p["node"],
                     "" if p["end"] else _warning(places, i, holding))
              for i, p in enumerate(places) if p["useful"]),
        ]


def _holds_before(places: list[dict[str, Any]], i: int) -> bool | None:
    """Should the gripper hold something when place `i` begins? None = cannot tell.

    The last step before it that uses the gripper decides."""
    for place in reversed(places[:i]):
        opens, closes = OPEN in place["tools"], CLOSE in place["tools"]
        if opens or closes:
            return None if opens and closes else closes
    return False


def _warning(places: list[dict[str, Any]], i: int, holding: bool | None) -> str:
    should = _holds_before(places, i)
    if holding is None or should is None or holding == should:
        return ""
    return MAY_DROP if holding else EMPTY
