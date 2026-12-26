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
from intervention.contracts.resume import NEXT_MOVE, SAME_MOVE, SAME_STEP, SKIP_MOVE, STEP, Choice, Story
from intervention.harness.base import HarnessAdapter
from intervention.harness.moves import GRIPPER_MOVES, MoveTools
from intervention.harness.places import uses_old_places
from intervention.harness.vlm_client import TOOL, VlmClient
from intervention.harness.words import steps_in_words
from intervention.switch.base import Switch

OPEN, CLOSE = GRIPPER_MOVES
MAY_DROP = "the gripper is holding something and may drop it"
EMPTY = "the gripper is holding nothing, but it should by now"
MOVED = "you put the object somewhere else, and this goes to its old place without looking again"


class GaPAdapter(HarnessAdapter):
    def __init__(self, bus: Bus, switch: Switch | None = None) -> None:
        self._bus = bus
        self._switch = switch
        self._mk = MessageMaker("gap")
        self._executor: Any = None
        self._moves: MoveTools | None = None
        self._node = ""
        self.uses_vlm = False                  # set before the run: starts the AI helper with it
        self._vlm: VlmClient | None = None
        self._done: list[str] = []             # nodes finished so far
        if switch is not None:
            switch.set_choices(self.choices)
            switch.set_story(self.story)

    def run_started(self, executor: Any) -> None:
        if self._switch is not None:
            self._executor = executor
            if self.uses_vlm and executor.skill_registry is not None:
                self._vlm = VlmClient(executor.skill_registry)
                self._vlm.prepare()
            self._moves = executor.tool_registry = MoveTools(executor.tool_registry, self._switch)

    def node_started(self, node_id: str) -> None:
        self._node = node_id
        if self._switch is not None:
            self._switch.begin_step()
        self._bus.publish(STATUS, self._mk.make(STATUS, NODE_STARTED, {"node_id": node_id}))

    def node_finished(self, node_id: str, success: bool, error: str | None) -> None:
        if self._switch is not None:
            self._switch.end_step()
        if success:
            self._done.append(node_id)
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

    # ---- for a resume policy that asks an AI -------------------------------------
    def story(self) -> Story:
        if self._executor is None:
            return Story()
        workflow = self._executor.workflow
        move = self._moves.current() if self._moves is not None else None
        stopped_at = self._node
        if move is not None:
            stopped_at += f", at the move '{move[0]}', which " + ("had begun" if move[1] else "had not begun")
        return Story(task=str(workflow.meta.get("description") or workflow.meta.get("name") or ""),
                     steps=steps_in_words(workflow), done=tuple(self._done), stopped_at=stopped_at)

    def ask_vlm(self, prompt: str, images: list[Any]) -> str:
        """GaP's own vision AI, with the model and key the graph uses too."""
        if self._vlm is not None:
            return self._vlm.ask(prompt, images)
        if self._executor is None or TOOL not in self._executor.tool_registry:
            raise RuntimeError(f"GaP's tool {TOOL} was not found")
        return self._executor.tool_registry.invoke(TOOL, prompt=prompt, images=images)["text"]

    def close(self) -> None:
        if self._vlm is not None:
            self._vlm.close()

    # ---- where can the run go on? ----------------------------------------------
    def choices(self) -> list[Choice]:
        """Called while GaP waits at the gate."""
        from gap.runtime.jump import possible_targets

        places = possible_targets(self._executor) if self._executor is not None else []
        here = next((i for i, p in enumerate(places) if p["node"] == self._node), None)
        state = self._switch.robot_state()
        holding, moved = state.get("holding"), bool(state.get("object_moved_m"))
        old = [not p["end"] and uses_old_places(self._executor, p["target"]) for p in places]
        move = self._moves.current() if self._moves is not None else None

        skip = redo = ""                                 # warnings for going on inside this step
        if here is not None and not set(GRIPPER_MOVES) & set(places[here]["tools"]):
            redo = _warning(places, here, holding)
            skip = EMPTY if redo == EMPTY else ""
        old_here = here is not None and old[here]
        if moved and old_here:
            skip, redo = skip or MOVED, redo or MOVED
        name = f"'{move[0]}'" if move else "this move"
        if move and not move[1]:
            inside = [Choice(SKIP_MOVE, f"skip {name} (I already did it)", skip, old_here),
                      Choice(NEXT_MOVE, f"do {name} now", redo, old_here)]
        else:
            inside = [Choice(NEXT_MOVE, f"skip {name} (I already did it)", skip, old_here),
                      Choice(SAME_MOVE, f"repeat {name}", redo, old_here)]
        if self._moves is not None and not self._moves.can_do_again():
            inside = inside[:1]                          # only skipping it makes sense
        return [
            *inside,
            Choice(SAME_STEP, f"same step again ({self._node})",
                   "" if here is None else _warning(places, here, holding, moved and old_here), old_here),
            *(Choice(STEP + p["target"], "the task is done" if p["end"]
                     else f"start over ({p['node']})" if i == 0 else p["node"],
                     "" if p["end"] else _warning(places, i, holding, moved and old[i]), old[i])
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


def _warning(places: list[dict[str, Any]], i: int, holding: bool | None,
             wrong_place: bool = False) -> str:
    should = _holds_before(places, i)
    if holding is None or should is None or holding == should:
        return MOVED if wrong_place else ""
    return MAY_DROP if holding else EMPTY
