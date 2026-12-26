"""Would GaP reach for an object where it was before the human drove?

GaP measures where objects are in one group of steps and grasps in a later one.
Going on in between uses the old measurement.
"""
from __future__ import annotations

from typing import Any

from gap.runtime.jump import reachable, robot_tools
from gap.runtime.workflow import START

CLOSE = "robot.close_gripper"


def uses_old_places(executor: Any, target: str) -> bool:
    """True if the next grasp after `target` needs something that is not measured again before it."""
    wf, folder = executor.workflow, executor.workflow_dir
    start, _, inner = target.partition(".")

    def closes(top: str) -> bool:
        node = wf.nodes[top]
        if node.type != "subgraph":
            return False
        sg = wf.subgraphs[node.ref]
        first = inner if top == start and inner else START
        return any(CLOSE in robot_tools(sg.nodes[n], folder)
                   for n in reachable(first, sg.edges, sg.conditional_edges) if n in sg.nodes)

    path = reachable(start, wf.edges, wf.conditional_edges)
    grasp = next((top for top in path if closes(top)), None)
    if grasp is None:
        return False
    before = [top for top in path[:path.index(grasp)] if wf.nodes[top].type == "subgraph"]
    if start in before and inner and start in executor._open_scopes:
        sg = wf.subgraphs[wf.nodes[start].ref]
        if inner != reachable(START, sg.edges, sg.conditional_edges)[1]:
            before.remove(start)                       # entered in the middle: keeps what it saw
    new = set().union(*(wf.subgraphs[wf.nodes[top].ref].outputs for top in before))
    measured = set().union(*(sg.outputs for sg in wf.subgraphs.values()))
    return any(name in measured and name not in new for name in wf.subgraphs[wf.nodes[grasp].ref].inputs)
