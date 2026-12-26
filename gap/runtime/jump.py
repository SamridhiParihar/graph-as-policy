"""Leave the running node and go on at another one (asked for by an intervention adapter).

A target is ``"<node>"`` for a top-level node, or ``"<subgraph node>.<inner node>"``
to enter a subgraph in the middle. A node in the middle may need outputs of nodes
that are skipped. Those are run first if they only calculate something; if one
of them could move the robot, the target is not possible.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from .workflow import (
    END,
    OBSERVATION_STREAM_INPUT_NAME,
    RESERVED_INPUT_PSEUDOSTATE,
    START,
    NodeDef,
    Ref,
)

_ROBOT_TOOL = re.compile(r"\b(?:robot|sim)\.[a-z]\w*")
_ONLY_LOOKS = re.compile(r"(?:robot|sim)\.(?:get_|check_|solve_ik)")


class JumpTo(BaseException):
    """Ends the running node so the workflow goes on at ``target``.

    Not an ``Exception`` on purpose: ``on_error`` must not route it."""

    def __init__(self, target: str, kept: dict[str, Any] | None = None) -> None:
        super().__init__(target)
        self.top, _, inner = target.partition(".")
        self.inner = inner or None
        self.kept = kept or {}      # outputs that stay valid inside the target's subgraph


def robot_tools(node: NodeDef, workflow_dir: Path) -> set[str]:
    """Names of the ``robot.*`` / ``sim.*`` tools a node uses. For a script: every name in its text."""
    if node.type == "tool":
        return set(_ROBOT_TOOL.findall(node.tool or ""))
    try:
        return set(_ROBOT_TOOL.findall((workflow_dir / (node.script or "")).read_text()))
    except OSError:
        return set()


def only_calculates(node: NodeDef, workflow_dir: Path, tool_registry: Any) -> bool:
    """False if the node could move the robot, or if we cannot tell."""
    if node.streaming or node.type not in ("tool", "script"):
        return False
    if not all(_ONLY_LOOKS.match(t) for t in robot_tools(node, workflow_dir)):
        return False
    if node.type == "tool":
        try:
            return not tool_registry.get(node.tool).metadata.get("requires_ctx")
        except Exception:  # noqa: BLE001 - unknown tool
            return False
    try:
        return "policy" not in (workflow_dir / (node.script or "")).read_text()
    except OSError:
        return False


def _next_nodes(name: str, edges: Iterable[tuple[str, str]], cond_edges: dict[str, Any]) -> list[str]:
    after = [dst for src, dst in edges if src == name]
    if name in cond_edges:
        after += cond_edges[name].mapping.values()
    return [n for n in after if n != END]


def reachable(start: str, edges: Iterable[tuple[str, str]], cond_edges: dict[str, Any]) -> list[str]:
    """``start`` and every node that can come after it, nearest first."""
    found = [start]
    for name in found:
        found += [n for n in dict.fromkeys(_next_nodes(name, edges, cond_edges)) if n not in found]
    return found


def _sources(value: Any) -> set[str]:
    """Nodes whose outputs a value refers to."""
    if isinstance(value, Ref):
        return {value.parts()[0]}
    if isinstance(value, dict):
        value = list(value.values())
    return set().union(*map(_sources, value)) if isinstance(value, list) else set()


def needed_first(
    start: str,
    nodes: dict[str, NodeDef],
    edges: Iterable[tuple[str, str]],
    cond_edges: dict[str, Any],
    outputs: dict[str, Any],
    have: Iterable[str],
    calculates: Callable[[NodeDef], bool],
) -> list[str] | None:
    """Skipped nodes to run before ``start``, in order. None = ``start`` is not possible."""
    later, have, first = set(reachable(start, edges, cond_edges)), set(have), []

    def get(name: str, waiting: tuple[str, ...] = ()) -> bool:
        if name in have or name in first or name == RESERVED_INPUT_PSEUDOSTATE:
            return True
        if name in waiting or name not in nodes or not calculates(nodes[name]):
            return False
        if not all(get(n, (*waiting, name)) for n in sorted(_sources(nodes[name].inputs))):
            return False
        first.append(name)
        return True

    wanted = _sources(outputs).union(*(
        _sources(nodes[n].inputs) for n in later if nodes[n].type != "subgraph"
    ))
    return first if all(get(n) for n in sorted(wanted - later)) else None


def possible_targets(executor: Any) -> list[dict[str, Any]]:
    """Every place the running workflow could go on at, in graph order.

    Each: ``target``, ``node`` (its id in the trace), ``tools`` (robot tools it
    uses), ``end`` (True = finishes the workflow as a success), ``useful`` (False =
    only calculates, and is not the start of its group: such nodes are run
    anyway when they are needed)."""
    wf, folder = executor.workflow, executor.workflow_dir
    top_scope, found = executor._top_scope, []

    def calculates(node: NodeDef) -> bool:
        return only_calculates(node, folder, executor.tool_registry)

    def add(target: str, node_id: str, node: NodeDef, first: bool = True) -> None:
        found.append({"target": target, "node": node_id, "end": node.type == "end",
                      "useful": first or not calculates(node),
                      "tools": sorted(robot_tools(node, folder)) if node.type in ("tool", "script") else []})

    for top in reachable(START, wf.edges, wf.conditional_edges)[1:]:
        node = wf.nodes[top]
        if node.type == "end" and node.status == "success":
            add(top, top, node)
            continue
        if node.type not in ("tool", "script", "subgraph") or node.streaming:
            continue
        later = reachable(top, wf.edges, wf.conditional_edges)
        if needed_first(top, wf.nodes, wf.edges, wf.conditional_edges, {},
                        top_scope.local_outputs, lambda n: False) is None:
            continue
        if not _inputs_come_later(executor, later[1:], later):
            continue
        if node.type != "subgraph":
            add(top, top, node)
            continue
        sg = wf.subgraphs[node.ref]
        try:
            executor._bind_subgraph_inputs(node.ref, sg, node, top_scope)
        except Exception:  # noqa: BLE001 - an input was never made
            continue
        if any(n.streaming or n.type in ("router", "subgraph") for n in sg.nodes.values()):
            add(top, top, node)                     # only as a whole
            continue
        running = executor._open_scopes.get(top)
        have = running.local_outputs if running is not None else {}
        inner = reachable(START, sg.edges, sg.conditional_edges)[1:]
        for name in inner:
            if sg.nodes[name].type in ("tool", "script") and needed_first(
                name, sg.nodes, sg.edges, sg.conditional_edges, sg.outputs, have, calculates,
            ) is not None:
                add(f"{top}.{name}", f"{node.ref}.{name}", sg.nodes[name], name == inner[0])
    return sorted(found, key=lambda place: place["end"])      # in a loop the end is not the farthest node


def _inputs_come_later(executor: Any, tops: list[str], makers: list[str]) -> bool:
    """Will the subgraphs after the target find their inputs, although others were skipped?"""
    wf = executor.workflow
    made = {OBSERVATION_STREAM_INPUT_NAME}.union(*(
        wf.subgraphs[wf.nodes[n].ref].outputs for n in makers if wf.nodes[n].type == "subgraph"
    ))
    return all(
        name in made or name in wf.nodes[n].inputs
        or executor._lookup_cross_subgraph_output(name) is not None
        for n in tops if wf.nodes[n].type == "subgraph"
        for name in wf.subgraphs[wf.nodes[n].ref].inputs
    )
