"""A GaP graph in words, for an AI that has to understand what the graph does."""
from __future__ import annotations

from typing import Any

from gap.runtime.jump import reachable
from gap.runtime.workflow import END, START

MAX_TEXT = 80                 # characters of one input


def _node_in_words(name: str, node: Any) -> str:
    what = node.tool or node.script or node.type
    texts = [f"{key}={value[:MAX_TEXT]!r}" for key, value in node.inputs.items() if isinstance(value, str)]
    return f"{name} ({', '.join([str(what), *texts])})"


def steps_in_words(workflow: Any) -> str:
    """One line per top-level node, nearest first, with its inner steps and where it leads."""
    lines = []
    for top in reachable(START, workflow.edges, workflow.conditional_edges)[1:]:
        node = workflow.nodes[top]
        if node.type == "end":
            lines.append(f"- {top}: the end ({node.status})")
            continue
        if node.type == "subgraph":
            sg = workflow.subgraphs[node.ref]
            inner = reachable(START, sg.edges, sg.conditional_edges)[1:]
            steps = " -> ".join(_node_in_words(f"{node.ref}.{n}", sg.nodes[n]) for n in inner
                                if sg.nodes[n].type not in ("noop", "end"))
            line = f"- {top}: {steps}"
        else:
            line = f"- {_node_in_words(top, node)}"
        ways = [f"then {dst}" for src, dst in workflow.edges if src == top and dst != END]
        if top in workflow.conditional_edges:
            ways += [f"if '{exit_}' then {dst}" for exit_, dst in workflow.conditional_edges[top].mapping.items()]
        lines.append(line + (f". Afterwards: {', '.join(ways)}" if ways else ""))
    return "\n".join(lines)
