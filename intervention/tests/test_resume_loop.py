"""After a human drove in a graph with a loop: grocery packing, with its own grasp and transport steps.

It takes one item after the other until none is left, and goes down along a path
that was planned before (``robot.execute_trajectory``)."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from intervention.contracts.channels import CONTINUE, HANDBACK
from intervention.contracts.resume import NEXT_MOVE, SAME_STEP, SKIP_MOVE
from intervention.harness.gap import EMPTY, MAY_DROP
from intervention.resume import POLICIES
from intervention.tests import test_resume
from intervention.tests.test_resume import Rig, make  # noqa: F401
from intervention.tests.test_vlm_resume import FakeAi, start

GRAPH = Path(__file__).parents[2] / "examples" / "grocery_packing" / "packing_graph"
ITEMS = 2
UP, DOWN = "to z=0.20", "path"
GRASP = ["open", UP, UP, DOWN, "close"]
CARRY = ["to z=0.25", "to z=0.35", DOWN, "open", "to z=0.35"]


class LoopRig(Rig):
    def _add_tools(self, tool):
        tool("curobo.plan_directed_linear", lambda **kw: {"success": True, "trajectory": {"waypoints": [[0.0] * 7]}})
        follow = self._move(DOWN)
        tool("robot.execute_trajectory", lambda trajectory: follow(), tags=("sim_step",))


@pytest.fixture
def loop(make, tmp_path, monkeypatch):  # noqa: F811
    graph = tmp_path / "graph"
    (graph / "scripts").mkdir(parents=True)
    (graph / "workflow.json").write_text((GRAPH / "workflow.json").read_text())
    for name in ("grasp_move", "transport_move", "place_release"):
        (graph / "scripts" / f"{name}.py").symlink_to(GRAPH / "scripts" / f"{name}.py")
    # perception needs a model: here there is an item until ITEMS of them were looked for
    (graph / "scripts" / "exterior_view.py").write_text("def run(ctx, cameras):\n    return {'cameras': cameras}\n")
    (graph / "scripts" / "perceive_dino_vlm.py").write_text(
        "def run(ctx, cameras, object_name, object_description=''):\n    return {'cloud': 1, 'mask': 1, 'found': True}\n")
    (tmp_path / "left").write_text(str(ITEMS))
    (graph / "scripts" / "route_next_object.py").write_text(f"""from pathlib import Path
LEFT = Path({str(tmp_path / 'left')!r})
def run(ctx, found, cloud, container_obb=None):
    left = int(LEFT.read_text())
    LEFT.write_text(str(left - 1))
    return {{'route': 'found' if left > 0 else 'none'}}
""")
    monkeypatch.setattr("intervention.tests.test_resume.Rig", LoopRig)
    low = {**test_resume.POSE, "position": {"x": 0.1, "y": 0.2, "z": 0.05}}      # below the hover height
    monkeypatch.setattr(test_resume, "POSE", low)
    monkeypatch.setattr(test_resume, "BOX", {**test_resume.BOX, "center": low["position"]})
    return SimpleNamespace(make=make, left=tmp_path / "left")


def ready(loop, resume="ask", **stop_at):
    rig = loop.make(resume)
    rig.env.held = 0.06
    rig.stop_at = {int(k[1:]): v for k, v in stop_at.items()}
    rig.run()
    return rig


def test_the_loop_runs_without_a_human(loop):
    rig = ready(loop)
    assert rig.done().success, rig.result.error
    assert rig.moves == [*GRASP, *CARRY] * ITEMS


def test_choices_in_the_second_round(loop):
    """Carrying the second item. One place per step, no matter how often the loop went round."""
    rig = ready(loop, _16="during")
    rig.take_over()
    rig.send(HANDBACK)
    choices = rig.choices()
    assert list(choices)[3:] == ["perceive_next", "grasp.open", "grasp.goto_grasp", "grasp.close",
                                 "transport.transport_move", "done"]       # release needs what it makes
    assert choices["perceive_next"] == choices["grasp.open"] == MAY_DROP and choices["transport.transport_move"] == ""
    assert rig.send(CONTINUE, NEXT_MOVE)["ok"]
    assert rig.done().success, rig.result.error
    assert rig.moves == [*GRASP, *CARRY] * 2


def test_the_human_packed_the_item(loop):
    """Looks for the next item: the one in the basket is not grasped again."""
    rig = ready(loop, _6="during")
    rig.take_over(gripper=1.0)
    rig.send(HANDBACK)
    choices = rig.choices()
    assert choices["perceive_next"] == "" and choices["transport.transport_move"] == EMPTY
    rig.send(CONTINUE, "step:perceive_next")
    assert rig.done().success, rig.result.error
    assert rig.moves == [*GRASP, CARRY[0], *GRASP, *CARRY]


def test_back_to_the_grasp_of_this_round(loop):
    rig = ready(loop, _16="during")
    rig.take_over(gripper=1.0)
    rig.send(HANDBACK)
    rig.send(CONTINUE, "step:grasp.goto_grasp")
    assert rig.done().success, rig.result.error
    assert rig.moves == [*GRASP, *CARRY, *GRASP, CARRY[0], *GRASP[1:], *CARRY]
    assert loop.left.read_text() == "-1"                   # looked 3 times: two items, then none


@pytest.mark.parametrize("when, skip", [("during", NEXT_MOVE), ("before", SKIP_MOVE)])
def test_an_old_path_is_never_followed_again(loop, when, skip):
    """It begins where the arm was before the human drove."""
    rig = ready(loop, _4=when)
    rig.take_over()
    rig.send(HANDBACK)
    choices = rig.switch.state()["choices"]
    assert [c["id"] for c in choices[:2]] == [skip, SAME_STEP]
    assert choices[0]["label"] == "skip 'follow the planned path' (I already did it)"
    rig.send(CONTINUE, SAME_STEP)
    assert rig.done().success, rig.result.error
    assert rig.moves == [*GRASP[:4], *GRASP[1:], *CARRY, *GRASP, *CARRY]


def test_skip_an_old_path(loop):
    rig = ready(loop, _4="before")
    rig.take_over()
    rig.send(HANDBACK)
    rig.send(CONTINUE, SKIP_MOVE)
    assert rig.done().success, rig.result.error
    assert rig.moves == [*GRASP, *CARRY] * 2


def test_the_ai_is_told_about_the_loop(loop):
    ai = FakeAi("perceive_next")
    rig = start(loop.make, ai, automatic=True, stop_at={6: "during"})
    rig.take_over(gripper=1.0)
    rig.send(HANDBACK)
    assert rig.done().success, rig.result.error
    prompt = ai.prompts[0]
    assert "if 'placed' then perceive_next" in prompt and "looping until only the basket remains" in prompt
    assert rig.switch.continued[0]["who"] == "vlm" and rig.moves == [*GRASP, CARRY[0], *GRASP, *CARRY]


def test_policies_with_an_old_path(loop):
    assert "next" in POLICIES
    rig = ready(loop, "next", _4="before")                 # cannot go on with it: asks
    rig.take_over()
    rig.send(HANDBACK)
    assert rig.switch.state()["choices"][0]["id"] == SKIP_MOVE
    rig.send(CONTINUE, SAME_STEP)
    assert rig.done().success, rig.result.error
