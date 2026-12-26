"""After a human drove: next move, restart, or ask, with the quickstart graph's own steps and a fake arm."""
import json
import os
import pty
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from gap_core.tools import ToolRegistry

from gap.runtime.execute import execute
from intervention.bus import make_bus
from intervention.contracts import Choice, Mode
from intervention.contracts.channels import CONTINUE, CONTROL, HANDBACK, MOVE, PAUSE, RESUME, TAKEOVER, TELEOP
from intervention.contracts.messages import MessageMaker
from intervention.contracts.move import Move
from intervention.contracts.resume import NEXT_MOVE, SAME_MOVE, SAME_STEP, SKIP_MOVE
from intervention.harness import GaPAdapter
from intervention.harness.gap import EMPTY, MAY_DROP
from intervention.harness.moves import RunningMove
from intervention.panel import TerminalPanel
from intervention.resume import DEFAULT_POLICY, POLICIES
from intervention.robot import HoldProbe, LiberoRobotAdapter
from intervention.run import Takeover, _outcome, parse_args
from intervention.switch import SimpleSwitch
from intervention.teleop import SwitchLink, WebTeleop
from intervention.tests.test_bus import free_port
from intervention.tests.test_stop_in_move import _wait
from intervention.tests.test_takeover import DriveEnv
from intervention.tests.test_terminal_panel import _screen_until

GRAPH = Path(__file__).parents[2] / "examples" / "libero_quickstart" / "graph"
POSE = {"position": {"x": 0.1, "y": 0.2, "z": 0.3}, "rotation": {"w": 0.0, "x": 1.0, "y": 0.0, "z": 0.0}}
BOX = {"center": POSE["position"], "extent": {"x": 0.03, "y": 0.03, "z": 0.05}, "rotation": POSE["rotation"]}


class HandEnv(DriveEnv):
    """Also has fingers: `held` = how far apart something keeps them."""

    def __init__(self):
        super().__init__()
        self.held = 0.0
        step = self.handle.step

        def with_fingers(action):
            obs, *rest = step(action)
            gap = 0.08 if self._gripper_fraction > 0.5 else self.held
            return ({**obs, "robot0_gripper_qpos": [gap / 2, -gap / 2]}, *rest)
        self.handle.step = with_fingers


class Rig:
    """Runs the quickstart graph in a thread. `moves` = every robot command it began, in order."""

    def __init__(self, bus, resume, graph=GRAPH):
        self.bus, self.env, self.graph = bus, HandEnv(), graph
        self.switch = SimpleSwitch(bus, hold_hz=200, resume=POLICIES[resume]())
        self.robot = LiberoRobotAdapter(self.env, self.switch)
        self.probe = HoldProbe(self.robot)
        self.switch.attach_robot(self.probe)
        self.adapter = GaPAdapter(bus, self.switch)
        self.mk = MessageMaker("test")
        self.moves, self.looks = [], []
        self.stop_at = {}                  # {how many moves have begun: "before" / "during"}
        self.stopped = threading.Event()
        self.result = None

    def _move(self, name):
        def move(**kwargs):
            self.moves.append(name if name != "to" else f"to z={kwargs['pose']['position']['z']:.2f}")
            when = self.stop_at.pop(len(self.moves), None)
            if when == "before":
                self._pause()
            self.robot._step_once()        # the first bit of the move
            if when == "during":
                self._pause()
            if name in ("open", "close"):
                self.robot._set_gripper(float(name == "open"))
            self.robot._step_once()
            return {"position": 1.0} if name in ("open", "close") else None
        return move

    def _pause(self):
        self.switch.set_mode(Mode.PAUSED)
        self.stopped.set()

    def run(self):
        reg = ToolRegistry()
        def tool(name, fn, **kw):
            reg.register_callable(name, fn, summary=name, **kw)

        for name, short in (("robot.go_to_pose_cartesian", "to"), ("robot.open_gripper", "open"),
                            ("robot.close_gripper", "close"), ("robot.go_home", "home")):
            inner = self._move(short)
            fn = {"to": lambda pose, f=inner: f(pose=pose)}.get(short, lambda settle_steps=0, f=inner: f())
            tool(name, fn, tags=("sim_step",))
        tool("robot.get_gripper", lambda: {"position": self.env._gripper_fraction})
        tool("robot.get_ee_pose", lambda: {"pose": POSE})
        tool("robot.get_observation", lambda: self.looks.append(1) or {"cameras": [], "arms": [{"ee_pose": POSE, "joint_state": {}}]})
        tool("geometry.filter_and_compute_obb", lambda points: {"obb": BOX})
        tool("geometry.top_down_grasp_candidates", lambda obb, z_offset=0.0: {"candidates": {"poses": [POSE]}})
        self._add_tools(tool)
        self.thread = threading.Thread(target=lambda: setattr(self, "result", execute(
            self.graph, SimpleNamespace(tool_registry=reg), checkpoints="off",
            trace_dir=self.trace, intervention=self.adapter)), daemon=True)
        self.thread.start()

    def _add_tools(self, tool):
        """For graphs that need more."""

    def send(self, command, choice=None):
        return self.bus.request(CONTROL, self.mk.make(CONTROL, command, {"choice": choice}), 2.0).data

    def take_over(self, **move):
        assert self.stopped.wait(5.0), self.result
        self.stopped.clear()
        assert self.send(TAKEOVER)["ok"]
        _wait(lambda: self.switch.ready)
        ticks, end = self.switch.drive_ticks, time.time() + 0.15
        while time.time() < end or self.switch.drive_ticks == ticks:
            data = {**Move(drive=True, up=1.0, **move).to_dict(), "clock": time.monotonic()}
            self.bus.publish(TELEOP, self.mk.make(TELEOP, MOVE, data))
            time.sleep(0.02)
            assert time.time() < end + 2
        time.sleep(0.02)

    def done(self):
        self.thread.join(5.0)
        assert not self.thread.is_alive()
        return self.result

    def choices(self):
        return {c["id"].removeprefix("step:"): c["warning"] for c in self.switch.state()["choices"]}

    def close(self):
        self.switch.close()
        self.bus.close()


@pytest.fixture(params=["inproc", "zmq"])
def make(request, tmp_path, monkeypatch):
    # only the fake tools below: never check against, or start, the skills installed on this machine
    monkeypatch.setattr("gap.skills.resolve_registries", lambda *a, **k: [])
    rigs = []

    def _make(resume, **kw):
        if request.param == "zmq":
            pytest.importorskip("zmq")
            bus = make_bus("zmq", host=True, port=free_port())
        else:
            bus = make_bus("inproc")
        # the graph's perception needs a model: here it just finds something
        graph = tmp_path / "graph"
        if not graph.exists():
            wf = json.loads((GRAPH / "workflow.json").read_text())
            (graph / "scripts").mkdir(parents=True)
            for part in ("grasp", "transport"):
                (graph / "scripts" / part).symlink_to(GRAPH / "scripts" / part)
            for part in ("target", "container"):
                (graph / "scripts" / part).mkdir()
                (graph / "scripts" / part / "perceive_dino_vlm.py").write_text(
                    "def run(ctx, cameras, object_name):\n    return {'cloud': 1, 'mask': 1}\n")
            (graph / "workflow.json").write_text(json.dumps(wf))
        rig = Rig(bus, resume, graph)
        rig.trace = tmp_path / "trace"
        rigs.append(rig)
        return rig
    yield _make
    for rig in rigs:
        rig.close()


# open, to (above the can), to (down), close, to (lift), to (sideways), to (down), open, home
PLAIN = ["open", "to z=0.50", "to z=0.30", "close", "to z=0.35", "to z=0.35", "to z=0.40", "open", "home"]


def test_the_graph_runs_without_a_human(make):
    rig = make("next")
    rig.run()
    assert rig.done().success, rig.result.error
    assert rig.moves == PLAIN and len(rig.looks) == 3


def test_next_move_goes_on_inside_the_step(make):
    rig = make("next")
    rig.env.held = 0.06
    rig.stop_at = {5: "during"}                            # lifting, the first of two moves in the script
    rig.run()
    rig.take_over()
    assert rig.send(HANDBACK)["ok"]
    assert rig.done().success, rig.result.error
    assert rig.moves == PLAIN                              # nothing twice, nothing left out
    assert rig.switch.continued[0]["choice"] == NEXT_MOVE and rig.switch.continued[0]["who"] == "next"


def test_next_move_that_had_not_begun_is_planned_again(make):
    rig = make("next")
    rig.env.held = 0.06
    rig.stop_at = {6: "before"}
    rig.run()
    rig.take_over()
    rig.send(HANDBACK)
    assert rig.done().success, rig.result.error
    assert rig.moves == [*PLAIN[:6], PLAIN[5], *PLAIN[6:]]


def test_next_move_keeps_what_the_human_did_with_the_gripper(make):
    rig = make("next")
    rig.stop_at = {4: "during"}                            # closing
    rig.env.held = 0.06
    rig.run()
    rig.take_over(gripper=0.0)
    rig.send(HANDBACK)
    assert rig.done().success, rig.result.error
    assert rig.moves == PLAIN


def test_two_takeovers_in_one_step(make):
    rig = make("next")
    rig.env.held = 0.06
    rig.stop_at = {5: "during", 6: "during"}
    rig.run()
    for _ in range(2):
        rig.take_over()
        rig.send(HANDBACK)
    assert rig.done().success and rig.moves == PLAIN and len(rig.switch.continued) == 2


def test_restart_does_the_whole_step_again(make):
    rig = make("restart")
    rig.env.held = 0.06
    rig.stop_at = {6: "during"}
    rig.run()
    rig.take_over()
    rig.send(HANDBACK)
    assert rig.done().success, rig.result.error
    assert rig.moves == [*PLAIN[:6], *PLAIN[4:]]


def test_ask_holds_the_arm_until_the_human_chooses(make):
    rig = make("ask")
    rig.stop_at = {3: "during"}
    rig.run()
    rig.take_over()
    assert rig.send(HANDBACK)["ok"] and rig.switch.mode is Mode.RESYNC
    ticks, joints = rig.switch.hold_ticks, rig.env.joints
    _wait(lambda: rig.switch.hold_ticks > ticks + 10)
    assert abs(rig.env.joints - joints).max() < 0.01 and rig.moves == PLAIN[:3]
    assert not rig.send(CONTINUE, "step:nowhere")["ok"] and not rig.send(CONTINUE)["ok"]
    assert not rig.send(HANDBACK)["ok"] and not rig.send(RESUME)["ok"]
    assert rig.switch.mode is Mode.RESYNC
    assert rig.send(CONTINUE, NEXT_MOVE)["ok"]
    assert rig.done().success and rig.moves == PLAIN
    assert not rig.send(CONTINUE, NEXT_MOVE)["ok"]


def test_ask_then_drive_some_more(make):
    rig = make("ask")
    rig.stop_at = {3: "during"}
    rig.run()
    rig.take_over()
    rig.send(HANDBACK)
    rig.stopped.set()
    rig.take_over()
    assert rig.send(PAUSE)["ok"] and not rig.send(RESUME)["ok"]
    assert rig.send(HANDBACK)["ok"] and rig.switch.mode is Mode.RESYNC
    rig.send(CONTINUE, SAME_MOVE)
    assert rig.done().success and rig.moves == [*PLAIN[:3], *PLAIN[2:]]


def test_human_fixed_it_jump_forward_into_another_group(make):
    """The human grabbed the can while GaP was going down: go on with carrying it."""
    rig = make("ask")
    rig.env.held = 0.06
    rig.stop_at = {3: "during"}
    rig.run()
    rig.take_over(gripper=0.0)
    time.sleep(0.05)
    rig.send(HANDBACK)
    choices = rig.choices()
    assert list(choices) == [
        NEXT_MOVE, SAME_MOVE, SAME_STEP, "target.observe", "container.observe", "grasp.open", "grasp.rotate_align",
        "grasp.descend", "grasp.close", "transport.compute_drop", "transport.move_above", "transport.release", "done"]
    assert choices["transport.move_above"] == "" and choices["done"] == ""
    assert choices["target.observe"] == choices["grasp.open"] == MAY_DROP
    assert rig.send(CONTINUE, "step:transport.move_above")["ok"]
    assert rig.done().success, rig.result.error
    assert rig.moves == [*PLAIN[:3], *PLAIN[4:]]           # no closing; the drop place was calculated first
    trace = (rig.trace / "dag_trace.json").read_text()
    assert "transport_sg.compute_drop" in trace


def test_human_reset_it_start_over_looks_again(make):
    rig = make("ask")
    rig.env.held = 0.06
    rig.stop_at = {5: "during"}
    rig.run()
    rig.take_over(gripper=1.0)                             # let go of the can
    rig.send(HANDBACK)
    choices = rig.choices()
    assert choices["target.observe"] == "" and choices["transport.release"] == EMPTY
    looks = len(rig.looks)
    rig.send(CONTINUE, "step:target.observe")
    assert rig.done().success, rig.result.error
    assert rig.moves == [*PLAIN[:5], *PLAIN] and len(rig.looks) == looks + 3


@pytest.mark.parametrize("target, then", [("grasp.close", PLAIN[3:]), ("grasp.descend", PLAIN[2:]), ("done", [])])
def test_jump_back_or_to_the_end(make, target, then):
    rig = make("ask")
    rig.stop_at = {5: "during"}
    rig.run()
    rig.take_over(gripper=1.0)
    rig.send(HANDBACK)
    assert rig.send(CONTINUE, f"step:{target}")["ok"]
    assert rig.done().success, rig.result.error
    assert rig.moves == [*PLAIN[:5], *then]


@pytest.mark.parametrize("resume", ["next", "restart"])
def test_empty_gripper_asks_instead_of_going_on(make, resume):
    """The can was dropped: carrying on with nothing in the hand makes no sense."""
    rig = make(resume)
    rig.env.held = 0.06
    rig.stop_at = {5: "during"}
    rig.run()
    assert rig.stopped.wait(5.0)
    rig.env.held = 0.0
    rig.take_over()
    assert rig.send(HANDBACK)["ok"] and rig.switch.mode is Mode.RESYNC
    assert EMPTY in rig.switch.state()["warning"]
    rig.env.held = 0.06
    rig.send(CONTINUE, "step:target.observe")
    assert rig.done().success and rig.moves == [*PLAIN[:5], *PLAIN]


def test_a_move_that_had_not_begun_can_be_skipped_or_done(make):
    """The human grabbed the can before GaP went down: going down now would be wrong."""
    rig = make("ask")
    rig.env.held = 0.06
    rig.stop_at = {3: "before"}
    rig.run()
    rig.take_over(gripper=0.0)
    time.sleep(0.05)
    rig.send(HANDBACK)
    choices = rig.choices()
    assert list(choices)[:3] == [SKIP_MOVE, NEXT_MOVE, SAME_STEP]
    assert choices[SKIP_MOVE] == "" and choices[NEXT_MOVE] == choices[SAME_STEP] == MAY_DROP
    assert rig.switch.state()["choices"][0]["label"] == "skip 'go to height 0.30 m' (I already did it)"
    rig.send(CONTINUE, SKIP_MOVE)
    assert rig.done().success and rig.moves == PLAIN          # "down" was asked for once and left out


def test_next_asks_before_going_down_with_something_in_the_hand(make):
    rig = make("next")
    rig.env.held = 0.06
    rig.stop_at = {3: "before"}
    rig.run()
    rig.take_over(gripper=0.0)
    time.sleep(0.05)
    rig.send(HANDBACK)
    assert rig.switch.mode is Mode.RESYNC and MAY_DROP in rig.switch.state()["warning"]
    rig.send(CONTINUE, NEXT_MOVE)
    assert rig.done().success and rig.moves == [*PLAIN[:3], *PLAIN[2:]]


def test_moves_in_words():
    a, far = {"x": 0.0, "y": 0.0, "z": 0.2}, {"x": 0.3, "y": 0.4, "z": 0.35}
    assert RunningMove("robot.go_to_pose_cartesian", far, a, 0).describe() == "go 50 cm sideways, to height 0.35 m"
    assert RunningMove("robot.go_to_pose_cartesian", far, None, 0).describe() == "go to height 0.35 m"
    assert RunningMove("robot.close_gripper", None, None, 0).describe() == "close the gripper"
    assert RunningMove("robot.go_home", None, None, 0).describe() == "go home"


def test_a_place_that_needs_a_skipped_move_is_not_offered(make):
    """A skipped calculation is made up for. A skipped move is not."""
    rig = make("ask")
    path = rig.graph / "workflow.json"
    wf = json.loads(path.read_text())
    wf["subgraphs"]["transport_sg"]["nodes"]["release"]["inputs"]["drop_rotation"] = {"$ref": "move_above.done"}
    path.write_text(json.dumps(wf))
    rig.stop_at = {3: "during"}
    rig.run()
    rig.take_over()
    rig.send(HANDBACK)
    choices = rig.choices()
    assert "transport.move_above" in choices and "transport.release" not in choices
    rig.send(CONTINUE, NEXT_MOVE)
    assert rig.done().success


def test_choosing_from_the_devices(make):
    human, term = pty.openpty()
    rig = make("ask")
    panel = TerminalPanel(rig.bus, tty_path=os.ttyname(term))
    link, web = SwitchLink(rig.bus, "phone"), WebTeleop(rig.bus, rig.switch.state)
    rig.stop_at = {1: "during", 2: "during", 3: "during"}
    rig.run()
    rig.take_over()
    rig.send(HANDBACK)
    screen = _screen_until(human, "the task is done")
    assert "1 = skip 'open the gripper' (I already did it)" in screen and "grasp_sg.descend" in screen
    os.write(human, b"1")
    assert "going on with: skip 'open the gripper'" in _screen_until(human, "chosen by: human")
    rig.take_over()
    rig.send(HANDBACK)
    _wait(lambda: link.state().get("choices"))
    assert link.command(CONTINUE, NEXT_MOVE) == (True, "")
    rig.take_over()
    rig.send(HANDBACK)
    assert web.state()["choices"] and web.command(CONTINUE, NEXT_MOVE)["ok"]
    assert rig.done().success and rig.moves == PLAIN
    rig.switch.close()
    panel.close()


def test_broken_policy_or_harness_still_hands_back(make):
    rig = make("next")
    rig.switch._resume = SimpleNamespace(name="bad", thinks=False, choose=lambda choices: 1 / 0)
    rig.switch.set_choices(lambda: 1 / 0)
    rig.stop_at = {3: "during"}
    rig.run()
    rig.take_over()
    assert rig.send(HANDBACK)["ok"] and list(rig.choices()) == [NEXT_MOVE, SAME_MOVE, SAME_STEP]
    rig.send(CONTINUE, NEXT_MOVE)
    assert rig.done().success and rig.moves == PLAIN


def test_result_is_shown_before_the_video_is_saved(capsys):
    """Also on the terminal, as the output usually goes to a log file."""
    human, term = pty.openpty()
    bus = make_bus("inproc")
    panel = TerminalPanel(bus, tty_path=os.ttyname(term))
    text = f"finished: {_outcome(SimpleNamespace(success=True), (True, 1.0))}. Saving"
    Takeover.tell(SimpleNamespace(panels=[panel]), text)
    assert "finished: reward 1.0 | graph OK. Saving" in _screen_until(human, "Saving")
    assert text in capsys.readouterr().out
    panel.close()
    bus.close()


def test_policies():
    a, b = Choice(NEXT_MOVE, "a"), Choice(SAME_STEP, "b")
    assert [POLICIES[n]().choose([a, b]) for n in ("next", "restart", "ask")] == [a, b, None]
    assert POLICIES["next"]().choose([b]) is None
    assert parse_args(["g", "s/0", "out"]).resume == DEFAULT_POLICY == "ask"
