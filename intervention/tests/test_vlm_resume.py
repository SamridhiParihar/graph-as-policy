"""After a human drove, a (fake) vision AI suggests where to go on, or goes on by itself."""
import json
import os
import pty
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gap.runtime.workflow import load_workflow
from intervention.contracts import Choice, Mode
from intervention.contracts.channels import CONTINUE, HANDBACK, PAUSE, TAKEOVER
from intervention.contracts.resume import NEXT_MOVE, SAME_STEP, Scene, Situation, Story
from intervention.harness.gap import MAY_DROP, MOVED
from intervention.harness.places import uses_old_places
from intervention.harness.vlm_client import TOOL, VlmClient
from intervention.harness.words import steps_in_words
from intervention.panel import TerminalPanel
from intervention.resume import AskVlm
from intervention.resume.vlm import make_question, read_answer
from intervention.run import make_policy, parse_args, save_questions
from intervention.switch import SimpleSwitch
from intervention.teleop import SwitchLink, WebTeleop
from intervention.tests.test_resume import PLAIN, make  # noqa: F401 - the fixture: a graph, a fake arm, both Buses
from intervention.tests.test_stop_in_move import _wait
from intervention.tests.test_terminal_panel import _screen_until

EXAMPLES = Path(__file__).parents[2] / "examples"


class FakeAi:
    """Picks the choice whose label contains `pick`."""

    def __init__(self, pick="", answer=None):
        self.pick, self.answer = pick, answer
        self.may_answer = threading.Event()
        self.may_answer.set()
        self.prompts, self.pictures = [], []

    def __call__(self, prompt, pictures):
        self.prompts.append(prompt)
        self.pictures.append(pictures)
        self.may_answer.wait(10)
        if self.answer is not None:
            return self.answer
        lines = prompt.split("CHOICES.")[1].splitlines()
        number = next(line.split(".")[0] for line in lines if line[:1].isdigit() and self.pick in line)
        return f'```json\n{{"reason": "the can is in the hand", "choice": {number}}}\n```'


def start(make, ai, automatic=False, timeout_s=5.0, stop_at=None):  # noqa: F811
    rig = make("vlm")
    rig.policy = rig.switch._resume
    rig.policy.ask, rig.policy.automatic, rig.policy._timeout_s = ai, automatic, timeout_s
    shots = iter(range(1, 10**9))
    object.__setattr__(rig.robot, "get_images",              # the fake env has no cameras
                       lambda: {"front": np.full((8, 8, 3), min(next(shots), 255), np.uint8)})
    rig.env.held = 0.06
    rig.stop_at = stop_at or {3: "during"}
    rig.run()
    return rig


def suggestion(rig):
    return rig.switch.state().get("suggestion", {})


def wait_for_answer(rig):
    _wait(lambda: suggestion(rig).get("thinking") is False)
    return suggestion(rig)


def test_it_suggests_and_the_human_accepts(make):  # noqa: F811
    ai = FakeAi("transport_sg.move_above")
    rig = start(make, ai)
    rig.take_over(gripper=0.0)
    time.sleep(0.05)
    assert rig.send(HANDBACK)["ok"]
    found = wait_for_answer(rig)
    assert found["choice"] == "step:transport.move_above" and found["reason"] == "the can is in the hand"
    assert rig.switch.mode is Mode.RESYNC and rig.moves == PLAIN[:3]      # it only suggests
    rig.send(CONTINUE, found["choice"])
    assert rig.done().success, rig.result.error
    assert rig.moves == [*PLAIN[:3], *PLAIN[4:]]
    entry = rig.switch.continued[0]
    assert entry["who"] == "human" and entry["suggestion"]["label"] == "transport_sg.move_above"


def test_automatic_goes_on_by_itself(make):  # noqa: F811
    rig = start(make, FakeAi("transport_sg.move_above"), automatic=True)
    rig.take_over(gripper=0.0)
    time.sleep(0.05)
    rig.send(HANDBACK)
    assert rig.done().success, rig.result.error
    assert rig.moves == [*PLAIN[:3], *PLAIN[4:]]
    assert [c["who"] for c in rig.switch.continued] == ["vlm"]


def test_automatic_still_asks_if_it_looks_wrong_for_the_gripper(make):  # noqa: F811
    rig = start(make, FakeAi("start over"), automatic=True)
    rig.take_over(gripper=0.0)
    time.sleep(0.05)
    rig.send(HANDBACK)
    wait_for_answer(rig)
    time.sleep(0.1)
    assert rig.switch.mode is Mode.RESYNC and MAY_DROP in rig.switch.state()["warning"]
    rig.send(CONTINUE, "step:transport.move_above")
    assert rig.done().success


@pytest.mark.parametrize("answer", ["no idea", '{"choice": 99}', '{"choice": true}', '{"reason": "x"}',
                                    '{"choice": 0, "reason": "too dark"}', "", None])
@pytest.mark.parametrize("automatic", [False, True])
def test_no_usable_answer_leaves_it_to_the_human(make, answer, automatic):  # noqa: F811
    ai = FakeAi(answer=answer) if answer is not None else lambda prompt, pictures: 1 / 0
    rig = start(make, ai, automatic=automatic)
    rig.take_over()
    rig.send(HANDBACK)
    found = wait_for_answer(rig)
    assert found["choice"] == "" and found["reason"]
    assert rig.switch.mode is Mode.RESYNC
    rig.send(CONTINUE, NEXT_MOVE)
    assert rig.done().success and rig.moves == PLAIN


def test_too_slow(make):  # noqa: F811
    ai = FakeAi("start over")
    ai.may_answer.clear()
    rig = start(make, ai, automatic=True, timeout_s=0.3)
    rig.take_over()
    rig.send(HANDBACK)
    assert "no answer within" in wait_for_answer(rig)["reason"]
    ai.may_answer.set()                                    # the late answer changes nothing
    time.sleep(0.1)
    assert rig.switch.mode is Mode.RESYNC and suggestion(rig)["choice"] == ""
    rig.send(CONTINUE, NEXT_MOVE)
    assert rig.done().success and rig.moves == PLAIN


@pytest.mark.parametrize("automatic", [False, True])
def test_the_human_is_faster(make, automatic):  # noqa: F811
    ai = FakeAi("start over")
    ai.may_answer.clear()
    rig = start(make, ai, automatic=automatic)
    rig.take_over()
    t0 = time.monotonic()
    assert rig.send(HANDBACK)["ok"] and time.monotonic() - t0 < 1.0      # the button does not wait for the AI
    ticks = rig.switch.hold_ticks
    _wait(lambda: rig.switch.hold_ticks > ticks + 10)                    # held still meanwhile
    _wait(lambda: ai.prompts)
    assert suggestion(rig)["thinking"] and rig.send(CONTINUE, NEXT_MOVE)["ok"]
    ai.may_answer.set()
    assert rig.done().success and rig.moves == PLAIN
    assert len(rig.switch.continued) == 1 and rig.switch.continued[0]["suggestion"]["thinking"]


def test_pause_and_driving_again_stop_an_automatic_answer(make):  # noqa: F811
    ai = FakeAi("start over")
    ai.may_answer.clear()
    rig = start(make, ai, automatic=True)
    rig.take_over()
    rig.send(HANDBACK)
    _wait(lambda: ai.prompts)
    assert rig.send(PAUSE)["ok"]
    ai.may_answer.set()
    time.sleep(0.2)
    assert rig.switch.mode is Mode.PAUSED and not rig.switch.continued
    ai.pick = "grasp_sg.close"
    assert rig.send(TAKEOVER)["ok"] and rig.send(HANDBACK)["ok"]         # asks again
    assert rig.done().success, rig.result.error
    assert rig.moves == PLAIN and len(ai.prompts) == 2


def test_what_the_ai_is_told(make):  # noqa: F811
    ai = FakeAi("grasp_sg.close")
    rig = start(make, ai)
    rig.take_over()
    rig.send(HANDBACK)
    wait_for_answer(rig)
    prompt, pictures = ai.prompts[0], ai.pictures[0]
    assert "alphabet soup can" in prompt                                 # the graph's own description
    assert "STOPPED AT: grasp_sg.descend, at the move 'go to height 0.30 m', which had begun" in prompt
    assert "target_sg.observe, " in prompt and "if 'found' then container" in prompt
    assert "Picture 1: BEFORE the human drove, camera 'front'" in prompt
    assert "Picture 2: NOW, camera 'front'" in prompt and len(pictures) == 2
    assert pictures[0].max() < pictures[1].max()
    assert "the gripper is open" in prompt
    rig.send(CONTINUE, NEXT_MOVE)
    rig.done()


def test_the_devices_show_it(make):  # noqa: F811
    human, term = pty.openpty()
    ai = FakeAi("grasp_sg.close")
    ai.may_answer.clear()
    rig = start(make, ai)
    panel = TerminalPanel(rig.bus, tty_path=os.ttyname(term))
    link, web = SwitchLink(rig.bus, "phone"), WebTeleop(rig.bus, rig.switch.state)
    rig.take_over()
    rig.send(HANDBACK)
    assert "the task is done" in _screen_until(human, "You can already choose")
    ai.may_answer.set()
    assert "= grasp_sg.close: the can is in the hand" in _screen_until(human, "in the hand")
    _wait(lambda: link.state().get("suggestion", {}).get("choice") == "step:grasp.close")
    assert web.command(CONTINUE, web.state()["suggestion"]["choice"])["ok"]
    assert rig.done().success and rig.moves == PLAIN
    rig.switch.close()
    panel.close()


def test_any_graph_in_words():
    """Also with loops and without checks."""
    found = sorted(EXAMPLES.glob("**/workflow.json"))
    assert found
    for path in found:
        workflow = load_workflow(path)
        text = steps_in_words(workflow)
        for name, node in workflow.nodes.items():
            if node.type == "subgraph":
                assert f"- {name}: " in text, path
    assert "then perceive_next" in steps_in_words(
        load_workflow(EXAMPLES / "grocery_packing" / "packing_graph" / "workflow.json"))


def test_question_without_a_picture_from_before():
    choices = [Choice(NEXT_MOVE, "skip"), Choice(SAME_STEP, "again", "may drop it")]
    image = np.zeros((4, 4, 3), np.uint8)[::-1]
    state = {"gripper_fraction": 0.0, "holding": True, "hand": [0, 0, 0.1]}
    now = Scene({"a": image, "b": image}, {**state, "hand": [0.03, 0.04, 0.2]})
    prompt, pictures = make_question(choices, Situation(Story(), Scene({}, state), now))
    assert len(pictures) == 2 and pictures[0].flags["C_CONTIGUOUS"]
    assert "no picture from before" in prompt and "2. again [warning: may drop it]" in prompt
    assert "5 cm sideways and 10 cm up" in prompt and "closed and holds something" in prompt
    assert '{"moved"' in prompt and "OLD PLACES]" not in prompt
    assert AskVlm(lambda p, i: "").suggest(choices, Situation(Story(), now, Scene())).choice == ""


def test_reading_answers():
    choices = [Choice("a", "a"), Choice("b", "b")]
    assert read_answer('Sure! {"reason": "r {1}", "choice": 2}', choices).choice == "b"
    assert read_answer('{"choice": "1"}', choices).choice == "a"
    assert len(read_answer(json.dumps({"choice": 1, "reason": "x" * 999}), choices).reason) == 200
    for bad in ("[1]", '{"choice": 3}', '{"choice": -1}', '{"choice": 1.5}', '{"choice": null}'):
        with pytest.raises(ValueError):
            read_answer(bad, choices)


def test_options(tmp_path):
    policy = make_policy(parse_args(["g", "s/0", "o", "--resume", "vlm"]))
    assert isinstance(policy, AskVlm) and not policy.automatic
    assert make_policy(parse_args(["g", "s/0", "o", "--resume", "vlm", "--resume-auto"])).automatic
    with pytest.raises(SystemExit):
        parse_args(["g", "s/0", "o", "--resume-auto"])
    policy.ask = lambda prompt, pictures: '{"choice": 1, "reason": "r"}'
    now = Scene({"a": np.zeros((4, 4, 3), np.uint8)})
    policy.suggest([Choice("x", "x")], Situation(Story(), Scene(), now))
    save_questions(policy.log, tmp_path / "vlm")
    saved = json.loads((tmp_path / "vlm" / "questions.json").read_text())
    assert saved[0]["choice"] == "x" and (tmp_path / "vlm" / saved[0]["pictures"][0]).exists()


def test_a_forgotten_question_does_not_block_the_next_one():
    release, managers = threading.Event(), []

    def boot(skills):
        n = len(managers)
        managers.append(SimpleNamespace(down=0))
        managers[n].shutdown_all = lambda: setattr(managers[n], "down", managers[n].down + 1)

        def invoke(name, prompt, images):
            assert name == TOOL
            if prompt == "slow":
                release.wait(5)
            if prompt == "bad":
                raise RuntimeError("bad")
            return {"text": f"{prompt} from {n}"}
        return SimpleNamespace(invoke=invoke), managers[n]

    client = VlmClient(None, boot)
    slow = threading.Thread(target=client.ask, args=("slow", []))
    slow.start()
    _wait(lambda: managers)
    assert client.ask("quick", []) == "quick from 1" and client.ask("again", []) == "again from 1"
    with pytest.raises(RuntimeError):
        client.ask("bad", [])
    assert managers[1].down == 1
    release.set()
    slow.join()
    client.close()
    assert managers[0].down == 1
    with pytest.raises(RuntimeError):
        client.ask("late", [])


class Hand:
    """A robot whose hand goes where the test says."""
    hold_in_caller_thread = False

    def __init__(self):
        self.at, self.closed, self.full = [0.0, 0.0, 0.1], True, True

    def get_state(self):
        return {"gripper_fraction": float(not self.closed), "holding": self.closed and self.full, "hand": list(self.at)}

    def get_images(self):
        return {}

    def hold(self):
        return True

    def apply_teleop(self, move):
        return True


def carried(ways, held_from_the_start=True):
    """How far the Switch thinks the object went. ways: (hand position, gripper closed), one per tick."""
    hand = Hand()
    switch = SimpleSwitch(None, hold_hz=0)
    try:
        hand.closed = held_from_the_start
        switch.attach_robot(hand)
        switch._watch_object()
        switch.driven = True
        for hand.at, hand.closed in ways:
            switch._watch_object()
        moved = switch.robot_state()["object_moved_m"]
        switch.set_mode(Mode.PAUSED)
        switch.set_mode(Mode.AUTO)
        assert switch.robot_state()["object_moved_m"] == 0.0         # forgotten when the harness goes on
        return round(moved, 3)
    finally:
        switch.close()


def test_the_switch_knows_if_the_object_was_put_somewhere_else():
    aside, away = [0.0, 0.1, 0.1], [0.0, 0.1, 0.5]
    assert carried([(aside, True), (aside, False), (away, False)]) == 0.1
    assert carried([([0, 0, 0.3], True), ([0, 0.005, 0.1], True), (away, False)]) == 0.0    # back in its place
    assert carried([([0, 0, 0.3], True), ([0, 0, 0.3], False)]) == 0.2                      # dropped from above
    assert carried([(aside, True), (away, True)]) == 0.0                                    # still in the hand
    closing_on_air = [([0, i / 100, 0.1], True) for i in range(5)] + [(aside, False)]
    assert carried(closing_on_air, held_from_the_start=False) == 0.0
    gripped = [([0, 0, 0.1], True)] * 12 + [(aside, True), (aside, False)]
    assert carried(gripped, held_from_the_start=False) == 0.1


def old_places(path):
    wf = load_workflow(path / "workflow.json")
    executor = SimpleNamespace(workflow=wf, workflow_dir=path, _open_scopes={})
    return lambda target, running=(): uses_old_places(
        SimpleNamespace(**{**vars(executor), "_open_scopes": dict.fromkeys(running)}), target)


def test_which_steps_go_to_old_places():
    old = old_places(EXAMPLES / "libero_quickstart" / "graph")
    assert not old("target.observe") and not old("target.perceive")
    assert old("target.perceive", running=["target"])          # it would keep the picture it has
    assert old("container.observe")                            # looks again, but only for the basket
    assert old("grasp.open") and old("grasp.close")
    assert not old("transport.move_above") and not old("done")
    loop = old_places(EXAMPLES / "grocery_packing" / "packing_graph")
    assert not loop("perceive_next") and loop("grasp") and not loop("transport")


@pytest.mark.parametrize("automatic", [False, True])
def test_a_moved_object_is_not_grasped_at_its_old_place(make, automatic):  # noqa: F811
    """The AI wants to grasp again without looking: the human is asked, also in automatic mode."""
    ai = FakeAi("grasp_sg.open")
    rig = start(make, ai, automatic=automatic, stop_at={5: "during"})
    assert rig.stopped.wait(5.0)
    rig.env.gripper_link_wxyz_xyz = np.zeros(7)
    rig.switch._object_moved_m = 0.1
    rig.take_over(gripper=1.0)
    time.sleep(0.05)
    rig.send(HANDBACK)
    wait_for_answer(rig)
    time.sleep(0.1)
    assert rig.switch.mode is Mode.RESYNC and MOVED in rig.switch.state()["warning"]
    warned = rig.choices()
    assert warned["grasp.open"] == warned["container.observe"] == MOVED and warned["target.observe"] == ""
    assert "grasp_sg.open [OLD PLACES] [warning" in ai.prompts[0] and "carried an object 10 cm" in ai.prompts[0]
    rig.send(CONTINUE, "step:target.observe")
    assert rig.done().success and rig.moves == [*PLAIN[:5], *PLAIN]
