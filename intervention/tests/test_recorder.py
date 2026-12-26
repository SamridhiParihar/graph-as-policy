"""Each takeover is saved as one folder, for any graph, on every Bus, and never holds up the robot."""
import json
import threading
import time
from collections import Counter

import imageio.v3 as iio
import numpy as np
import pytest

from intervention.bus import InProcBus
from intervention.contracts import MessageMaker, Move
from intervention.contracts.channels import CONTINUE, HANDBACK, MODE, RESUME, STATUS, TAKEOVER
from intervention.contracts.resume import NEXT_MOVE, SAME_STEP
from intervention.recorder import EpisodeWriter, FolderWriter, Recorder
from intervention.recorder.folder import columns
from intervention.recorder.recorder import MAX_WAITING
from intervention.recorder.replay import describe, load
from intervention.robot import LiberoRobotAdapter
from intervention.robot.base import RobotAdapter
from intervention.run import _facts, parse_args
from intervention.switch import SimpleSwitch
from intervention.tests import test_resume
from intervention.tests.fakes import FakeEnv
from intervention.tests.test_resume import make  # noqa: F401 - the fixture: a graph, a fake arm, both Buses
from intervention.tests.test_resume_loop import loop  # noqa: F401 - the packing graph with its loop
from intervention.tests.test_stop_in_move import _wait
from intervention.tests.test_vlm_resume import FakeAi, wait_for_answer

EVERY = 2                              # the fake robot saves a picture every 2nd step


class FilmedEnv(test_resume.HandEnv):
    """Its moves are raw sim steps, and it saves pictures of them, like the real env."""
    folder = None

    def __init__(self):
        super().__init__()
        self.handle.env.sim.data.qvel = np.zeros(9)
        self.handle.env.sim.model = type("Model", (), {"joint_names": ("j1", "can_joint0")})
        self._frames_dir, self._frames_seq, self._record_frames = str(self.folder), 0, True

    def _step_once(self):
        self._current_obs, *_ = self.handle.step(np.zeros(8))
        self._sim_step_count += 1
        if self._sim_step_count % EVERY == 0:
            self._record_frame()

    def _record_frame(self):
        shade = min(self._sim_step_count * 10, 255)
        iio.imwrite(self.folder / f"frame_{self._frames_seq:06d}.png", np.full((16, 32, 3), shade, np.uint8))
        self._frames_seq += 1


@pytest.fixture
def film(make, tmp_path, monkeypatch):  # noqa: F811
    """film(resume, stop_at) -> a running graph whose takeovers are saved in rig.saved."""
    FilmedEnv.folder = tmp_path / "frames"
    FilmedEnv.folder.mkdir()
    monkeypatch.setattr(test_resume, "HandEnv", FilmedEnv)
    recorders = []

    def _film(resume="ask", stop_at=None, run=True, maker=make, **kw):
        rig = maker(resume)
        rig.env.held = 0.06
        rig.stop_at = stop_at or {}
        rig.saved = tmp_path / "takeovers"
        facts = {"graph": str(rig.graph), "task": "suite/0", "seed": 1}
        rig.recorder = Recorder(rig.bus, rig.robot, FolderWriter(rig.saved), run=facts, story=rig.adapter.story, **kw)
        recorders.append(rig.recorder)
        if run:
            rig.run()
        return rig
    yield _film
    for recorder in recorders:
        recorder.close()


def finish(rig, reward=1.0):
    result = rig.done()
    assert result.success, result.error
    _wait(lambda: any(e["type"] == "NODE_FINISHED" and e["node_id"].startswith(("transport", "done"))
                      for e in rig.recorder._events))
    time.sleep(0.05)
    rig.recorder.finish(_facts(result, (True, reward)))
    rig.recorder.close()
    return [load(folder) for folder in sorted(rig.saved.glob("*"))] if rig.saved.exists() else []


def images(rig):
    shots = iter(range(1, 10**9))
    object.__setattr__(rig.robot, "get_images",
                       lambda: {"front": np.full((16, 32, 3), min(next(shots), 255), np.uint8)})


def test_one_takeover(film):
    rig = film(stop_at={5: "during"})
    images(rig)
    rig.take_over(right=0.5, gripper=0.0)
    rig.send(HANDBACK)
    picked = rig.switch.state()["choices"][3]
    assert rig.send(CONTINUE, picked["id"])["ok"]
    (info, steps), = finish(rig)

    n = Counter(steps["phase"].tolist())
    assert n["before"] >= 8 and n["during"] >= 3 and n["after"] >= 2
    assert steps["phase"].tolist() == [p for p in ("before", "during", "after") for _ in range(n[p])]
    assert (np.diff(steps["t"]) >= 0).all()
    assert set(steps["mode"][steps["phase"] != "during"]) == {"AUTO"}
    during = steps["phase"] == "during"
    assert "AUTO" not in set(steps["mode"][during])
    driven = ~np.isnan(steps["human_move"]).all(axis=1)
    assert driven.any() and not driven[~during].any()
    assert (0.5, 1.0) in {(m[0], m[2]) for m in steps["human_move"][driven]}        # right, up
    assert steps["joints"].shape == (len(steps["t"]), 7) and steps["sim_qpos"].shape[1] == 9
    up = steps["joints"][during][:, 2]
    assert up[-1] > up[0]                                                      # the arm went up

    assert info["complete"] and info["number"] == 1 and info["human_drove_from"] <= info["handed_back"]
    assert info["harness"]["stopped_at"].startswith("transport_sg.") and "had begun" in info["harness"]["stopped_at"]
    assert info["went_on"]["who"] == "human" and info["went_on"]["choice"]["id"] == picked["id"]
    assert len(info["went_on"]["choices"]) > 5 and info["went_on"]["robot"]["holding"] is True
    assert info["result"]["reward"] == 1.0 and info["result"]["exit_status"] == "success"
    assert info["run"]["robot"]["sim_joints"] == ["j1", "can_joint0"]
    later = [e for e in info["events"] if e["t"] > info["handed_back"]]
    assert "NODE_STARTED" in {e["type"] for e in later}                             # known until the end of the run
    folder = rig.saved / "01"
    assert json.loads((folder / "workflow.json").read_text())["nodes"]
    assert "chosen by: human" in describe(info, steps)
    assert not list(folder.glob("*.new"))


def test_pictures_belong_to_their_steps(film):
    rig = film("next", stop_at={5: "during"})
    images(rig)
    rig.take_over()
    rig.send(HANDBACK)
    (info, steps), = finish(rig)
    for phase, name in (("before", "before"), ("during", "during_front"), ("after", "after")):
        video = iio.imread(rig.saved / "01" / f"{name}.mp4")
        numbers = steps["picture"][steps["phase"] == phase]
        assert len(video) == numbers.max() + 1 and set(np.diff(numbers)) <= {0, 1}
        if phase != "during":                          # the shade tells at which sim step it was drawn
            for k in range(len(video)):
                at = steps["sim_step"][steps["phase"] == phase][np.flatnonzero(numbers == k)[0]] + 1
                assert abs(int(video[k].mean()) - min(at * 10, 255)) <= 4
    assert not info.get("errors")


def test_a_pause_without_driving_is_not_saved(film):
    rig = film(stop_at={3: "during"})
    assert rig.stopped.wait(5)
    _wait(lambda: rig.switch.ready)
    rig.send(TAKEOVER)
    time.sleep(0.05)
    rig.send(HANDBACK)                                 # took over, but moved nothing
    assert finish(rig) == [] and not rig.saved.exists()


def test_two_takeovers(film):
    """The second comes before the first one's time after is over."""
    rig = film(stop_at={3: "during", 5: "during"})
    rig.take_over()
    rig.send(HANDBACK)
    rig.send(CONTINUE, NEXT_MOVE)
    rig.take_over(right=1.0)
    rig.send(HANDBACK)
    rig.send(CONTINUE, SAME_STEP)
    (one, steps1), (two, steps2) = finish(rig)
    assert (one["number"], two["number"]) == (1, 2)
    assert one["human_drove_again_later"] and not two["human_drove_again_later"]
    assert one["went_on"]["choice"]["id"] == NEXT_MOVE and two["went_on"]["choice"]["id"] == SAME_STEP
    assert steps1["t"][-1] < two["human_drove_from"] and (steps1["phase"] == "after").any()
    assert (steps2["phase"] == "before").sum() > (steps1["phase"] == "before").sum()


def test_driving_again_instead_of_choosing_is_the_same_takeover(film):
    rig = film(stop_at={3: "during"})
    rig.take_over()
    rig.send(HANDBACK)
    rig.stopped.set()
    rig.take_over(right=1.0)
    rig.send(HANDBACK)
    rig.send(CONTINUE, NEXT_MOVE)
    (info, steps), = finish(rig)
    assert "RESYNC" in steps["mode"] and {0.0, 1.0} <= set(steps["human_move"][:, 0])
    assert [e["mode"] for e in info["events"] if e["type"] == MODE].count("HUMAN") == 2


@pytest.mark.parametrize("automatic", [False, True])
def test_what_the_ai_was_asked(film, make, automatic):  # noqa: F811
    ai = FakeAi("transport_sg.move_above")
    held = {}

    def maker(resume):
        rig = make(resume)
        rig.policy = rig.switch._resume
        rig.policy.ask, rig.policy.automatic = ai, automatic
        images(rig)
        held["rig"] = rig
        return rig
    rig = film("vlm", stop_at={3: "during"}, maker=maker, questions=lambda: held["rig"].policy.log)
    rig.take_over(gripper=0.0)
    time.sleep(0.05)
    rig.send(HANDBACK)
    if not automatic:
        rig.send(CONTINUE, wait_for_answer(rig)["choice"])
    (info, _), = finish(rig)
    went = info["went_on"]
    assert went["who"] == ("vlm" if automatic else "human")
    assert went["suggestion"]["label"] == "transport_sg.move_above" and info["ai_questions"] == 1
    question, = json.loads((rig.saved / "01" / "ai" / "questions.json").read_text())
    assert "CHOICES" in question["prompt"] and "the can is in the hand" in question["answer"]
    assert len(question["pictures"]) == 2 and all((rig.saved / "01" / "ai" / p).exists() for p in question["pictures"])


def test_a_graph_with_a_loop(film, loop):  # noqa: F811
    rig = film(stop_at={16: "during"}, maker=loop.make)
    rig.take_over()
    rig.send(HANDBACK)
    rig.send(CONTINUE, NEXT_MOVE)
    (info, steps), = finish(rig)
    assert info["harness"]["finished_steps"].count("perceive_next_sg.perceive_item") == 2      # second round
    assert info["harness"]["stopped_at"]
    assert (steps["phase"] == "before").any() and (steps["phase"] == "after").any()


def test_saved_at_the_hand_back_already(film):
    """If the program crashes later, only the time after it is missing."""
    rig = film("next", stop_at={5: "during", 6: "during"})
    rig.take_over()
    rig.send(HANDBACK)
    assert rig.stopped.wait(5)
    _wait(lambda: (rig.saved / "01" / "episode.json").exists())
    info, steps = load(rig.saved / "01")
    assert not info["complete"] and info["result"] == {} and (steps["phase"] == "during").any()
    assert "did not end normally" in describe(info, steps)
    rig.send(RESUME)
    assert finish(rig)[0][0]["complete"]


def test_an_older_run_is_not_overwritten(film):
    rig = film("next", stop_at={3: "during"}, run=False)
    (rig.saved / "01").mkdir(parents=True)
    (rig.saved / "01" / "mine.txt").write_text("x")
    rig.run()
    rig.take_over()
    rig.send(HANDBACK)
    assert rig.done().success
    rig.recorder.close()
    assert [p.name for p in (rig.saved / "01").iterdir()] == ["mine.txt"]
    assert load(rig.saved / "02")[0]["number"] == 1


# ---- without a graph ----------------------------------------------------------------
class Notes(EpisodeWriter):
    def __init__(self, wait=None, error=None):
        self.wait, self.error, self.pictures, self.saved = wait, error, 0, []

    def open(self, episode):
        return "nowhere"

    def add_picture(self, episode, images):
        if self.wait:
            self.wait.wait(10)
        if self.error:
            raise self.error
        self.pictures += 1

    def save(self, episode, final):
        self.saved.append((episode.number, final, [s["phase"] for s in episode.steps]))


class Puppet(RobotAdapter):
    """A robot that is not a simulator: it only reports what the interface asks for."""
    listener = None
    shots = 0

    def get_state(self):
        return {}

    def get_images(self):
        self.shots += 1
        return {"cam": np.zeros((2, 2, 3), np.uint8)}

    def hold(self):
        return True

    def apply_teleop(self, move):
        return True

    def watch_steps(self, listener):
        self.listener = listener

    def about(self):
        return {"steps_per_s": 2}

    def steps(self, n, mode="AUTO", move=None, every=1.0):
        for _ in range(n):
            self.now = getattr(self, "now", 0.0) + every
            self.listener({"t": self.now, "mode": mode, "human_move": move})


MOVE_UP = (0, 0, 1, 0, float("nan"))


@pytest.fixture
def puppet():
    bus, robot = InProcBus(), Puppet()
    made = []

    def _make(writer):
        made.append(Recorder(bus, robot, writer, window_s=5))
        return robot, made[-1]
    yield _make
    for recorder in made:
        recorder.close()
    bus.close()


def test_only_the_newest_steps_are_kept(puppet):
    writer = Notes()
    robot, recorder = puppet(writer)
    robot.steps(100)
    assert robot.shots == 0                            # asks for no pictures while the harness drives
    robot.steps(100, "PAUSED")
    robot.steps(3, "HUMAN", MOVE_UP)
    robot.steps(100)
    recorder.close()
    (_, early, _), (number, final, phases) = writer.saved
    assert not early and final and Counter(phases) == {"before": 10, "during": 13, "after": 10}     # 5 s, 2 steps per s


def test_a_slow_disk_never_holds_up_the_robot(puppet):
    gate = threading.Event()
    robot, recorder = puppet(Notes(wait=gate))
    robot.steps(5)
    t0 = time.perf_counter()
    robot.steps(500, "HUMAN", MOVE_UP)
    assert time.perf_counter() - t0 < 1.0
    assert recorder.dropped_pictures >= 500 - MAX_WAITING - 2
    during = recorder.episodes[0].during
    assert len(during) == 500 and during[-1]["picture"] < MAX_WAITING + 1          # numbers fit the video
    gate.set()
    recorder.close()
    assert "left out" in recorder.summary()[-1]


def test_a_broken_writer_does_not_hurt(puppet, capsys):
    writer = Notes(error=OSError("disk full"))
    robot, recorder = puppet(writer)
    robot.steps(5)
    robot.steps(5, "HUMAN", MOVE_UP)
    robot.steps(5)
    recorder.close()
    assert writer.saved[-1][1] and "disk full" in recorder.summary()[0]
    assert capsys.readouterr().out.count("disk full") == 1


def test_a_late_message_does_not_end_the_next_takeover(puppet):
    robot, recorder = puppet(Notes())
    robot.steps(5)
    robot.steps(2, "HUMAN", MOVE_UP)
    msg = MessageMaker("switch").make(STATUS, MODE, {"mode": "AUTO", "prev": "HUMAN", "reason": ""})
    msg.t = 1.0                                        # from before this takeover
    recorder._on_status(msg)
    assert recorder._now is not None
    msg.t = 99.0
    recorder._on_status(msg)
    assert recorder._now is None


def test_columns():
    c = columns([{"a": np.zeros(7), "b": 1, "c": None, "d": "x"}, {"a": np.ones(8), "b": 2, "c": 0.5}])
    assert c["a"].shape == (2, 8) and np.isnan(c["a"][0, 7]) and c["a"][1, 7] == 1
    assert c["b"].tolist() == [1, 2] and np.isnan(c["c"][0]) and c["c"][1] == 0.5 and c["d"].tolist() == ["x", ""]


def test_a_robot_nobody_listens_to_is_left_alone():
    env, switch = FakeEnv(), SimpleSwitch(hold_hz=0)
    env.handle.env.sim.data.qvel = np.zeros(9)
    robot = LiberoRobotAdapter(env, switch)
    env.handle.step(np.zeros(8))
    assert "_record_frame" not in vars(env)
    seen = []
    robot.watch_steps(seen.append)
    env.handle.step(np.zeros(8))
    robot.apply_teleop(Move(drive=False, gripper=0.0))
    robot.watch_steps(None)
    env.handle.step(np.zeros(8))
    assert [(s["mode"], s["human_move"] is None) for s in seen] == [("AUTO", True), ("PAUSED", False)]
    assert robot._current_obs                                             # the rest still works
    switch.close()


def test_a_broken_listener_does_not_hurt(capsys):
    env, switch = FakeEnv(), SimpleSwitch(hold_hz=0)
    env.handle.env.sim.data.qvel = np.zeros(9)
    robot = LiberoRobotAdapter(env, switch)
    robot.watch_steps(lambda step: 1 / 0)
    for _ in range(3):
        env.handle.step(np.zeros(8))
    assert capsys.readouterr().out.count("step not reported") == 1
    switch.close()


def test_reporting_a_step_is_quick():
    """A LIBERO sim step takes many ms."""
    env, switch, bus = FakeEnv(), SimpleSwitch(hold_hz=0), InProcBus()
    env.handle.env.sim.data.qvel = np.zeros(60)
    robot = LiberoRobotAdapter(env, switch)
    recorder = Recorder(bus, robot, Notes())
    action, obs, times = np.zeros(8), {"robot0_gripper_qpos": np.zeros(2)}, []
    for _ in range(3000):
        t0 = time.perf_counter()
        robot._report_step(action, obs)
        times.append(time.perf_counter() - t0)
    print(f"\none step reported and kept: {sorted(times)[1500] * 1e6:.1f} us")
    assert sorted(times)[1500] < 200e-6
    recorder.close(), switch.close(), bus.close()


def test_options():
    assert parse_args(["g", "s/0", "o"]).record and not parse_args(["g", "s/0", "o", "--no-record"]).record
