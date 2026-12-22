"""HUMAN mode: take over, drive, hand back, and the harness starts its step again."""
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from gap.runtime.execute import execute
from intervention.bus import InProcBus
from intervention.contracts import MessageMaker, Mode, Move, StepOutdated
from intervention.contracts.channels import (
    CONTROL, HANDBACK, MOVE, NODE_RESTARTED, PAUSE, RESUME, STATUS, TAKEOVER, TELEOP,
)
from intervention.harness import GaPAdapter
from intervention.robot import HoldProbe, LiberoRobotAdapter
from intervention.switch import SimpleSwitch
from intervention.tests.test_gap_hook import Conn, _graph
from intervention.tests.test_stop_in_move import LongMoveEnv, _start, _wait


class DriveEnv(LongMoveEnv):
    """Joints 1-3 move the hand along x, y, z, one to one."""

    camera_names = ["agentview"]
    _control_freq = 20

    def __init__(self):
        super().__init__()
        qpos = self.handle.env.sim.data.qpos
        self.handle.env.sim.data.get_camera_xmat = lambda name: np.eye(3)
        self._joint_ctrl = SimpleNamespace(J_full=np.eye(6, 7), ee_ori_mat=np.eye(3), ee_pos=np.zeros(3))
        fast_step = self.handle.step
        self.handle.step = lambda action: fast_step(np.asarray(action) * 0.25)   # a real arm lags behind its goal
        self._joint_ctrl.update = lambda force: setattr(self._joint_ctrl, "ee_pos", qpos[:3].copy())

    @property
    def joints(self):
        return self.handle.env.sim.data.qpos[:7].copy()


@pytest.fixture
def rig():
    env, bus = DriveEnv(), InProcBus()
    switch = SimpleSwitch(bus, hold_hz=200)
    robot = LiberoRobotAdapter(env, switch)
    probe = HoldProbe(robot)
    switch.attach_robot(probe)
    mk = MessageMaker("test")

    def send(command):
        return bus.request(CONTROL, mk.make(CONTROL, command), 2.0).data

    def move(**kw):
        clock = kw.pop("clock", time.monotonic())
        bus.publish(TELEOP, mk.make(TELEOP, MOVE, {**Move(**kw).to_dict(), "clock": clock}))

    yield SimpleNamespace(env=env, bus=bus, switch=switch, robot=robot, probe=probe, send=send, move=move)
    switch.close()
    bus.close()


def _drive(rig, seconds=0.2, **kw):
    n, end = rig.switch.drive_ticks, time.time() + seconds
    while time.time() < end:
        rig.move(drive=True, **kw)
        time.sleep(0.02)
    assert rig.switch.drive_ticks > n


def _in_move(rig):
    """A harness thread that is stopped in the middle of a long move, as one step."""
    result = []

    def step():
        rig.switch.begin_step()
        try:
            result.append(rig.robot.stream_joint_trajectory([1]))
        except StepOutdated:
            result.append("outdated")
    t = threading.Thread(target=step, daemon=True)
    t.start()
    _wait(lambda: rig.env._sim_step_count >= 10)
    assert rig.send(TAKEOVER)["ok"]
    _wait(lambda: rig.switch.ready)
    return t, result


def test_drive_moves_the_arm_the_right_way_and_stops_when_let_go(rig):
    t, _ = _in_move(rig)
    start, steps, timestep = rig.env.joints, rig.env._sim_step_count, rig.env.handle.env.timestep
    _drive(rig, right=1.0)
    rig.move()                                             # keys released
    time.sleep(0.1)
    moved = rig.env.joints - start
    assert moved[0] > 0.01 and np.allclose(moved[1:], 0, atol=1e-6)
    stopped = rig.env.joints
    time.sleep(0.2)
    assert np.allclose(rig.env.joints, stopped, atol=1e-6)
    _drive(rig, up=-1.0)
    assert rig.env.joints[2] < start[2] - 0.01
    assert rig.env._sim_step_count == steps and rig.env.handle.env.timestep == timestep   # no step budget used
    assert rig.env.threads["sim_step"] == t.ident          # always the harness's thread


def test_lost_connection_stops_the_arm(rig):
    _in_move(rig)
    rig.move(drive=True, right=1.0)                        # and then nothing more
    time.sleep(0.4)
    stopped, ticks = rig.env.joints, rig.switch.drive_ticks
    time.sleep(0.2)
    assert np.allclose(rig.env.joints, stopped, atol=1e-6) and rig.switch.drive_ticks == ticks


def test_old_moves_never_drive(rig):
    _in_move(rig)
    start, now = rig.env.joints, time.monotonic()
    for clock in (now - 1.0, now + 60.0, None, "x", float("nan"), True):
        rig.move(drive=True, right=1.0, gripper=0.0, clock=clock)
    time.sleep(0.1)
    assert np.allclose(rig.env.joints, start, atol=1e-6) and not rig.switch.driven
    assert rig.switch.dropped_moves == 6


def test_a_late_move_does_not_replace_a_newer_one(rig):
    _in_move(rig)
    now = time.monotonic()
    rig.move(clock=now)                                    # let go
    rig.move(drive=True, right=1.0, clock=now - 0.1)       # sent before that, arrives after it
    time.sleep(0.1)
    assert rig.switch.drive_ticks == 0


def test_directions_without_the_drive_flag_do_nothing(rig):
    _in_move(rig)
    start = rig.env.joints
    rig.move(right=1.0, up=1.0)
    time.sleep(0.1)
    assert np.allclose(rig.env.joints, start, atol=1e-6) and not rig.switch.driven


def test_gripper(rig):
    _in_move(rig)
    rig.move(gripper=0.0)
    rig.move()                                             # a newer Move must not lose it
    _wait(lambda: rig.env._gripper_fraction == 0.0)
    assert rig.switch.driven


def test_moves_are_ignored_unless_human_drives(rig):
    t, out = _start(rig.robot.stream_joint_trajectory, [1])
    _wait(lambda: rig.env._sim_step_count >= 10)
    rig.send(PAUSE)
    _wait(lambda: rig.switch.ready)
    start = rig.env.joints
    rig.move(drive=True, right=1.0, gripper=0.0)
    time.sleep(0.1)
    assert np.allclose(rig.env.joints, start, atol=1e-6) and rig.env._gripper_fraction == 1.0
    rig.send(TAKEOVER)
    time.sleep(0.1)
    assert rig.switch.drive_ticks == 0                     # nothing was left waiting either


def test_hand_back_after_driving_drops_the_move(rig):
    t, result = _in_move(rig)
    _drive(rig, right=1.0)
    steps = rig.env._sim_step_count
    assert not rig.send(RESUME)["ok"]
    assert rig.send(HANDBACK)["ok"]
    t.join(2.0)
    assert result == ["outdated"] and rig.env._sim_step_count == steps
    assert rig.switch.mode is Mode.AUTO and not rig.switch.driven
    rig.robot.step([0])                                    # clean-up code can still move


def test_hand_back_without_driving_finishes_the_move(rig):
    t, result = _in_move(rig)
    assert rig.send(HANDBACK)["ok"]
    t.join(3.0)
    assert result == ["arrived"]


def test_pause_after_driving_still_needs_a_hand_back(rig):
    t, result = _in_move(rig)
    _drive(rig, right=1.0)
    assert rig.send(PAUSE)["ok"] and not rig.send(RESUME)["ok"]
    assert rig.send(HANDBACK)["ok"]
    t.join(2.0)
    assert result == ["outdated"]


def test_hand_back_needs_a_takeover(rig):
    assert not rig.send(HANDBACK)["ok"]
    rig.send(PAUSE)
    assert not rig.send(HANDBACK)["ok"] and rig.send(RESUME)["ok"]


def test_parallel_step_with_an_old_plan_is_outdated_too(rig):
    planned, handed_back, result = threading.Event(), threading.Event(), []

    def other():
        rig.switch.begin_step()
        planned.set()
        handed_back.wait(5.0)
        try:
            rig.robot.step([0])
        except StepOutdated:
            result.append("outdated")
    t2 = threading.Thread(target=other, daemon=True)
    t2.start()
    planned.wait(2.0)
    t, _ = _in_move(rig)
    _drive(rig, right=1.0)
    rig.send(HANDBACK)
    handed_back.set()
    t2.join(2.0)
    assert result == ["outdated"]


def test_close_while_human_frees_the_harness(rig):
    t, result = _in_move(rig)
    rig.switch.close()
    t.join(3.0)
    assert result == ["arrived"]


def test_gap_runs_the_node_again_from_the_new_pose(tmp_path, rig):
    starts, after, events = [], [], []
    rig.bus.subscribe(STATUS, lambda m: events.append((m.type, m.data.get("error"))))

    def move():
        starts.append(rig.env.joints[1])
        try:
            rig.robot.stream_joint_trajectory([1])
        except Exception:                                  # a fallback in the harness must not catch it
            starts.append("swallowed")
        return {}

    def human():
        _wait(lambda: rig.env._sim_step_count >= 10)
        rig.send(TAKEOVER)
        _wait(lambda: rig.switch.ready)
        _drive(rig, away=1.0)
        rig.send(HANDBACK)
    t = threading.Thread(target=human, daemon=True)
    t.start()
    r = execute(_graph(tmp_path, "move", "after"), Conn(move=move, after=lambda: after.append(1) or {}),
                trace_dir=tmp_path / "trace", intervention=GaPAdapter(rig.bus, rig.switch))
    t.join(2.0)
    assert r.success, r.error
    assert len(starts) == 2 and starts[1] > starts[0] + 0.01 and after == [1]
    _wait(lambda: any(e[0] == NODE_RESTARTED for e in events))
    assert not any(error for _, error in events)           # a restart is not a failure
    trace = json.loads((tmp_path / "trace" / "dag_trace.json").read_text())
    assert json.dumps(trace).count('"node_started"') == 3


def test_other_stops_are_not_restarted(tmp_path, rig):
    runs = []

    def stop():
        runs.append(1)
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        execute(_graph(tmp_path, "stop"), Conn(stop=stop), intervention=GaPAdapter(rig.bus, rig.switch))
    assert runs == [1]


def test_move_checks_outside_data():
    assert Move.from_dict({"right": 7, "drive": True, "gripper": -3}) == Move(right=1.0, drive=True, gripper=0.0)
    assert not Move.from_dict({"right": 1, "drive": "yes"}).drive
    for bad in ({"up": float("nan")}, {"up": "x"}, {"up": None}):
        with pytest.raises((ValueError, TypeError)):
            Move.from_dict(bad)
