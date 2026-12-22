"""A pause stops the arm in the middle of a long move, not only before the next one."""
import threading
import time

import numpy as np

from intervention.contracts import Mode
from intervention.robot import HoldProbe, LiberoRobotAdapter
from intervention.switch import SimpleSwitch
from intervention.tests.fakes import FakeEnv

STEPS = 100


class LongMoveEnv(FakeEnv):
    """stream_joint_trajectory = many raw steps in one call, like the real env."""

    def stream_joint_trajectory(self, waypoints, settle_max_steps=60):
        for _ in range(STEPS):
            t0 = time.perf_counter()
            self._current_obs, *_ = self.handle.step(np.full(8, 0.1))
            self._sim_physics_wall_s += time.perf_counter() - t0
            self._sim_step_count += 1
            self.steps_done = self._sim_step_count
            time.sleep(0.002)
        return "arrived"


def _rig():
    env, switch = LongMoveEnv(), SimpleSwitch(hold_hz=200)
    probe = HoldProbe(LiberoRobotAdapter(env, switch))
    switch.attach_robot(probe)
    return env, switch, probe._robot, probe


def _start(fn, *args):
    out = []
    t = threading.Thread(target=lambda: out.append(fn(*args)), daemon=True)
    t.start()
    return t, out


def _wait(pred, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end and not pred():
        time.sleep(0.002)
    assert pred()


def test_stops_in_the_middle_and_finishes_the_same_move():
    env, switch, robot, probe = _rig()
    t, out = _start(robot.stream_joint_trajectory, [1])
    _wait(lambda: env._sim_step_count >= 10)
    switch.set_mode(Mode.PAUSED)
    _wait(lambda: switch.hold_ticks >= 1)
    at = env._sim_step_count
    pose = env.handle.env.sim.data.qpos[:7].copy()
    assert at < STEPS and not out                                    # stopped halfway
    _wait(lambda: switch.hold_ticks >= 20)
    assert env._sim_step_count == at
    assert np.allclose(env.handle.env.sim.data.qpos[:7], pose)       # arm holds still
    switch.set_mode(Mode.AUTO)
    t.join(2.0)
    assert out == ["arrived"] and env._sim_step_count == STEPS       # no step lost or doubled
    assert np.allclose(env.handle.env.sim.data.qpos[:7], STEPS * 0.1 * 0.05)
    assert env.handle.env.timestep == STEPS                          # pause used no step budget
    assert probe.pauses[0]["ticks"] == switch.hold_ticks
    switch.close()


def test_two_pauses_in_one_move_hold_two_poses():
    env, switch, robot, probe = _rig()
    t, out = _start(robot.stream_joint_trajectory, [1])
    for goal in (10, 40):
        _wait(lambda: env._sim_step_count >= goal)
        n = switch.hold_ticks
        switch.set_mode(Mode.PAUSED)
        _wait(lambda: switch.hold_ticks >= n + 5)
        switch.set_mode(Mode.AUTO)
    t.join(2.0)
    assert out == ["arrived"] and len(probe.pauses) == 2
    assert all(p["max_drift_rad"] < 1e-9 for p in probe.pauses)      # not pulled back to pose 1
    switch.close()


def test_waiting_is_not_counted_as_physics_time():
    env, switch, robot, _ = _rig()
    t, _ = _start(robot.stream_joint_trajectory, [1])
    _wait(lambda: env._sim_step_count >= 10)
    switch.set_mode(Mode.PAUSED)
    time.sleep(0.5)
    switch.set_mode(Mode.AUTO)
    t.join(2.0)
    assert 0 <= env._sim_physics_wall_s < 0.2
    switch.close()


def test_second_waiting_thread_does_not_disturb_the_hold():
    env, switch, robot, probe = _rig()
    t1, out = _start(robot.stream_joint_trajectory, [1])
    _wait(lambda: env._sim_step_count >= 10)
    switch.set_mode(Mode.PAUSED)
    t2, _ = _start(robot.step, [0])                                  # a parallel node arrives
    n = switch.hold_ticks
    _wait(lambda: switch.hold_ticks >= n + 20)                       # the pause stays alive
    assert env.threads["sim_step"] == t1.ident
    switch.set_mode(Mode.AUTO)
    t1.join(2.0)
    t2.join(2.0)
    assert out == ["arrived"] and not t2.is_alive() and env.max_inside == 1
    assert len(probe.pauses) == 1 and probe.pauses[0]["max_drift_rad"] < 1e-9
    switch.close()


def test_close_frees_a_move_that_is_stopped_halfway():
    env, switch, robot, _ = _rig()
    t, out = _start(robot.stream_joint_trajectory, [1])
    _wait(lambda: env._sim_step_count >= 10)
    switch.set_mode(Mode.PAUSED)
    _wait(lambda: switch.hold_ticks >= 1)
    switch.close()
    t.join(2.0)
    assert out == ["arrived"]
