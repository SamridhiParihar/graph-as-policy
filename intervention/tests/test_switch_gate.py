import threading
import time

from intervention.bus import InProcBus
from intervention.contracts import MessageMaker, Mode
from intervention.robot import GATED_METHODS, LiberoRobotAdapter
from intervention.contracts.channels import CONTROL, STATUS
from intervention.switch import SimpleSwitch
from intervention.tests.fakes import FakeEnv


def _wait(pred, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.005)
    return False


def _setup(work_s=0.0, hold_hz=200.0, bus=None):
    env = FakeEnv(work_s=work_s)
    sw = SimpleSwitch(bus=bus, hold_hz=hold_hz)
    robot = LiberoRobotAdapter(env, sw)
    sw.attach_robot(robot)
    return env, sw, robot


# ---- pass-through ----------------------------------------------------------------
def test_all_8_methods_gated_and_pass_through():
    env, sw, robot = _setup()
    for name in GATED_METHODS:
        assert name in vars(robot), name          # gate installed
    assert robot.step([1, 2])[4] == {"a": [1, 2]}  # return value forwarded
    assert robot.move_to_joints_blocking([0.1], max_steps=5) == [0.1]
    assert robot.stream_joint_trajectory([1, 2, 3]) == 3
    robot._set_gripper(0.0)
    assert env._gripper_fraction == 0.0
    sw.close()


def test_attribute_reads_writes_and_hasattr_unchanged():
    env, sw, robot = _setup()
    assert robot._sim_step_count == 0 and robot.handle is env.handle
    robot._joint_motion_mode = "teleport"           # GaP's core.py writes this
    assert env._joint_motion_mode == "teleport"
    for name in ("reset", "task_completed", "handle", "_step_once", "close", "get_video_frames"):
        assert hasattr(robot, name) == hasattr(env, name), name
    del robot._joint_motion_mode
    assert not hasattr(env, "_joint_motion_mode")
    sw.close()


# ---- pause / resume ----------------------------------------------------------------
def test_move_waits_while_paused_and_continues_on_resume():
    env, sw, robot = _setup(hold_hz=0)              # no hold ticks in this test
    sw.set_mode(Mode.PAUSED)
    done = threading.Event()
    t = threading.Thread(target=lambda: (robot.step([0]), done.set()))
    t.start()
    time.sleep(0.2)
    assert not done.is_set() and "step" not in env.calls   # GaP's move is waiting
    sw.set_mode(Mode.AUTO)
    assert done.wait(1.0) and env.calls.count("step") == 1
    sw.close()


def test_active_hold_while_paused_and_budget_not_used():
    env, sw, robot = _setup(hold_hz=200)
    robot.step([0])
    before = (env._sim_step_count, env.handle.env.timestep)
    sw.set_mode(Mode.PAUSED)
    assert _wait(lambda: sw.hold_ticks >= 10)                 # arm is actively held
    sw.set_mode(Mode.AUTO)
    n = sw.hold_ticks
    time.sleep(0.1)
    assert sw.hold_ticks - n <= 1                              # hold stops after resume
    assert env.calls.count("_step_once") >= 10
    assert (env._sim_step_count, env.handle.env.timestep) == before   # counters wound back
    sw.close()


def test_hold_and_harness_never_step_together():
    env, sw, robot = _setup(work_s=0.002, hold_hz=500)
    stop = time.time() + 0.6

    def gap_thread():
        while time.time() < stop:
            robot.step([0])

    def flipper():
        while time.time() < stop:
            sw.set_mode(Mode.PAUSED)
            time.sleep(0.02)
            sw.set_mode(Mode.AUTO)
            time.sleep(0.02)

    ts = [threading.Thread(target=gap_thread) for _ in range(3)] + [threading.Thread(target=flipper)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    sw.set_mode(Mode.AUTO)
    assert env.max_inside == 1          # one driver at a time
    assert sw.hold_ticks > 0 and env.calls.count("step") > 0
    sw.close()


# ---- commands over the Bus ------------------------------------------------------------
def test_pause_resume_commands_get_ack_and_status():
    bus = InProcBus()
    env, sw, robot = _setup(bus=bus)
    statuses = []
    bus.subscribe(STATUS, statuses.append)
    panel = MessageMaker("panel")

    r = bus.request(CONTROL, panel.make(CONTROL, "PAUSE"), timeout_s=1.0)
    assert r is not None and r.data["ok"] and sw.mode is Mode.PAUSED
    r = bus.request(CONTROL, panel.make(CONTROL, "RESUME"), timeout_s=1.0)
    assert r is not None and r.data["ok"] and sw.mode is Mode.AUTO
    r = bus.request(CONTROL, panel.make(CONTROL, "DANCE"), timeout_s=1.0)
    assert r is not None and not r.data["ok"]

    assert _wait(lambda: len(statuses) == 2)
    assert [s.data["mode"] for s in statuses] == ["PAUSED", "AUTO"]
    sw.close()
    bus.close()


def test_close_releases_waiting_harness():
    env, sw, robot = _setup(hold_hz=0)
    sw.set_mode(Mode.PAUSED)
    sw.close()
    sw.wait_until_auto()                # must not hang
