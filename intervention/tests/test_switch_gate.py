import threading
import time

from intervention.bus import InProcBus
from intervention.contracts import MessageMaker, Mode
from intervention.robot import GATED_METHODS, HoldProbe, LiberoRobotAdapter, RobotAdapter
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


def _pause_with_waiting_move(sw, robot):
    """Pause, then let a "harness" thread arrive at the gate."""
    sw.set_mode(Mode.PAUSED)
    t = threading.Thread(target=lambda: robot.step([0]))
    t.start()
    return t


def test_active_hold_while_paused_and_budget_not_used():
    env, sw, robot = _setup(hold_hz=200)
    robot.step([0])
    counters = lambda: (env._sim_step_count, env._command_count, env.handle.env.timestep)  # noqa: E731
    before = counters()
    t = _pause_with_waiting_move(sw, robot)
    assert _wait(lambda: sw.hold_ticks >= 10)                 # arm is actively held
    with robot._ia_lock:
        assert counters() == before                            # counters wound back
    sw.set_mode(Mode.AUTO)
    t.join(1.0)
    n = sw.hold_ticks
    time.sleep(0.1)
    assert sw.hold_ticks == n                                  # hold stops after resume
    sw.close()


def test_hold_runs_in_the_waiting_thread():
    env, sw, robot = _setup(hold_hz=200)
    t = _pause_with_waiting_move(sw, robot)
    assert _wait(lambda: sw.hold_ticks >= 3)
    assert env.threads["sim_step"] == t.ident
    sw.set_mode(Mode.AUTO)
    t.join(1.0)
    sw.close()


def test_hold_runs_in_switch_thread_for_other_robots():
    class Arm(RobotAdapter):
        def get_state(self): return {}
        def hold(self): self.thread = threading.get_ident()
        def apply_teleop(self, move): pass

    arm = Arm()
    sw = SimpleSwitch(robot=arm, hold_hz=200)
    sw.set_mode(Mode.PAUSED)
    assert _wait(lambda: sw.hold_ticks >= 3)                   # no waiting move needed
    assert arm.thread == sw._hold_thread.ident
    sw.close()


def test_pause_is_recorded_at_normal_video_speed():
    env, sw, robot = _setup()
    env._record_frames = True
    for _ in range(40):
        robot.hold()
    assert env.frames == 10               # 1 frame per 4 ticks, like the rest of the video
    sw.close()


def test_hold_does_not_sink_under_a_load():
    env, sw, robot = _setup()
    env.handle.sag = 0.001                # every sim step pulls the joints down a bit
    q = env.handle.env.sim.data.qpos
    for _ in range(300):
        robot.hold()
    assert abs(q[:7]).max() < 0.002       # not 300 x 0.001
    assert env._ctrl_mode == "osc"        # controller put back

    q[:7] = 0.5
    robot.step([0])                       # the harness moved: hold the new pose
    robot.hold()
    assert abs(q[:7] - 0.5).max() < 0.002
    sw.close()


def test_probe_reports_drift_per_pause():
    env, sw, robot = _setup()
    probe = HoldProbe(robot)
    env.handle.sag = 0.02
    probe.hold()
    probe.hold()
    robot.step([0])                       # harness moved -> next hold = new pause
    probe.hold()
    assert [p["ticks"] for p in probe.pauses] == [2, 1]
    assert abs(probe.pauses[0]["max_drift_rad"] - 0.02) < 1e-9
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
    env, sw, robot = _setup()
    t = _pause_with_waiting_move(sw, robot)
    assert _wait(lambda: sw.hold_ticks >= 1)
    sw.close()
    t.join(1.0)
    assert not t.is_alive() and env.calls[-1] == "step"
