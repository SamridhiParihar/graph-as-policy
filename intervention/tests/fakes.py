"""A tiny stand-in for GaP's LIBERO env: same 8 move methods + tick counters."""
from __future__ import annotations

import threading
import time


class _Inner:            # plays robosuite's env (has `timestep`)
    def __init__(self):
        self.timestep = 0


class _Handle:
    def __init__(self):
        self.env = _Inner()


class FakeEnv:
    def __init__(self, work_s: float = 0.0):
        self.handle = _Handle()
        self._sim_step_count = 0
        self._gripper_fraction = 1.0
        self._current_obs = {"robot0_joint_pos": [0.0] * 7}
        self._joint_motion_mode = "closed_loop"
        self.work_s = work_s
        self.calls: list[str] = []
        self.inside = 0          # how many callers are inside the sim right now
        self.max_inside = 0
        self._guard = threading.Lock()

    def _tick(self, name):
        with self._guard:
            self.inside += 1
            self.max_inside = max(self.max_inside, self.inside)
        if self.work_s:
            time.sleep(self.work_s)
        self._sim_step_count += 1
        self.handle.env.timestep += 1
        self.calls.append(name)
        with self._guard:
            self.inside -= 1

    def step(self, action):
        self._tick("step")
        return ("obs", 0.0, False, False, {"a": action})

    def move_to_joints_blocking(self, joints, max_steps=120):
        self._tick("move_to_joints_blocking")
        return joints

    def stream_joint_trajectory(self, waypoints, settle_max_steps=60):
        self._tick("stream_joint_trajectory")
        return len(waypoints)

    def apply_policy_action(self, action):
        self._tick("apply_policy_action")

    def _step_once(self):
        self._tick("_step_once")

    def _set_gripper(self, fraction, arm_id=0):
        self._gripper_fraction = fraction
        self.calls.append("_set_gripper")

    def refresh_camera_obs(self):
        self._tick("refresh_camera_obs")

    def reset(self, seed=None):
        self._sim_step_count = 0
        self.handle.env.timestep = 0
        self.calls.append("reset")
        return "obs0", {}

    def task_completed(self):
        return False


class NoopEnv:
    """Every gated method does nothing: measures pure gate overhead."""

    def step(self, action):
        return action
