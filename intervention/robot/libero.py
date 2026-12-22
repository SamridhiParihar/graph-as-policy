"""LiberoRobotAdapter: the gate in front of GaP's LIBERO env.

Plug-in (no GaP change):  ``conn.env = LiberoRobotAdapter(conn.env, switch)``

- The 8 arm-move methods are gated: in AUTO they pass straight through
  (one flag read + one lock); otherwise the caller waits until AUTO.
- One re-entrant lock around every gated call, shared with the Switch's
  hold ticks -> the harness and the hold loop never step the sim together.
- Hold ticks run in the waiting harness thread: every sim step renders the
  cameras, and the GPU rendering context belongs to the harness's thread.
- Every other attribute read/write/delete goes to the wrapped env, and
  ``hasattr`` answers stay the same (a method is only gated if the env has it).
"""
from __future__ import annotations

import functools
import threading
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from intervention.contracts.modes import Mode
from intervention.robot.base import RobotAdapter

if TYPE_CHECKING:
    from intervention.switch.base import Switch

GATED_METHODS = (
    "step",
    "move_to_joints_blocking",
    "stream_joint_trajectory",
    "apply_policy_action",
    "_step_once",
    "_set_gripper",
    "refresh_camera_obs",
    "reset",
)

_OWN = ("_ia_env", "_ia_switch", "_ia_lock", "_ia_hold_ticks", "_ia_hold_target")


class LiberoRobotAdapter(RobotAdapter):
    hold_in_caller_thread = True

    def __init__(self, env: Any, switch: "Switch") -> None:
        object.__setattr__(self, "_ia_env", env)
        object.__setattr__(self, "_ia_switch", switch)
        object.__setattr__(self, "_ia_lock", threading.RLock())
        object.__setattr__(self, "_ia_hold_ticks", 0)
        object.__setattr__(self, "_ia_hold_target", [None])   # joints to hold; [None] = not chosen yet
        for name in GATED_METHODS:
            fn = getattr(env, name, None)
            if callable(fn):
                object.__setattr__(self, name, self._gate(fn))

    # ---- the gate ------------------------------------------------------------
    def _gate(self, fn):
        switch, lock, AUTO = self._ia_switch, self._ia_lock, Mode.AUTO
        hold_target = self._ia_hold_target

        @functools.wraps(fn)
        def gated(*args, **kwargs):
            while True:
                if switch.mode is not AUTO:
                    switch.wait_until_auto()
                with lock:
                    if switch.mode is AUTO:   # re-check: a pause may land while we queued
                        hold_target[0] = None     # the arm moves: the next pause picks a new pose
                        return fn(*args, **kwargs)
        return gated

    @property
    def wrapped_env(self) -> Any:
        return self._ia_env

    # ---- RobotAdapter interface ------------------------------------------------
    def get_state(self) -> dict[str, Any]:
        env = self._ia_env
        obs = getattr(env, "_current_obs", None)
        joints = obs.get("robot0_joint_pos") if isinstance(obs, dict) else None
        return {
            "joints": None if joints is None else [float(j) for j in joints],
            "gripper_fraction": float(getattr(env, "_gripper_fraction", 1.0)),
            "sim_step": int(getattr(env, "_sim_step_count", 0)),
        }

    def hold(self) -> None:
        """One 'stay here' tick: steer back to the joints the pause began with.

        A zero action is not enough: the controller then takes the current
        joints as its new goal on every tick, so the weight of a held object
        pulls the arm down a little further each time.

        Pause time must not use up the episode step budget: the env's own
        counters are left alone and the simulator's is wound back. The env
        picks video frames by its counter, so here we use our own count."""
        env = self._ia_env
        with self._ia_lock:
            inner = env.handle.env
            timestep = getattr(inner, "timestep", None)
            mode = env._ctrl_mode
            env._use_controller("joint")
            try:
                data = inner.sim.data
                joints = np.array(data.qpos[env._panda_joint_qpos_addrs], dtype=np.float64)
                if self._ia_hold_target[0] is None:
                    self._ia_hold_target[0] = joints
                arm = np.clip((self._ia_hold_target[0] - joints) / env._joint_output_max, -1.0, 1.0)
                action = np.concatenate([arm, [1.0 - 2.0 * env._gripper_fraction]])
                t0 = time.perf_counter()
                env._current_obs, env._current_reward, env._current_done, env._current_info = (
                    env.handle.step(action)
                )
                env._sim_physics_wall_s += time.perf_counter() - t0
                env.gripper_link_wxyz_xyz = np.concatenate([
                    data.xquat[env.gripper_link_idx], data.xpos[env.gripper_link_idx],
                ])
            finally:
                env._use_controller(mode)       # a policy may be using the other controller
                if timestep is not None:
                    inner.timestep = timestep
            self._ia_hold_ticks += 1
            if self._ia_hold_ticks % env._subsample_rate == 0:
                env._record_frame()             # does nothing if video is off

    def apply_teleop(self, move: dict[str, Any]) -> None:
        raise NotImplementedError("HUMAN mode (teleop) is added in a later step")

    # ---- transparent forwarding ----------------------------------------------
    def __getattr__(self, name: str) -> Any:          # only called if not found here
        return getattr(object.__getattribute__(self, "_ia_env"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self._ia_env, name, value)

    def __delattr__(self, name: str) -> None:
        delattr(self._ia_env, name)

    def __repr__(self) -> str:
        return f"LiberoRobotAdapter({self._ia_env!r})"
