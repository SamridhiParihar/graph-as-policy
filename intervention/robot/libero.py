"""LiberoRobotAdapter: the gate in front of GaP's LIBERO env.

Plug-in (no GaP change):  ``conn.env = LiberoRobotAdapter(conn.env, switch)``

- The 8 arm-move methods are gated: in AUTO they pass straight through
  (one flag read + one lock); otherwise the caller waits until AUTO.
- One re-entrant lock around every gated call, shared with the Switch's
  hold ticks -> the harness and the hold loop never step the sim together.
- Every other attribute read/write/delete goes to the wrapped env, and
  ``hasattr`` answers stay the same (a method is only gated if the env has it).
"""
from __future__ import annotations

import functools
import threading
from typing import TYPE_CHECKING, Any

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

_OWN = ("_ia_env", "_ia_switch", "_ia_lock")


class LiberoRobotAdapter(RobotAdapter):
    def __init__(self, env: Any, switch: "Switch") -> None:
        object.__setattr__(self, "_ia_env", env)
        object.__setattr__(self, "_ia_switch", switch)
        object.__setattr__(self, "_ia_lock", threading.RLock())
        for name in GATED_METHODS:
            fn = getattr(env, name, None)
            if callable(fn):
                object.__setattr__(self, name, self._gate(fn))

    # ---- the gate ------------------------------------------------------------
    def _gate(self, fn):
        switch, lock, AUTO = self._ia_switch, self._ia_lock, Mode.AUTO

        @functools.wraps(fn)
        def gated(*args, **kwargs):
            while True:
                if switch.mode is not AUTO:
                    switch.wait_until_auto()
                with lock:
                    if switch.mode is AUTO:   # re-check: a pause may land while we queued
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
        """One 'stay here' tick (zero arm action + current gripper).

        The tick counters are wound back so pause time does not use up the
        episode step budget."""
        env = self._ia_env
        with self._ia_lock:
            inner = getattr(getattr(env, "handle", None), "env", None)
            saved_env = getattr(env, "_sim_step_count", None)
            saved_inner = getattr(inner, "timestep", None)
            try:
                env._step_once()
            finally:
                if saved_env is not None:
                    env._sim_step_count = saved_env
                if saved_inner is not None:
                    inner.timestep = saved_inner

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
