"""RobotAdapter: the gate in front of the arm.

Wraps EVERY arm-move method of an env. GaP's LIBERO env has 8:
step, move_to_joints_blocking, stream_joint_trajectory, apply_policy_action,
_step_once, _set_gripper, refresh_camera_obs, reset.
Everything else must pass through untouched (reads AND writes, hasattr).
One lock around every env call (GaP runs nodes in parallel threads).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class RobotAdapter(ABC):
    # True = hold ticks must run in the harness thread that is waiting at the
    # gate, not in the Switch's own thread. Needed for simulators whose camera
    # rendering is tied to one thread.
    hold_in_caller_thread: bool = False

    @abstractmethod
    def get_state(self) -> dict[str, Any]:
        """Current joints + gripper (for hold, hand-back, recorder)."""

    @abstractmethod
    def hold(self) -> None:
        """One 'stay here' tick: current joints + current gripper.
        Must not use up the episode step budget: wind the env's tick
        counters back after each hold/teleop tick."""

    @abstractmethod
    def apply_teleop(self, move: dict[str, Any]) -> None:
        """Apply one human Move (HUMAN mode only)."""
