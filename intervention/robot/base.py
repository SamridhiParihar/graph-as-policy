"""RobotAdapter: the gate in front of the arm.

Wraps EVERY arm-move method of an env. GaP's LIBERO env has 8:
step, move_to_joints_blocking, stream_joint_trajectory, apply_policy_action,
_step_once, _set_gripper, refresh_camera_obs, reset.
Everything else must pass through untouched (reads AND writes, hasattr).
One lock around every env call (GaP runs nodes in parallel threads).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from intervention.contracts.move import Move


class RobotAdapter(ABC):
    # True = hold ticks must run in the harness thread that is waiting at the
    # gate, not in the Switch's own thread. Needed for simulators whose camera
    # rendering is tied to one thread.
    hold_in_caller_thread: bool = False

    @abstractmethod
    def get_state(self) -> dict[str, Any]:
        """Current joints + gripper (for hold, hand-back, recorder).
        `holding`: is something between the fingers? None = cannot tell.
        `hand`: where the hand is, [x, y, z] in m, z up. None = not known.
        `sim_step`: goes up whenever the harness moves the arm."""

    def get_images(self) -> dict[str, Any]:
        """Newest camera pictures, {camera name: RGB array, top row first}.

        Called from other threads during a run: only hand out pictures that
        already exist, never draw one, never wait. A call also means "someone
        is watching", so the robot may draw extra pictures in its own thread
        for a moment. Same dict object as last time = no new picture since.
        {} = no up-to-date picture. Read-only for the caller."""
        return {}

    def watch_steps(self, listener: Callable[[dict[str, Any]], None] | None) -> None:
        """Call `listener` right after every robot step, in the thread that made it: it must be quick.

        A step = {`t`: time.time(), `mode`: who made it (AUTO = the harness), `human_move`: the
        human's Move as [right, away, up, turn, gripper], gripper NaN = leave it, None = no human
        move, ...}. All other names are up to the robot: numbers, text or small arrays that never
        change afterwards. `picture_file`, if the robot saves pictures by itself: that file, may be
        added a moment later. None = stop. Nobody listening must cost nothing."""

    def about(self) -> dict[str, Any]:
        """Facts that explain the steps. `steps_per_s`: how many make one second of robot time."""
        return {}

    @abstractmethod
    def hold(self) -> bool | None:
        """One 'stay here' tick: current joints + current gripper.
        False = skipped, because another thread has the robot right now.
        Must not use up the episode step budget: wind the env's tick
        counters back after each hold/teleop tick."""

    @abstractmethod
    def apply_teleop(self, move: Move) -> bool | None:
        """One tick of human driving (HUMAN mode only). False = skipped, like `hold`.
        The next `hold` must keep the arm where the driving left it."""
