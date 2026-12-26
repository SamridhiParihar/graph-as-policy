"""LiberoRobotAdapter: the gate in front of GaP's LIBERO env.

Plug-in (no GaP change):  ``conn.env = LiberoRobotAdapter(conn.env, switch)``

- The 8 arm-move methods are gated: in AUTO they pass straight through
  (one flag read + one lock); otherwise the caller waits until AUTO.
- A long move is many raw sim steps. Each one checks for a pause too, so the
  arm stops in the middle of a move and later finishes the same move.
- One re-entrant lock around every gated call, shared with the Switch's
  hold ticks -> the harness and the hold loop never step the sim together.
- Hold ticks run in the waiting harness thread: every sim step renders the
  cameras, and the GPU rendering context belongs to the harness's thread.
- Live pictures (``get_images``) are taken right after a sim step, also in the
  harness's thread. While nobody watches, no extra picture is drawn.
- Human driving uses the same ticks: it moves a goal for the hand, and steers
  the joints towards it. After a hand-back, a call that waited here raises
  ``StepOutdated`` instead of finishing its old move.
- ``watch_steps`` reports every raw sim step (harness, held or driven) with the
  simulator's full state, so any moment can be drawn again later, see ``redraw``.
- Every other attribute read/write/delete goes to the wrapped env, and
  ``hasattr`` answers stay the same (a method is only gated if the env has it).
"""
from __future__ import annotations

import functools
import math
import os
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from intervention.contracts.modes import Mode
from intervention.contracts.move import Move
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

_OWN = ("_ia_env", "_ia_switch", "_ia_lock", "_ia_hold_ticks", "_ia_hold_target",
        "_ia_watched_step", "_ia_images", "_ia_drawn_at", "_ia_watched_until", "_ia_draw_error",
        "_ia_drive_goal", "_ia_sag", "_ia_listener", "_ia_step", "_ia_ticking", "_ia_listen_error")

DRAW_EVERY_S = 0.2            # pictures while the harness drives: few, as each one costs it time
DRAW_EVERY_PAUSED_S = 0.1     # pictures while it waits anyway
DRAW_EVERY_HUMAN_S = 0.0      # every tick: the human steers by these
WATCH_S = 2.0                 # someone "watches" for this long after asking for a picture

DRIVE_M_S = 0.06              # top driving speed of the hand
DRIVE_RAD_S = 0.3             # top turning speed of the hand
DRIVE_LEAD_M = 0.03           # the goal stays this close to the hand, so a blocked arm cannot push harder and harder
DRIVE_LEAD_RAD = 0.15         # the same for turning
DRIVE_GAIN = 3.0              # the joint controller lags behind its goal: ask for more than the distance left
DAMPING = 0.02                # keeps joint speeds small when the arm is nearly stretched out
SAG_MAX = 0.03                # rad
EMPTY_GAP_M = 0.005           # fingers told to close, but further apart than this: something is between them


def _pictures_in(obs: dict[str, Any]) -> dict[str, Any]:
    """The env's own pictures, top row first (it stores them upside down).

    Just after a camera is switched on it can hold an empty float array: not a picture."""
    return {key.removesuffix("_image"): img[::-1] for key, img in obs.items()
            if key.endswith("_image") and img.dtype == np.uint8}


def _tilt(now: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Small turn from one rotation to the other, about the world axes, in rad."""
    return 0.5 * sum(np.cross(now[:, i], goal[:, i]) for i in range(3))


class LiberoRobotAdapter(RobotAdapter):
    hold_in_caller_thread = True

    def __init__(self, env: Any, switch: "Switch") -> None:
        object.__setattr__(self, "_ia_env", env)
        object.__setattr__(self, "_ia_switch", switch)
        object.__setattr__(self, "_ia_lock", threading.RLock())
        object.__setattr__(self, "_ia_hold_ticks", 0)
        object.__setattr__(self, "_ia_hold_target", [None])   # joints to hold; [None] = not chosen yet
        obs = getattr(env, "_current_obs", None)
        object.__setattr__(self, "_ia_images", _pictures_in(obs) if isinstance(obs, dict) else {})
        object.__setattr__(self, "_ia_drawn_at", 0.0)
        object.__setattr__(self, "_ia_watched_until", 0.0)
        object.__setattr__(self, "_ia_draw_error", None)
        object.__setattr__(self, "_ia_drive_goal", None)      # (position, rotation) of the hand while driving
        object.__setattr__(self, "_ia_sag", 0.0)     # how far the joints hang below the ones we hold, from a load
        object.__setattr__(self, "_ia_listener", None)       # gets every step, see watch_steps
        object.__setattr__(self, "_ia_step", None)           # the last one it got
        object.__setattr__(self, "_ia_ticking", None)        # (mode, human's Move or None) during our own ticks
        object.__setattr__(self, "_ia_listen_error", None)
        handle = getattr(env, "handle", None)
        if handle is not None:
            object.__setattr__(self, "_ia_watched_step", self._watch_steps(handle.step))
            handle.step = self._stop_between_steps(self._ia_watched_step)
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
                        switch.check_step()      # a human may have driven since the plan was made
                        hold_target[0] = None     # the arm moves: the next pause picks a new pose
                        return fn(*args, **kwargs)
        return gated

    def _stop_between_steps(self, step):
        """Wrap the raw sim step so a pause also works in the middle of a move.

        The waiting thread is inside a gated call and keeps the lock, so it
        sends the hold ticks itself. They use the step without this check."""
        switch, AUTO = self._ia_switch, Mode.AUTO

        @functools.wraps(step)
        def stoppable(*args, **kwargs):
            if switch.mode is not AUTO:
                t0 = time.perf_counter()
                switch.wait_until_auto(owns_robot=True)
                self._ia_hold_target[0] = None     # the arm moves on: the next pause picks a new pose
                switch.check_step()                # a human drove: drop the rest of this move
                # the env times this call as physics: take the waiting out again
                self._ia_env._sim_physics_wall_s -= time.perf_counter() - t0
            return step(*args, **kwargs)
        return stoppable

    @property
    def wrapped_env(self) -> Any:
        return self._ia_env

    # ---- RobotAdapter interface ------------------------------------------------
    def get_state(self) -> dict[str, Any]:
        env = self._ia_env
        obs = getattr(env, "_current_obs", None)
        joints = obs.get("robot0_joint_pos") if isinstance(obs, dict) else None
        fingers = obs.get("robot0_gripper_qpos") if isinstance(obs, dict) else None
        hand = getattr(env, "gripper_link_wxyz_xyz", None)
        opened = float(getattr(env, "_gripper_fraction", 1.0))
        holding = None if fingers is None else opened < 0.5 and float(np.abs(fingers).sum()) > EMPTY_GAP_M
        return {
            "joints": None if joints is None else [float(j) for j in joints],
            "gripper_fraction": opened,
            "holding": holding,
            "hand": None if hand is None else [float(v) for v in hand[4:7]],
            "sim_step": int(getattr(env, "_sim_step_count", 0)),
        }

    def get_images(self) -> dict[str, Any]:
        """Pictures of the last sim step, see `_after_step`. No lock needed: a
        finished dict is swapped in whole and never changed afterwards."""
        self._ia_watched_until = time.monotonic() + WATCH_S
        return self._ia_images

    def _watch_steps(self, step):
        """Wrap the raw sim step, which every move and hold tick ends in, to keep pictures."""
        @functools.wraps(step)
        def stepped(*args, **kwargs):
            result = step(*args, **kwargs)
            try:
                self._after_step(result[0])
            except Exception as exc:  # noqa: BLE001 - pictures must never hurt the run
                if repr(exc) != self._ia_draw_error:     # same error every step: print once
                    self._ia_draw_error = repr(exc)
                    print(f"[intervention.robot] no live picture: {exc!r}", flush=True)
            if self._ia_listener is not None:
                self._report_step(args[0] if args else None, result[0])
            return result
        return stepped

    def _after_step(self, obs: dict[str, Any]) -> None:
        """Keep the newest pictures. Runs in the harness thread.

        The env switches its cameras off while the arm moves, to save time. Then
        we draw here, but only while someone watches and only a few per second."""
        images = _pictures_in(obs)
        now = time.monotonic()
        if images:
            self._ia_images, self._ia_drawn_at = images, now
        elif now > self._ia_watched_until:
            self._ia_images = {}                         # nobody watches: do not keep an old picture
        elif now - self._ia_drawn_at >= {Mode.AUTO: DRAW_EVERY_S, Mode.HUMAN: DRAW_EVERY_HUMAN_S}.get(
                self._ia_switch.mode, DRAW_EVERY_PAUSED_S):
            env = self._ia_env
            self._ia_images = {
                name: env.handle.env.sim.render(camera_name=name, width=env._render_width,
                                                height=env._render_height, depth=False)[::-1]
                for name in env.camera_names
            }
            self._ia_drawn_at = now

    # ---- every step, for a listener --------------------------------------------------
    def watch_steps(self, listener: Callable[[dict[str, Any]], None] | None) -> None:
        env = self._ia_env
        save_picture = getattr(env, "_record_frame", None)
        if listener is not None and callable(save_picture) and not hasattr(save_picture, "_ia_named"):
            @functools.wraps(save_picture)
            def named(*args, **kwargs):
                before = getattr(env, "_frames_seq", None)
                result = save_picture(*args, **kwargs)
                step, folder = self._ia_step, getattr(env, "_frames_dir", None)
                if step is not None and folder is not None and env._frames_seq != before:
                    step["picture_file"] = os.path.join(folder, f"frame_{before:06d}.png")
                return result
            named._ia_named = True
            env._record_frame = named
        self._ia_step = None
        self._ia_listener = listener

    def about(self) -> dict[str, Any]:
        env = self._ia_env
        try:
            joints = [str(name) for name in env.handle.env.sim.model.joint_names]
        except AttributeError:
            joints = []
        return {"steps_per_s": float(getattr(env, "_control_freq", 20)),
                "cameras": list(getattr(env, "camera_names", [])),
                "sim_joints": joints}                  # in the order of sim_qpos (free objects have 7 numbers each)

    def _report_step(self, action: Any, obs: dict[str, Any]) -> None:
        """Runs in the harness thread after every sim step: only small copies, no pictures."""
        try:
            env = self._ia_env
            data = env.handle.env.sim.data
            mode, move = self._ia_ticking or (Mode.AUTO, None)
            step = {
                "t": time.time(),
                "mode": mode.value,
                "human_move": None if move is None else (
                    move.right, move.away, move.up, move.turn,
                    math.nan if move.gripper is None else move.gripper),
                "action": np.array(action, dtype=np.float64),      # what the controller got, see `controller`
                "controller": env._ctrl_mode,
                "joints": np.array(data.qpos[env._panda_joint_qpos_addrs]),
                "fingers": None if obs.get("robot0_gripper_qpos") is None else np.array(obs["robot0_gripper_qpos"]),
                "gripper_fraction": float(env._gripper_fraction),  # asked for: 0 = close, 1 = open
                "hand": np.array(data.xpos[env.gripper_link_idx]),
                "hand_wxyz": np.array(data.xquat[env.gripper_link_idx]),
                "sim_step": env._sim_step_count,
                "sim_qpos": np.array(data.qpos),
                "sim_qvel": np.array(data.qvel),
            }
            self._ia_step = step
            self._ia_listener(step)
        except Exception as exc:  # noqa: BLE001 - recording must never hurt the run
            if repr(exc) != self._ia_listen_error:       # same error every step: print once
                self._ia_listen_error = repr(exc)
                print(f"[intervention.robot] step not reported: {exc!r}", flush=True)

    def hold(self) -> bool:
        """One 'stay here' tick: steer back to the joints the pause began with.

        A zero action is not enough: the controller then takes the current
        joints as its new goal on every tick, so the weight of a held object
        pulls the arm down a little further each time."""
        return self._tick(self._joints_to_hold)

    def apply_teleop(self, move: Move) -> bool:
        def joints(now: np.ndarray) -> np.ndarray:
            if move.gripper is not None:
                self._ia_env._set_gripper(move.gripper)
            return self._joints_to_drive(now, move) if move.moving else self._joints_to_hold(now)
        return self._tick(joints, move)

    def _joints_to_hold(self, now: np.ndarray) -> np.ndarray:
        if self._ia_hold_target[0] is None:
            # After driving, keep pulling as hard as before it, or a loaded arm drops a bit at every stop.
            self._ia_hold_target[0] = now if self._ia_drive_goal is None else now + self._ia_sag
        self._ia_drive_goal = None
        return self._ia_hold_target[0]

    def _joints_to_drive(self, now: np.ndarray, move: Move) -> np.ndarray:
        """Shift the hand's goal a little, then find the joints that bring the hand there.

        The goal is kept from tick to tick, so the hand does not tilt or sink
        while it is driven sideways."""
        if self._ia_drive_goal is None:
            held = self._ia_hold_target[0]
            self._ia_sag = 0.0 if held is None else np.clip(held - now, -SAG_MAX, SAG_MAX)
        self._ia_hold_target[0] = None             # when the human lets go: hold where the arm is then
        env = self._ia_env
        arm = env._joint_ctrl
        arm.update(force=True)
        hand, turned = np.array(arm.ee_pos), np.array(arm.ee_ori_mat)
        goal, rotation = self._ia_drive_goal or (hand, turned)
        dt = 1.0 / env._control_freq
        goal = goal + self._view_axes() @ (move.right, move.away, move.up) * DRIVE_M_S * dt
        lead = goal - hand
        goal = hand + lead * min(1.0, DRIVE_LEAD_M / max(float(np.linalg.norm(lead)), 1e-9))
        a = move.turn * DRIVE_RAD_S * dt
        if abs(_tilt(turned, rotation)[2] + a) > DRIVE_LEAD_RAD:
            a = 0.0                                # the hand has to catch up first
        rotation = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]) @ rotation
        self._ia_drive_goal = (goal, rotation)

        error = np.concatenate([goal - hand, _tilt(turned, rotation)])
        jac = np.array(arm.J_full)
        change = jac.T @ np.linalg.solve(jac @ jac.T + DAMPING**2 * np.eye(6), error)
        change *= DRIVE_GAIN
        # too fast for one joint: slow them all down alike, to keep the direction
        change *= min(1.0, env._joint_output_max / max(float(np.abs(change).max()), 1e-9))
        return now + change + self._ia_sag

    def _view_axes(self) -> np.ndarray:
        """Columns = right, away, up of the first camera's picture, in the world, kept level."""
        env = self._ia_env
        side = np.array(env.handle.env.sim.data.get_camera_xmat(env.camera_names[0]))[:, 0]
        right = np.array([side[0], side[1], 0.0])
        right /= np.linalg.norm(right)
        up = np.array([0.0, 0.0, 1.0])
        return np.column_stack([right, np.cross(up, right), up])

    def _tick(self, joints_for, move: Move | None = None) -> bool:
        """One sim step towards the joints that `joints_for(joints now)` asks for.

        Pause and driving time must not use up the episode step budget: the
        env's own counters are left alone and the simulator's is wound back. The
        env picks video frames by its counter, so here we use our own count."""
        env = self._ia_env
        if not self._ia_lock.acquire(blocking=False):
            return False                        # another thread is in a move and does this by itself
        try:
            inner = env.handle.env
            timestep = getattr(inner, "timestep", None)
            mode = env._ctrl_mode
            env._use_controller("joint")
            now = self._ia_switch.mode
            self._ia_ticking = (Mode.PAUSED if now is Mode.AUTO else now, move)     # AUTO: released just now
            try:
                data = inner.sim.data
                joints = np.array(data.qpos[env._panda_joint_qpos_addrs], dtype=np.float64)
                arm = np.clip((joints_for(joints) - joints) / env._joint_output_max, -1.0, 1.0)
                action = np.concatenate([arm, [1.0 - 2.0 * env._gripper_fraction]])
                t0 = time.perf_counter()
                env._current_obs, env._current_reward, env._current_done, env._current_info = (
                    self._ia_watched_step(action)
                )
                env._sim_physics_wall_s += time.perf_counter() - t0
                env.gripper_link_wxyz_xyz = np.concatenate([
                    data.xquat[env.gripper_link_idx], data.xpos[env.gripper_link_idx],
                ])
            finally:
                self._ia_ticking = None
                env._use_controller(mode)       # a policy may be using the other controller
                if timestep is not None:
                    inner.timestep = timestep
            self._ia_hold_ticks += 1
            if self._ia_hold_ticks % env._subsample_rate == 0:
                env._record_frame()             # does nothing if video is off
            return True
        finally:
            self._ia_lock.release()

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


def redraw(env: Any, qpos: Any, qvel: Any, camera: str) -> np.ndarray:
    """Put GaP's LIBERO env into a state kept by ``watch_steps`` and draw it. Top row first.

    The env must be built for the same task and seed: only positions are kept, not shapes."""
    sim = env.handle.env.sim
    if len(qpos) != len(sim.data.qpos):
        raise ValueError(f"this scene has {len(sim.data.qpos)} joint numbers, the saved one {len(qpos)}: "
                         "is it the same task and seed?")
    sim.data.qpos[:] = qpos
    sim.data.qvel[:] = qvel
    sim.forward()
    return sim.render(camera_name=camera, width=env._render_width, height=env._render_height, depth=False)[::-1]
