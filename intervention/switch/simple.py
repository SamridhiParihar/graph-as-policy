"""SimpleSwitch: AUTO / PAUSED with active hold / HUMAN / RESYNC.

- AUTO: harness moves pass straight through (the gate only reads `mode`).
- PAUSED: the harness waits, before its next move or in the middle of one; the
  Switch sends "hold here" ticks so the arm keeps its pose and grip. They come from
  a background thread, or from the waiting harness thread if the robot asks
  for that (``hold_in_caller_thread``).
- HUMAN: the same ticks carry the human's newest Move. No Move for a moment
  (key released, connection lost) = hold still.
- Old Moves never drive the arm. The Switch sends out its clock all the time,
  and each Move brings back the newest clock its device has seen. So the age
  covers the way there and back, and no two machines need the same time.
- Hand-back after driving: every step begun before it is outdated. Its thread
  gets ``StepOutdated`` at its next move, which says where to go on.
- The ResumePolicy picks that place. If it asks the human, or its pick has a
  warning, the mode is RESYNC: the arm is held still until CONTINUE says where.
- A policy that needs time to think does so in its own thread, in RESYNC. The
  human can choose, pause or drive meanwhile: then its answer is ignored.
- Commands arrive on the "control" channel (PAUSE, RESUME, TAKEOVER, HANDBACK, CONTINUE)
  and are answered with an ACK; every mode change is announced on "status".
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from intervention.bus.base import Bus
from intervention.contracts.channels import (
    CONTINUE, CONTINUED, CONTROL, CONTROL_ACK, HANDBACK, MODE, MOVE, PAUSE, RESUME, STATE, STATUS,
    SWITCH_STATE, TAKEOVER, TELEOP,
)
from intervention.contracts.messages import Message, MessageMaker
from intervention.contracts.modes import Mode
from intervention.contracts.move import Move
from intervention.contracts.restart import StepOutdated
from intervention.contracts.resume import BASIC_CHOICES, SAME_STEP, Choice, Scene, Situation, Story
from intervention.resume import ResumePolicy, RestartStep
from intervention.robot.base import RobotAdapter
from intervention.switch.base import Switch

MOVE_FRESH_S = 0.3            # a Move older than this no longer drives the arm
STATE_HUMAN_S = 0.05          # how often the state goes out while the human drives
STATE_S = 0.25                # ... and otherwise
NEW_PICTURE_S = 1.5           # how long to wait for a picture taken after the hand-back
GRIPPED_TICKS = 10            # closing fingers look like holding something for a moment
MOVED_M = 0.02                # put down less far away than this: still in its place
TICKING = (Mode.PAUSED, Mode.HUMAN, Mode.RESYNC)


class SimpleSwitch(Switch):
    def __init__(self, bus: Bus | None = None, robot: RobotAdapter | None = None,
                 hold_hz: float = 20.0, move_fresh_s: float = MOVE_FRESH_S,
                 resume: ResumePolicy | None = None) -> None:
        self._mode = Mode.AUTO
        self._auto = threading.Event()
        self._auto.set()
        self._cv = threading.Condition()
        self._robot = robot
        self._hold_period = 1.0 / hold_hz if hold_hz > 0 else 0.0
        self._running = True
        self.hold_ticks = 0
        self._caller_hold = threading.Lock()   # only one waiting thread sends ticks
        self._hold_error: str | None = None
        self.drive_ticks = 0
        self.driven = False                    # the human changed something since AUTO
        self._move, self._move_at = Move(), 0.0     # _move_at: the clock the Move brought back
        self._move_fresh_s = move_fresh_s
        self.move_ages: deque[float] = deque(maxlen=20_000)     # seconds, of the Moves taken
        self.dropped_moves = 0                 # too old, or without a clock
        self._gripper: float | None = None     # asked for, not done yet
        self._driving = False                  # a tick is using the human's Move
        self._ticked_at = 0.0
        self._handbacks = 0
        self._resume = resume or RestartStep()
        self._find_choices: Callable[[], Sequence[Choice]] = lambda: BASIC_CHOICES
        self._choices: tuple[Choice, ...] = ()         # what the human can pick from, in RESYNC
        self._warning = ""
        self._deciding = threading.RLock()             # one command, or automatic choice, at a time
        self._tell_story: Callable[[], Story] = Story
        self._before = Scene()                         # the scene when the human began to drive
        self._gripped: list[Any] = [0, None, None]     # ticks, where the hand was first and last while gripping
        self._object_moved_m = 0.0
        self._question = 0                             # goes up when an answer would come too late
        self._suggestion: dict[str, Any] | None = None     # shown next to the choices
        self._go_on = SAME_STEP                        # where to go on after the last hand-back
        self.continued: list[dict[str, Any]] = []      # every choice so far, for the run's summary
        self._step = threading.local()         # .began = hand-backs so far when the step began
        self._bus = bus
        self._mk = MessageMaker("switch")
        self._hold_thread = threading.Thread(target=self._hold_loop, name="switch-hold", daemon=True)
        self._hold_thread.start()
        if bus is not None:
            bus.subscribe(CONTROL, self._on_control)
            bus.subscribe(TELEOP, self._on_teleop)
            self._state_thread = threading.Thread(target=self._state_loop, name="switch-state", daemon=True)
            self._state_thread.start()

    # ---- Switch interface ------------------------------------------------
    @property
    def mode(self) -> Mode:
        return self._mode

    def wait_until_auto(self, owns_robot: bool = False) -> None:
        if not self._holds_in_caller():
            self._auto.wait()
            return
        while not self._auto.is_set():
            if self._mode in TICKING and owns_robot:
                self._tick()                   # nobody else can reach the robot now
            elif self._mode in TICKING and self._caller_hold.acquire(blocking=False):
                try:
                    self._tick()
                finally:
                    self._caller_hold.release()
            else:
                self._auto.wait(self._hold_period)

    def set_mode(self, mode: Mode, reason: str = "") -> None:
        mode = Mode(mode)
        with self._cv:
            old = self._mode
            if old is not mode and Mode.HUMAN in (old, mode):
                self._move, self._gripper = Move(), None     # nothing left over from before
            self._mode = mode
            if mode is not Mode.RESYNC:
                self._question += 1            # an answer from now on comes too late
            if mode is Mode.AUTO:
                self.driven = False
                self._before = Scene()
                self._gripped, self._object_moved_m = [0, None, None], 0.0
                self._auto.set()
            else:
                self._auto.clear()
            self._cv.notify_all()
        if self._bus is not None and old is not mode:
            self._bus.publish(STATUS, self._mk.make(STATUS, MODE,
                              {"mode": mode.value, "prev": old.value, "reason": reason}))

    def begin_step(self) -> None:
        self._step.began = self._handbacks

    def end_step(self) -> None:
        self._step.began = None

    def check_step(self) -> None:
        began = getattr(self._step, "began", None)
        if began is not None and began != self._handbacks:
            self.end_step()            # raise once: clean-up code may still move the robot
            raise StepOutdated(choice=self._go_on, robot_state=self.robot_state())

    def set_choices(self, choices: Callable[[], Sequence[Choice]]) -> None:
        self._find_choices = choices

    def set_story(self, story: Callable[[], Story]) -> None:
        self._tell_story = story

    def robot_state(self) -> dict[str, Any]:
        return {} if self._robot is None else {**self._robot.get_state(), "object_moved_m": self._object_moved_m}

    # ---- extras ------------------------------------------------------------
    def attach_robot(self, robot: RobotAdapter) -> None:
        """Give the Switch the robot it must hold while PAUSED."""
        self._robot = robot

    @property
    def ready(self) -> bool:
        """The arm is being held or driven right now. False just after a pause or
        take-over: the harness is still thinking and has not reached a move."""
        return self._mode in TICKING and time.monotonic() - self._ticked_at < 0.5

    def close(self) -> None:
        with self._cv:
            self._question += 1
            self._running = False
            self._mode = Mode.AUTO  # never leave a harness thread stuck on shutdown
            self._cv.notify_all()
        self._auto.set()
        self._hold_thread.join(timeout=1.0)
        if self._bus is not None:
            self._state_thread.join(timeout=1.0)

    def state(self) -> dict[str, Any]:
        """What a teleop device needs to know, with the clock its next Move must bring back."""
        state = {"clock": time.monotonic(), "mode": self._mode.value, "driven": self.driven,
                 "ready": self.ready, "gripper": self.robot_state().get("gripper_fraction")}
        if state["mode"] == Mode.RESYNC.value:
            state |= {"choices": [c.to_dict() for c in self._choices], "warning": self._warning}
            if self._suggestion is not None:
                state["suggestion"] = self._suggestion
        return state

    # ---- internals ---------------------------------------------------------
    def _state_loop(self) -> None:
        error = None
        while self._running:
            mode = self._mode
            try:
                self._bus.publish(SWITCH_STATE, self._mk.make(SWITCH_STATE, STATE, self.state()))
            except Exception as exc:  # noqa: BLE001 - without a state no Move is taken: the arm holds still
                if repr(exc) != error:
                    error = repr(exc)
                    print(f"[intervention.switch] state not sent: {exc!r}", flush=True)
            with self._cv:
                self._cv.wait_for(lambda: self._mode is not mode or not self._running,
                                  timeout=STATE_HUMAN_S if mode is Mode.HUMAN else STATE_S)

    def _on_control(self, msg: Message) -> None:
        info = self._command(msg.type, msg.data.get("reason", "panel"), msg.data.get("choice"))
        if self._bus is not None:
            self._bus.publish(CONTROL_ACK, self._mk.ack(msg, ok=not info, info=info))

    def _command(self, command: str, reason: str, choice: Any = None) -> str:
        """Do a command. Returns why not, or "" if done."""
        with self._deciding:
            return self._do(command, reason, choice)

    def _do(self, command: str, reason: str, choice: Any) -> str:
        mode = self._mode
        if command == PAUSE:                       # from HUMAN too: take the hands off
            self.set_mode(Mode.PAUSED, reason)
        elif command == TAKEOVER:
            self.set_mode(Mode.HUMAN, reason)
        elif command == RESUME:
            if mode is Mode.HUMAN or self.driven:
                return "you took over: hand back instead"
            self.set_mode(Mode.AUTO, reason)
        elif command == HANDBACK:
            if mode is not Mode.HUMAN and not self.driven:
                return "you have not taken over"
            if mode is Mode.RESYNC:
                return "choose where to go on"
            with self._cv:
                # No more ticks can start, and a running one has finished with the
                # human's Move, before we look at `driven`.
                self._mode = Mode.PAUSED if mode is Mode.HUMAN else mode
                self._cv.wait_for(lambda: not self._driving, timeout=2.0)
            if self.driven:
                self._hand_back(reason)
            else:
                self.set_mode(Mode.AUTO, reason)       # nothing changed: finish the move
        elif command == CONTINUE:
            if mode is not Mode.RESYNC:
                return "nothing to choose now"
            chosen = next((c for c in self._choices if c.id == choice), None)
            if chosen is None:
                return "not one of the choices"
            self._continue_at(chosen, "human", reason)
        else:
            return f"unknown command {command}"
        return ""

    def _hand_back(self, reason: str) -> None:
        """Go on where the policy says, or let the human choose."""
        try:
            choices = tuple(self._find_choices())
        except Exception as exc:  # noqa: BLE001 - a hand-back must always work
            print(f"[intervention.switch] only the basic choices: {exc!r}", flush=True)
            choices = BASIC_CHOICES
        self._choices, self._warning = choices, ""
        if self._resume.thinks:
            self._question += 1
            self._suggestion = {"thinking": True, "automatic": self._resume.automatic, "choice": "", "reason": ""}
            args = (self._question, choices, self._before, reason)
            self.set_mode(Mode.RESYNC, reason)
            threading.Thread(target=self._think, args=args, name="switch-think", daemon=True).start()
            return
        try:
            choice = self._resume.choose(choices)
        except Exception as exc:  # noqa: BLE001
            print(f"[intervention.switch] the resume policy failed, asking the human: {exc!r}", flush=True)
            choice = None
        if choice is not None and not choice.warning:
            self._continue_at(choice, self._resume.name, reason)
            return
        self._warning = "" if choice is None else f"{choice.label}: {choice.warning}"
        self.set_mode(Mode.RESYNC, reason)

    def _think(self, question: int, choices: tuple[Choice, ...], before: Scene, reason: str) -> None:
        """Get the policy's suggestion. Follow it only if it may choose by itself."""
        choice, why = None, ""
        try:
            now = Scene(self._new_images(), self.robot_state())
            found = self._resume.suggest(choices, Situation(self._tell_story(), before, now))
            choice, why = next((c for c in choices if c.id == found.choice), None), found.reason
        except Exception as exc:  # noqa: BLE001 - the human can always choose
            print(f"[intervention.switch] the resume policy failed, asking the human: {exc!r}", flush=True)
            why = "something went wrong, see the log"
        with self._deciding:
            if question != self._question or self._mode is not Mode.RESYNC:
                return                                 # the human was faster
            self._suggestion = {"thinking": False, "automatic": self._resume.automatic,
                                "choice": "" if choice is None else choice.id, "reason": why}
            if choice is None:
                return
            if choice.warning:
                self._warning = f"{choice.label}: {choice.warning}"
            elif self._resume.automatic:
                self._continue_at(choice, self._resume.name, reason)

    def _new_images(self) -> dict[str, Any]:
        """The first pictures taken from now on, or the newest ones if none come."""
        if self._robot is None:
            return {}
        old, end = self._robot.get_images(), time.monotonic() + NEW_PICTURE_S
        while time.monotonic() < end and self._running:
            images = self._robot.get_images()
            if images and images is not old:
                return images
            time.sleep(0.02)
        return self._robot.get_images()

    def _continue_at(self, choice: Choice, who: str, reason: str) -> None:
        self._go_on = choice.id
        self._handbacks += 1
        entry = {"choice": choice.id, "label": choice.label, "who": who}
        if self._suggestion is not None:
            entry["suggestion"] = {**self._suggestion, "label": next(
                (c.label for c in self._choices if c.id == self._suggestion["choice"]), "")}
        self.continued.append(entry)
        if self._bus is not None:
            self._bus.publish(STATUS, self._mk.make(STATUS, CONTINUED, {
                "choice": choice.to_dict(), "who": who, "choices": [c.to_dict() for c in self._choices],
                "suggestion": entry.get("suggestion"), "robot": self.robot_state()}))
        self.set_mode(Mode.AUTO, reason)

    def _on_teleop(self, msg: Message) -> None:
        if msg.type != MOVE:
            return
        move = Move.from_dict(msg.data)
        with self._cv:
            if self._mode is not Mode.HUMAN:
                return
            clock = msg.data.get("clock")
            age = time.monotonic() - clock if type(clock) in (int, float) else math.inf
            if not 0 <= age < self._move_fresh_s:
                self.dropped_moves += 1
                return
            if clock < self._move_at:
                return                         # overtaken by a newer one
            self.move_ages.append(age)
            self._move, self._move_at = move, clock
            if move.gripper is not None:
                self._gripper = move.gripper

    def _holds_in_caller(self) -> bool:
        return (self._robot is not None and self._hold_period > 0
                and self._robot.hold_in_caller_thread)

    def _tick(self) -> None:
        """One hold or drive tick, then rest until the next one is due (or mode changes)."""
        t0 = time.perf_counter()
        if self._resume.thinks and not self.driven:
            self._remember_scene()
        mode, move = self._next_move()
        try:
            if move is None:
                if self._robot.hold() is not False:
                    self.hold_ticks += 1
                    self._ticked_at = time.monotonic()
            elif self._robot.apply_teleop(move) is not False:
                self.drive_ticks += 1
                self.driven = True
                self._ticked_at = time.monotonic()
            elif move.gripper is not None:
                self._gripper = move.gripper       # another thread has the robot: try again
        except Exception as exc:
            if repr(exc) != self._hold_error:      # same error every tick: print once
                self._hold_error = repr(exc)
                print(f"[intervention.switch] {'hold' if move is None else 'drive'} failed: {exc!r}")
        finally:
            try:
                self._watch_object()
            except Exception as exc:  # noqa: BLE001 - only for a warning
                if repr(exc) != self._hold_error:
                    self._hold_error = repr(exc)
                    print(f"[intervention.switch] cannot watch the object: {exc!r}", flush=True)
            with self._cv:
                self._driving = False
                self._cv.notify_all()
        rest = self._hold_period - (time.perf_counter() - t0)
        if rest > 0:
            with self._cv:
                self._cv.wait_for(lambda: self._mode is not mode or not self._running, timeout=rest)

    def _watch_object(self) -> None:
        """Did the human carry something and let it go at another place?"""
        state = self._robot.get_state()
        ticks, first, last = self._gripped
        if state.get("holding") and state.get("hand") is not None:
            ticks += 1
            if ticks >= GRIPPED_TICKS or not self.driven or first is not None:
                first, last = first or state["hand"], state["hand"]
            self._gripped = [ticks, first, last]
            return
        if first is not None:
            way = math.dist(first, last)
            if way > MOVED_M:
                self._object_moved_m = max(self._object_moved_m, way)
        self._gripped = [0, None, None]

    def _remember_scene(self) -> None:
        """Called until the human drives. Asking for pictures also makes the robot draw them."""
        try:
            self._before = Scene(self._robot.get_images() or self._before.images, self._robot.get_state())
        except Exception as exc:  # noqa: BLE001 - only for the policy: never stop holding the arm
            if repr(exc) != self._hold_error:
                self._hold_error = repr(exc)
                print(f"[intervention.switch] scene not kept: {exc!r}", flush=True)

    def _next_move(self) -> tuple[Mode, Move | None]:
        """What the next tick must do. None = hold still."""
        with self._cv:
            mode = self._mode
            if mode is not Mode.HUMAN:
                return mode, None
            fresh = time.monotonic() - self._move_at < self._move_fresh_s
            move = replace(self._move if fresh else Move(), gripper=self._gripper)
            self._gripper = None
            if not move.moving and move.gripper is None:
                return mode, None
            self._driving = True
            return mode, move

    def _hold_loop(self) -> None:
        while True:
            with self._cv:
                while self._running and self._mode not in TICKING:
                    self._cv.wait()
                if not self._running:
                    return
            if self._robot is not None and self._hold_period > 0 and not self._holds_in_caller():
                self._tick()
            else:
                with self._cv:
                    self._cv.wait_for(lambda: self._mode not in TICKING or not self._running)
