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
from intervention.contracts.resume import BASIC_CHOICES, SAME_STEP, Choice
from intervention.resume import ResumePolicy, RestartStep
from intervention.robot.base import RobotAdapter
from intervention.switch.base import Switch

MOVE_FRESH_S = 0.3            # a Move older than this no longer drives the arm
STATE_HUMAN_S = 0.05          # how often the state goes out while the human drives
STATE_S = 0.25                # ... and otherwise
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
            if mode is Mode.AUTO:
                self.driven = False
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

    def robot_state(self) -> dict[str, Any]:
        return {} if self._robot is None else self._robot.get_state()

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
        try:
            choice = self._resume.choose(choices)
        except Exception as exc:  # noqa: BLE001
            print(f"[intervention.switch] the resume policy failed, asking the human: {exc!r}", flush=True)
            choice = None
        if choice is not None and not choice.warning:
            self._continue_at(choice, self._resume.name, reason)
            return
        self._choices = choices
        self._warning = "" if choice is None else f"{choice.label}: {choice.warning}"
        self.set_mode(Mode.RESYNC, reason)

    def _continue_at(self, choice: Choice, who: str, reason: str) -> None:
        self._go_on = choice.id
        self._handbacks += 1
        self.continued.append({"choice": choice.id, "label": choice.label, "who": who})
        if self._bus is not None:
            self._bus.publish(STATUS, self._mk.make(STATUS, CONTINUED, {"choice": choice.to_dict(), "who": who}))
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
            with self._cv:
                self._driving = False
                self._cv.notify_all()
        rest = self._hold_period - (time.perf_counter() - t0)
        if rest > 0:
            with self._cv:
                self._cv.wait_for(lambda: self._mode is not mode or not self._running, timeout=rest)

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
