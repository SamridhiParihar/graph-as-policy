"""Recorder: notices each takeover and hands it to an EpisodeWriter.

- Every robot step comes in as one small dict (``RobotAdapter.watch_steps``). While the
  harness drives, only the newest ones are kept in memory, nothing is written.
- An episode begins with the human's first move, and gets the steps from before it.
  A pause without driving is not an episode.
- It gets as many steps after the hand-back, unless the human drives again first,
  and all that the harness reports until the run ends.
- "Seconds" are robot steps, not clock time: while the harness only thinks, the robot
  does not step, and minutes of that would push out everything worth keeping.
- All slow work happens in the Recorder's own thread. If that cannot keep up, pictures
  are left out (and counted). The robot never waits.

It knows nothing about a certain graph, task or robot.
"""
from __future__ import annotations

import math
import queue
import threading
from collections import deque
from collections.abc import Callable
from typing import Any

from intervention.bus.base import Bus
from intervention.contracts.channels import CONTINUED, MODE, STATUS
from intervention.contracts.messages import Message
from intervention.contracts.modes import Mode
from intervention.contracts.resume import Story
from intervention.recorder.base import Episode, EpisodeWriter
from intervention.robot.base import RobotAdapter

WINDOW_S = 10.0               # robot time kept from before and after a takeover
PICTURE_EVERY_S = 0.1         # while the human drives
PICTURE_EVERY_HELD_S = 1.0    # while the arm is held still
MAX_WAITING = 60              # pictures not written yet
CLOSE_S = 120.0               # wait this long for the files at the end


class Recorder:
    def __init__(self, bus: Bus, robot: RobotAdapter, writer: EpisodeWriter,
                 run: dict[str, Any] | None = None, story: Callable[[], Story] = Story,
                 questions: Callable[[], list[dict[str, Any]]] = list, window_s: float = WINDOW_S) -> None:
        """run: facts about this run, for every episode. questions: what an AI was asked so far."""
        self._robot, self._writer = robot, writer
        self._story, self._questions = story, questions
        about = robot.about()
        self._run = {**(run or {}), "robot": about}
        self._n = max(1, round(window_s * about.get("steps_per_s", 20)))
        self._lock = threading.Lock()                  # short: the robot's thread takes it too
        self._auto: deque[dict[str, Any]] = deque(maxlen=self._n)     # newest steps of the harness
        self._held: deque[dict[str, Any]] = deque(maxlen=self._n)     # held, but nobody drove yet
        self._events: list[dict[str, Any]] = []
        self._now: Episode | None = None               # the human has the robot
        self._after: Episode | None = None             # handed back, still getting steps
        self._images: dict[str, Any] | None = None     # newest ones already looked at
        self._pictured_at = 0.0
        self._pictures = 0                             # in the open episode
        self.episodes: list[Episode] = []
        self.dropped_pictures = 0
        self._result: dict[str, Any] = {}
        self._jobs: queue.Queue[tuple[Any, ...]] = queue.Queue()
        self._waiting = 0                              # pictures in it
        self._closed = False
        self._thread = threading.Thread(target=self._work, name="recorder", daemon=True)
        self._thread.start()
        bus.subscribe(STATUS, self._on_status)
        robot.watch_steps(self._on_step)

    # ---- in the robot's thread: be quick ------------------------------------------
    def _on_step(self, step: dict[str, Any]) -> None:
        with self._lock:
            if self._closed:
                return
            if step["mode"] == Mode.AUTO.value:
                if self._now is not None:
                    self._handed_back()
                self._held.clear()
                self._auto.append(step)
                if self._after is not None:
                    self._after.after.append(step)
                    if len(self._after.after) >= self._n:
                        self._after = None             # enough
                return
            if self._now is None:
                if step.get("human_move") is None:
                    self._held.append(step)
                    self._images = self._robot.get_images()     # ask for them, so that there is one to begin with
                    return
                self._begin(step)
            self._now.during.append(step)
            self._take_picture(step, step["mode"] == Mode.HUMAN.value)
            step["picture"] = self._pictures - 1

    def _begin(self, step: dict[str, Any]) -> None:
        self._after = None                             # its steps would not be "after" any more
        self._now = Episode(len(self.episodes) + 1, drove=step["t"],
                            before=list(self._auto), during=list(self._held))
        self.episodes.append(self._now)
        self._held.clear()
        self._pictures, self._pictured_at = 0, 0.0
        self._jobs.put(("open", self._now))
        if self._images:
            self._put_picture(self._images)            # the scene before the first move
            if self._now.during:
                self._now.during[-1]["picture"] = 0

    def _take_picture(self, step: dict[str, Any], driving: bool) -> None:
        images = self._robot.get_images()
        due = step["t"] - self._pictured_at >= (PICTURE_EVERY_S if driving else PICTURE_EVERY_HELD_S) - 0.01
        if images and images is not self._images and due:
            self._images, self._pictured_at = images, step["t"]
            self._put_picture(images)

    def _put_picture(self, images: dict[str, Any]) -> None:
        if self._waiting >= MAX_WAITING:
            self.dropped_pictures += 1
            return
        self._waiting += 1
        self._pictures += 1
        self._jobs.put(("picture", self._now, images))

    def _handed_back(self) -> None:
        self._after, self._now = self._now, None
        self._images = None
        self._jobs.put(("save", self._after, False))

    # ---- from other threads ---------------------------------------------------------
    def _on_status(self, msg: Message) -> None:
        event = {"t": msg.t, "type": msg.type, **msg.data}
        with self._lock:
            self._events.append(event)
            if (msg.type == MODE and msg.data.get("mode") == Mode.AUTO.value and not self._closed
                    and self._now is not None and msg.t >= self._now.drove):
                self._handed_back()                    # do not wait for a step: there may be none

    def finish(self, result: dict[str, Any]) -> None:
        """How the run ended."""
        self._result = dict(result)

    def close(self) -> None:
        """Write all episodes. Call it before the robot's own picture files go away."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._now = self._after = None
        self._robot.watch_steps(None)
        for episode in self.episodes:
            self._jobs.put(("save", episode, True))
        self._jobs.put(("stop",))
        self._thread.join(timeout=CLOSE_S)
        if self._thread.is_alive():
            print("[intervention.recorder] gave up waiting, the last files may be missing", flush=True)

    def summary(self) -> list[str]:
        """One line per takeover, for the run's log."""
        lines = []
        for e in self.episodes:
            errors = f", ERRORS: {e.info['errors']}" if e.info.get("errors") else ""
            lines.append(f"takeover saved: {e.info.get('folder', '?')} (steps: {len(e.before)} before, "
                         f"{len(e.during)} during, {len(e.after)} after){errors}")
        if self.dropped_pictures:
            lines.append(f"pictures left out, because writing was too slow: {self.dropped_pictures}")
        return lines

    # ---- the Recorder's own thread ----------------------------------------------------
    def _work(self) -> None:
        while True:
            job, *args = self._jobs.get()
            if job == "stop":
                return
            try:
                getattr(self, f"_do_{job}")(*args)
            except Exception as exc:  # noqa: BLE001 - recording must never hurt the run
                errors = args[0].info.setdefault("errors", [])
                if repr(exc) not in errors:
                    errors.append(repr(exc))
                    print(f"[intervention.recorder] {job} failed: {exc!r}", flush=True)

    def _do_open(self, episode: Episode) -> None:
        episode.info["folder"] = str(self._writer.open(episode))
        story = self._story()                          # the harness is waiting: this is where it was stopped
        episode.info["harness"] = {"task": story.task, "stopped_at": story.stopped_at,
                                   "finished_steps": list(story.done), "steps_in_words": story.steps}

    def _do_picture(self, episode: Episode, images: dict[str, Any]) -> None:
        with self._lock:
            self._waiting -= 1
        self._writer.add_picture(episode, images)

    def _do_save(self, episode: Episode, final: bool) -> None:
        with self._lock:
            events = list(self._events)
        until = min((e.drove for e in self.episodes if e.number > episode.number), default=math.inf)
        episode.questions = [dict(q) for q in list(self._questions()) if episode.drove <= q["t"] < until]
        episode.info.update(self._facts(episode, events, until), ai_questions=len(episode.questions))
        self._writer.save(episode, final)

    def _facts(self, episode: Episode, events: list[dict[str, Any]], until: float) -> dict[str, Any]:
        """What happened, from the messages of the other parts."""
        modes = [e for e in events if e["type"] == MODE]
        stops = [e for e in modes if e["prev"] == Mode.AUTO.value and e["t"] <= episode.drove]
        ends = [e for e in modes if e["mode"] == Mode.AUTO.value and episode.drove <= e["t"]]
        end = ends[0]["t"] if ends else None
        chosen = [e for e in events if e["type"] == CONTINUED and episode.drove <= e["t"] < until
                  and (end is None or e["t"] <= end)]
        started = (episode.before or episode.during)[0]["t"]
        return {
            "run": self._run,
            "number": episode.number,
            "stopped": None if not stops else {"t": stops[-1]["t"], "by": stops[-1]["reason"]},
            "human_drove_from": episode.drove,
            "handed_back": end,
            "went_on": None if not chosen else {k: v for k, v in chosen[-1].items() if k != "type"},
            "human_drove_again_later": until < math.inf,
            "result": self._result,                    # of the whole run, {} = it did not end normally
            "events": [e for e in events if e["t"] >= started],
        }
