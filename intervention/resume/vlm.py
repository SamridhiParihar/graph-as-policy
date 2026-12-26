"""AskVlm: a vision AI looks at the scene and picks one of the choices.

It gets the harness's steps in words, pictures from before the human drove and
from now, and what the gripper holds. It knows nothing about a certain task, and
uses nothing that only a simulator could know.

It only suggests, and the human picks. With ``automatic`` the harness goes on
with its pick, unless that has a warning.
"""
from __future__ import annotations

import json
import math
import queue
import re
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from intervention.contracts.resume import Choice, Scene, Situation, Suggestion
from intervention.resume.base import ResumePolicy

TIMEOUT_S = 15.0
MAX_REASON = 200              # characters
MAX_DONE = 40                 # steps

PROMPT = """You help a robot arm to continue its work. A program was moving the arm step by step. \
A human stopped it, drove the arm by hand, and has now given it back. The human may have done \
some of the work, undone some of it, or moved things. Decide where the program should go on.

TASK: {task}

ALL STEPS OF THE PROGRAM:
{steps}

STEPS FINISHED BEFORE THE HUMAN STOPPED IT, oldest first: {done}
STOPPED AT: {stopped_at}

THE ROBOT
{robot}

PICTURES
{pictures}

CHOICES. The program goes on there, and then does everything that comes after it. \
The labels are written for the human, so "I" is the human. "OLD PLACES" means: it reaches for \
an object where that was before the human drove, without looking again.
{choices}

HOW TO DECIDE
- First compare the pictures: what did the human change? Where are the objects of the task now?
- Go on at the first thing that is still to do. Do not repeat what is already done, and do not skip what is not done.
- If an object it still has to reach is not exactly where it was before, even by a few cm, then a choice with \
OLD PLACES grasps at nothing. Choose one without it, or start over. Looking again is never wrong, only slower.
- Do not choose something with a warning, unless nothing else fits.
- If the gripper holds the right object, do not choose a step that opens the gripper or grasps again.
- If the gripper is empty, do not choose a step that carries or releases the object.
- If the whole task is finished, choose that the task is done, if it is a choice.
- If you cannot tell, answer 0.

Answer with JSON only: {{"moved": "<which objects of the task are at another place than before, or none>", \
"reason": "<one short sentence: what you see, and why>", "choice": <number>}}"""


class AskVlm(ResumePolicy):
    name = "vlm"
    thinks = True

    def __init__(self, ask: Callable[[str, list[np.ndarray]], str] | None = None,
                 automatic: bool = False, timeout_s: float = TIMEOUT_S) -> None:
        """ask(prompt, pictures) -> the AI's answer. Can also be set later."""
        self.ask = ask
        self.automatic = automatic
        self._timeout_s = timeout_s
        self.log: list[dict[str, Any]] = []        # every question so far, with its pictures

    def choose(self, choices: Sequence[Choice]) -> Choice | None:
        return None

    def suggest(self, choices: Sequence[Choice], situation: Situation) -> Suggestion:
        prompt, pictures = make_question(choices, situation)
        entry: dict[str, Any] = {"t": time.time(), "prompt": prompt, "pictures": pictures, "answer": None}
        self.log.append(entry)
        t0 = time.monotonic()
        try:
            if not situation.now.images:
                raise RuntimeError("no picture of the scene")
            entry["answer"] = self._ask_in_time(prompt, pictures)
            suggestion = read_answer(entry["answer"], choices)
        except Exception as exc:  # noqa: BLE001 - then the human chooses alone
            entry["error"] = repr(exc)
            print(f"[intervention.resume] no suggestion: {exc!r}", flush=True)
            suggestion = Suggestion("", _short(str(exc) or repr(exc)))
        entry.update(seconds=round(time.monotonic() - t0, 2), choice=suggestion.choice, reason=suggestion.reason)
        return suggestion

    def _ask_in_time(self, prompt: str, pictures: list[np.ndarray]) -> str:
        """The AI client retries for minutes: do not wait for that."""
        if self.ask is None:
            raise RuntimeError("no AI is connected")
        answers: queue.SimpleQueue[tuple[str | None, Exception | None]] = queue.SimpleQueue()

        def work() -> None:
            try:
                answers.put((self.ask(prompt, pictures), None))
            except Exception as exc:  # noqa: BLE001 - raised again below
                answers.put((None, exc))
        threading.Thread(target=work, name="ask-vlm", daemon=True).start()
        try:
            answer, error = answers.get(timeout=self._timeout_s)
        except queue.Empty:
            raise TimeoutError(f"no answer within {self._timeout_s:.0f} s") from None
        if error is not None:
            raise error
        return str(answer)


def make_question(choices: Sequence[Choice], situation: Situation) -> tuple[str, list[np.ndarray]]:
    story, before, now = situation.story, situation.before, situation.now
    pictures, names = [], []
    for when, scene in (("BEFORE the human drove", before), ("NOW", now)):
        for camera, image in scene.images.items():
            pictures.append(np.ascontiguousarray(image))
            names.append(f"Picture {len(pictures)}: {when}, camera '{camera}'")
    if not before.images:
        names.append("There is no picture from before the human drove.")
    done = story.done[-MAX_DONE:]
    return PROMPT.format(
        task=story.task or "(not given)", steps=story.steps or "(not given)",
        done=("... " if len(done) < len(story.done) else "") + (", ".join(done) or "none"),
        stopped_at=story.stopped_at or "(not known)",
        robot=_robot_in_words(before, now), pictures="\n".join(names),
        choices="\n".join(f"{i}. {c.label}" + (" [OLD PLACES]" if c.old_places else "")
                          + (f" [warning: {c.warning}]" if c.warning else "")
                          for i, c in enumerate(choices, 1)),
    ), pictures


def _robot_in_words(before: Scene, now: Scene) -> str:
    lines = [f"- {when}: {_gripper_in_words(scene.state)}"
             for when, scene in (("Before the human drove", before), ("Now", now))]
    a, b = before.state.get("hand"), now.state.get("hand")
    if a is not None and b is not None:
        up = (b[2] - a[2]) * 100
        lines.append(f"- The human moved the hand {math.dist(a[:2], b[:2]) * 100:.0f} cm sideways "
                     f"and {abs(up):.0f} cm {'up' if up >= 0 else 'down'}.")
    if now.state.get("object_moved_m"):
        lines.append(f"- The human carried an object {now.state['object_moved_m'] * 100:.0f} cm and let it go there.")
    return "\n".join(lines)


def _gripper_in_words(state: dict[str, Any]) -> str:
    if state.get("gripper_fraction") is None:
        return "gripper not known"
    if state["gripper_fraction"] > 0.5:
        return "the gripper is open"
    return "the gripper is closed" + {True: " and holds something", False: " and holds nothing"}.get(
        state.get("holding"), "")


def read_answer(text: str, choices: Sequence[Choice]) -> Suggestion:
    """ValueError if the answer is not one of the choices."""
    found = re.search(r"\{.*\}", text, re.DOTALL)
    if found is None:
        raise ValueError("the AI's answer could not be read")
    try:
        data = json.loads(found.group())
        number = data["choice"]
    except (ValueError, KeyError):
        raise ValueError("the AI's answer could not be read") from None
    if isinstance(number, str) and number.strip().isdecimal():
        number = int(number)
    if type(number) is not int or not 0 <= number <= len(choices):
        raise ValueError(f"the AI's answer is not one of the choices: {_short(str(number))}")
    reason = _short(str(data.get("reason", "")))
    if number == 0:
        return Suggestion("", f"the AI cannot tell: {reason}")
    return Suggestion(choices[number - 1].id, reason)


def _short(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= MAX_REASON else text[:MAX_REASON - 3] + "..."
