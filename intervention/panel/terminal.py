"""TerminalPanel: p = pause, t = take over, h = hand back, r = resume, plus one status line.

When the human must choose where to go on, it lists the choices, each with its own key.

Talks to the terminal directly (/dev/tty), so it keeps working when the
program's own output is redirected to a log file:
``python -m intervention.run ... > run.log 2>&1``
"""
from __future__ import annotations

import os
import select
import termios
import threading
import tty
from typing import Any

from intervention.bus.base import Bus
from intervention.contracts.channels import (
    CONTINUE, CONTINUED, CONTROL, HANDBACK, MODE, NODE_FINISHED, NODE_RESTARTED, NODE_STARTED, PAUSE,
    RESUME, STATE, STATUS, SWITCH_STATE, TAKEOVER,
)
from intervention.contracts.messages import Message, MessageMaker
from intervention.panel.base import ControlPanel

KEYS = {"p": PAUSE, "t": TAKEOVER, "h": HANDBACK, "r": RESUME}
CHOICE_KEYS = "123456789abcdefgijklmnoqsuvwxyz"      # without p, t, h, r


def _in_words(suggestion: dict[str, Any], choices: list[dict[str, Any]]) -> str:
    if suggestion["thinking"]:
        return "AI: looking at the scene" + (", then it goes on by itself ..." if suggestion["automatic"]
                                             else ". You can already choose ...")
    for key, c in zip(CHOICE_KEYS, choices):
        if c["id"] == suggestion["choice"]:
            return f"AI suggests {key} = {c['label']}: {suggestion['reason']}"
    return f"AI: no suggestion ({suggestion['reason']}). Please choose."


class TerminalPanel(ControlPanel):
    def __init__(self, bus: Bus, tty_path: str = "/dev/tty", ack_timeout_s: float = 2.0) -> None:
        self._bus = bus
        self._mk = MessageMaker("panel")
        self._ack_timeout_s = ack_timeout_s
        self._status: dict[str, Any] = {"mode": "AUTO", "node": "-", "failed": "", "note": ""}
        self._lock = threading.Lock()
        self._choices: list[dict[str, Any]] = []       # the ones on the screen now
        self._suggestion: dict[str, Any] = {}          # the one on the screen now
        self._fd = os.open(tty_path, os.O_RDWR | os.O_NOCTTY)   # OSError if there is no terminal
        self._saved = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)             # keys arrive without Enter; Ctrl+C still works
        self._stop = threading.Event()
        self._write("keys: p = pause | t = take over | h = hand back | r = resume | Ctrl+C = stop the run\r\n")
        self.show({})
        bus.subscribe(STATUS, self._on_status)
        bus.subscribe(SWITCH_STATE, self._on_state)
        self._thread = threading.Thread(target=self._read_keys, name="panel-keys", daemon=True)
        self._thread.start()

    # ---- ControlPanel interface --------------------------------------------
    def send(self, command: str, choice: str | None = None) -> bool:
        reply = self._bus.request(CONTROL, self._mk.make(CONTROL, command, {"choice": choice}), self._ack_timeout_s)
        ok = reply is not None and bool(reply.data["ok"])
        why = "no reply, press again" if reply is None else reply.data["info"]
        self.show({"note": f"{command} ✅" if ok else f"{command} ❌ {why}"})
        return ok

    def show(self, status: dict[str, Any]) -> None:
        with self._lock:
            self._status.update(status)
            s = self._status
            line = f"[{s['mode']}] node: {s['node']}"
            if s["failed"]:
                line += f" | failed: {s['failed']}"
            if s["note"]:
                line += f" | {s['note']}"
            try:
                width = os.get_terminal_size(self._fd).columns or 120
            except OSError:
                width = 120
            self._write("\r\x1b[K" + line.replace("\n", " ")[:width - 2])

    def tell(self, text: str) -> None:
        """Print a line that stays above the status line."""
        with self._lock:
            self._write(f"\r\x1b[K{text}\r\n")
        self.show({})

    def close(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        self._thread.join(timeout=1.0)
        with self._lock:
            self._write("\r\n")
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)
            os.close(self._fd)
            self._fd = -1

    # ---- internals ---------------------------------------------------------
    def _write(self, text: str) -> None:
        if self._fd >= 0:
            os.write(self._fd, text.encode())

    def _on_status(self, msg: Message) -> None:
        if msg.type == MODE:
            self.show({"mode": msg.data["mode"]})
        elif msg.type == NODE_STARTED:
            self.show({"node": msg.data["node_id"]})
        elif msg.type == NODE_RESTARTED:
            self.show({"note": f"starting {msg.data['node_id']} again"})
        elif msg.type == CONTINUED:
            self.tell(f"going on with: {msg.data['choice']['label']} (chosen by: {msg.data['who']})")
        elif msg.type == NODE_FINISHED and msg.data["error"]:
            self.show({"failed": f"{msg.data['node_id']}: {msg.data['error']}"})

    def _on_state(self, msg: Message) -> None:
        choices = msg.data.get("choices", []) if msg.type == STATE else []
        suggestion = msg.data.get("suggestion") or {}
        if choices != self._choices:
            self._show_choices(choices, msg)
        if suggestion != self._suggestion:
            self._suggestion = suggestion
            if suggestion:
                self.tell(_in_words(suggestion, choices))
                if msg.data.get("warning"):
                    self.tell(f"⚠️  {msg.data['warning']}")

    def _show_choices(self, choices: list[dict[str, Any]], msg: Message) -> None:
        self._choices = choices
        if choices:
            lines = ["where should the harness go on? The arm holds still."]
            if msg.data.get("warning"):
                lines.append(f"⚠️  {msg.data['warning']}")
            lines += [f"  {key} = {c['label']}" + (f"  ⚠️  {c['warning']}" if c["warning"] else "")
                      for key, c in zip(CHOICE_KEYS, choices)]
            self.tell("\r\n".join(lines))

    def _read_keys(self) -> None:
        while not self._stop.is_set():
            ready, _, _ = select.select([self._fd], [], [], 0.2)
            if not ready:
                continue
            data = os.read(self._fd, 32)
            if not data:                    # terminal went away
                return
            for key in data.decode(errors="ignore").lower():
                choices = self._choices
                if key in KEYS:
                    self.send(KEYS[key])
                elif key in CHOICE_KEYS[:len(choices)]:
                    self.send(CONTINUE, choices[CHOICE_KEYS.index(key)]["id"])
