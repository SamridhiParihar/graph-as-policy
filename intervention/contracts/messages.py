"""Fixed envelope for every Bus message + small helpers to build them."""
from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass, field
from typing import Any

FORMAT_VERSION = 1
ACK = "ACK"


@dataclass
class Message:
    channel: str            # "control", "teleop_cmd", "status", ...
    type: str               # "PAUSE", "MOVE", "ACK", ...
    seq: int                # counter -> spot lost / out-of-order messages
    t: float                # send time (seconds)
    source: str             # "panel", "keyboard", "gap", "switch"
    version: int = FORMAT_VERSION
    data: dict[str, Any] = field(default_factory=dict)


def ack_channel(channel: str) -> str:
    """Channel on which replies ("got it") to commands on `channel` travel."""
    return f"{channel}/ack"


class MessageMaker:
    """Builds messages for one sender: fills seq (counter), t (time), source."""

    def __init__(self, source: str) -> None:
        self.source = source
        self._seq = itertools.count()
        self._lock = threading.Lock()

    def make(self, channel: str, type: str, data: dict[str, Any] | None = None) -> Message:
        with self._lock:
            seq = next(self._seq)
        return Message(channel=channel, type=type, seq=seq, t=time.time(),
                       source=self.source, data=dict(data or {}))

    def ack(self, cmd: Message, ok: bool = True, info: str = "") -> Message:
        """Reply to command `cmd`; the asker matches it by (ack_src, ack_of)."""
        return self.make(ack_channel(cmd.channel), ACK,
                         {"ack_of": cmd.seq, "ack_src": cmd.source, "ok": ok, "info": info})
