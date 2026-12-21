"""Fixed envelope for every Bus message."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

FORMAT_VERSION = 1


@dataclass
class Message:
    channel: str            # "control", "teleop_cmd", "status", ...
    type: str               # "PAUSE", "MOVE", "ACK", ...
    seq: int                # counter -> spot lost / out-of-order messages
    t: float                # send time (seconds)
    source: str             # "panel", "keyboard", "gap", "switch"
    version: int = FORMAT_VERSION
    data: dict[str, Any] = field(default_factory=dict)
