"""In-process Bus: every part lives in one Python program.

Messages are passed as Python objects (no packing).
"""
from __future__ import annotations

from intervention.bus.local import LocalBus
from intervention.contracts.messages import Message


class InProcBus(LocalBus):
    def publish(self, channel: str, msg: Message) -> None:
        self._deliver(channel, msg)
