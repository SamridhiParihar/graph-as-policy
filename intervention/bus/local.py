"""The part every Bus shares: hand a message to the listeners in this program.

Each subscriber gets its own queue + background thread, so a slow listener
never blocks the sender. Also matches an ACK to the `request` waiting for it.
"""
from __future__ import annotations

import queue
import threading
from typing import Callable

from intervention.bus.base import Bus
from intervention.contracts.messages import ACK, Message

_STOP = object()


class _Subscriber:
    def __init__(self, channel: str, callback: Callable[[Message], None]) -> None:
        self.callback = callback
        self.q: queue.Queue = queue.Queue()
        self.thread = threading.Thread(target=self._run, name=f"bus-sub-{channel}", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            msg = self.q.get()
            if msg is _STOP:
                return
            try:
                self.callback(msg)
            except Exception as exc:  # a bad listener must not kill the bus
                print(f"[intervention.bus] subscriber error on {msg.channel}: {exc!r}")


class LocalBus(Bus):
    """A Bus only has to add `publish`, and call `_deliver` for what arrives."""

    def __init__(self) -> None:
        self._subs: dict[str, list[_Subscriber]] = {}
        self._waiters: dict[tuple[str, int], list] = {}   # (src, seq) -> [Event, reply]
        self._lock = threading.Lock()
        self._closed = False

    def _deliver(self, channel: str, msg: Message) -> None:
        if msg.type == ACK:
            key = (msg.data.get("ack_src"), msg.data.get("ack_of"))
            with self._lock:
                waiter = self._waiters.get(key)
            if waiter is not None:
                waiter[1] = msg
                waiter[0].set()
        with self._lock:
            subs = list(self._subs.get(channel, ()))
        for sub in subs:
            sub.q.put(msg)

    def subscribe(self, channel: str, callback: Callable[[Message], None]) -> None:
        if self._closed:
            raise RuntimeError("bus is closed")
        sub = _Subscriber(channel, callback)
        with self._lock:
            self._subs.setdefault(channel, []).append(sub)

    def request(self, channel: str, msg: Message, timeout_s: float = 1.0) -> Message | None:
        key = (msg.source, msg.seq)
        waiter = [threading.Event(), None]
        with self._lock:
            self._waiters[key] = waiter
        try:
            self.publish(channel, msg)
            waiter[0].wait(timeout_s)
            return waiter[1]
        finally:
            with self._lock:
                self._waiters.pop(key, None)

    def close(self) -> None:
        self._closed = True
        with self._lock:
            subs = [s for lst in self._subs.values() for s in lst]
            self._subs.clear()
        for s in subs:
            s.q.put(_STOP)
        for s in subs:
            s.thread.join(timeout=1.0)
