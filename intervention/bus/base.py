"""Bus: how parts talk. Impls: inproc (one program), zmq (many programs).

To work on every Bus, message data must be plain: numbers, text, True / False /
None, bytes, lists, dicts, numpy arrays. A tuple may arrive as a list.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

from intervention.contracts.messages import Message


class Bus(ABC):
    @abstractmethod
    def publish(self, channel: str, msg: Message) -> None:
        """Send a message on a channel (streams: fire-and-forget)."""

    @abstractmethod
    def subscribe(self, channel: str, callback: Callable[[Message], None]) -> None:
        """Call `callback` for every message on `channel` (background thread)."""

    @abstractmethod
    def request(self, channel: str, msg: Message, timeout_s: float = 1.0) -> Message | None:
        """Send a command and wait for its ACK; None if no reply."""

    @abstractmethod
    def close(self) -> None:
        """Stop background threads / sockets."""
