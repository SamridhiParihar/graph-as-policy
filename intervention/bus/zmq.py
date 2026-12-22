"""ZMQ Bus: the parts may live in different programs, also on different machines.

Every program connects to one small hub, which passes each message on to
whoever listens to its channel::

    program A --> |        | --> program A
    program B --> | ZmqHub | --> program B

One program starts the hub (``host=True``), normally the one with the Switch.
The hub uses two ports: `port` takes messages in, `port + 1` gives them out.
It listens on its own machine only; from another machine use an SSH tunnel for
both ports. Other users of the hub's machine can reach the ports too, so
everyone who connects needs the hub's secret key.

While the connection is down, messages are dropped, not kept: an old command
must not reach the robot late.
"""
from __future__ import annotations

import itertools
import secrets
import threading
import time
from typing import Callable

import zmq
from zmq.auth.thread import ThreadAuthenticator

from intervention.bus.factory import DEFAULT_PORT
from intervention.bus.local import LocalBus
from intervention.bus.packing import pack, unpack
from intervention.contracts.messages import Message, ack_channel

_LOCALHOST = "127.0.0.1"
_NAME = "intervention"         # user name and sign-in area, the same for everyone
_QUEUE = 10_000               # messages kept for a slow receiver, then dropped
_LINGER_MS = 500              # on close: time for the last messages to leave


def _topic(channel: str) -> bytes:
    # ZMQ matches the start of a topic: the end mark keeps "control" apart from "control/ack"
    return channel.encode() + b"\0"


def _prepare(sock: zmq.Socket) -> zmq.Socket:
    sock.sndhwm = sock.rcvhwm = _QUEUE
    sock.linger = _LINGER_MS
    sock.heartbeat_ivl, sock.heartbeat_timeout = 1000, 3000    # notice a dead connection
    return sock


class ZmqHub:
    """The meeting point: ZMQ's own proxy in a background thread."""

    def __init__(self, port: int = DEFAULT_PORT, key: str | None = None) -> None:
        """zmq.ZMQError if a port is taken."""
        self.port = port
        self.key = key or secrets.token_urlsafe(12)
        self._ctx = zmq.Context()
        self._auth = ThreadAuthenticator(self._ctx)
        self._auth.start()                          # before the ports open: nobody gets in unchecked
        self._auth.configure_plain(domain=_NAME, passwords={_NAME: self.key})
        self._in = _prepare(self._ctx.socket(zmq.XSUB))
        self._out = _prepare(self._ctx.socket(zmq.XPUB))
        try:
            for sock, p in ((self._in, port), (self._out, port + 1)):
                sock.plain_server = True
                sock.zap_domain = _NAME.encode()
                sock.bind(f"tcp://{_LOCALHOST}:{p}")
        except zmq.ZMQError:
            self._in.close(0)
            self._out.close(0)
            self._auth.stop()
            self._ctx.term()
            raise
        self._in.send(b"\x01")                      # senders send everything, the hub sorts it
        self._thread = threading.Thread(target=self._run, name="bus-hub", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            zmq.proxy(self._in, self._out)          # returns only when the context ends
        except zmq.ContextTerminated:
            pass
        finally:
            self._in.close()
            self._out.close()

    def close(self) -> None:
        if not self._ctx.closed:
            self._auth.stop()
            self._ctx.term()
            self._thread.join(timeout=2.0)


class ZmqBus(LocalBus):
    def __init__(self, port: int = DEFAULT_PORT, key: str | None = None, host: bool = False,
                 connect_timeout_s: float = 5.0) -> None:
        """host=True starts the hub here and makes a key if none is given.
        Otherwise `key` is the hub's key. ConnectionError if the hub does not answer."""
        super().__init__()
        if not host and not key:
            raise ValueError("the hub's key is needed to connect")
        self.hub = ZmqHub(port, key) if host else None
        self.port = port
        self.key = self.hub.key if self.hub else key
        self._connect_timeout_s = connect_timeout_s
        self._ctx = zmq.Context()
        self._id = secrets.token_hex(8)
        self._ping_ids = itertools.count()
        self._pings: dict[bytes, threading.Event] = {}
        self._heard: set[str] = set()               # channels the hub surely sends us
        self._send_lock = threading.Lock()          # a ZMQ socket is for one thread at a time

        self._pub = self._socket(zmq.PUB)
        self._pub.immediate = True                  # connection down = drop, do not keep
        self._pub.connect(f"tcp://{_LOCALHOST}:{port}")
        sub = self._socket(zmq.SUB)
        sub.connect(f"tcp://{_LOCALHOST}:{port + 1}")
        orders = self._ctx.socket(zmq.PULL)         # tells the receiving thread what to do
        orders.bind("inproc://orders")
        self._orders = self._ctx.socket(zmq.PUSH)
        self._orders.linger = 0
        self._orders.connect("inproc://orders")
        self._thread = threading.Thread(target=self._receive, args=(sub, orders),
                                        name="bus-zmq", daemon=True)
        self._thread.start()
        if not self._listen(None, connect_timeout_s):
            self.close()
            raise ConnectionError(f"no answer from the hub on ports {port} and {port + 1}: is it "
                                  "running, are both ports in the tunnel, is the key right?")

    # ---- Bus interface -----------------------------------------------------
    def publish(self, channel: str, msg: Message) -> None:
        self._send(_topic(channel), pack(msg))

    def subscribe(self, channel: str, callback: Callable[[Message], None]) -> None:
        """When this returns, every message sent from now on arrives."""
        super().subscribe(channel, callback)
        if not self._listen(channel, self._connect_timeout_s):
            raise ConnectionError(f"the hub did not confirm channel {channel!r}")

    def request(self, channel: str, msg: Message, timeout_s: float = 1.0) -> Message | None:
        end = time.monotonic() + timeout_s
        if not self._listen(ack_channel(channel), timeout_s):
            return None                             # not sent: the reply could not reach us
        return super().request(channel, msg, max(0.0, end - time.monotonic()))

    def close(self) -> None:
        if self._closed:
            return
        self._ping(0.5)                             # the hub has passed on our last messages
        super().close()
        with self._send_lock:
            self._orders.send_multipart([b"stop", b""])
            self._orders.close(_LINGER_MS)
            self._pub.close()
        self._thread.join(timeout=2.0)
        self._ctx.term()
        if self.hub is not None:
            self.hub.close()

    # ---- internals ---------------------------------------------------------
    def _socket(self, kind: int) -> zmq.Socket:
        sock = _prepare(self._ctx.socket(kind))
        sock.plain_username, sock.plain_password = _NAME.encode(), self.key.encode()
        sock.reconnect_ivl, sock.reconnect_ivl_max = 100, 1000
        return sock

    def _send(self, topic: bytes, payload: bytes) -> None:
        with self._send_lock:
            if not self._closed:
                self._pub.send_multipart([topic, payload])

    def _listen(self, channel: str | None, timeout_s: float) -> bool:
        """Ask the hub for a channel and wait until it surely sends it to us."""
        if channel in self._heard:
            return True
        if channel is not None:
            self._order(b"add", _topic(channel))
        ok = self._ping(timeout_s)
        if ok and channel is not None:
            self._heard.add(channel)
        return ok

    def _ping(self, timeout_s: float) -> bool:
        """Send ourselves a message through the hub. Back = the hub has done
        everything we asked for before it."""
        topic = _topic(f"ping/{self._id}/{next(self._ping_ids)}")
        back = self._pings[topic] = threading.Event()
        self._order(b"add", topic)
        end = time.monotonic() + timeout_s
        try:
            while not back.is_set() and time.monotonic() < end and not self._closed:
                self._send(topic, b"")
                back.wait(0.05)
            return back.is_set()
        finally:
            self._order(b"drop", topic)
            self._pings.pop(topic, None)

    def _order(self, what: bytes, topic: bytes) -> None:
        with self._send_lock:
            if not self._closed:
                self._orders.send_multipart([what, topic])

    def _receive(self, sub: zmq.Socket, orders: zmq.Socket) -> None:
        poller = zmq.Poller()
        poller.register(sub, zmq.POLLIN)
        poller.register(orders, zmq.POLLIN)
        try:
            while True:
                ready = dict(poller.poll())
                if orders in ready:
                    what, topic = orders.recv_multipart()
                    if what == b"stop":
                        return
                    sub.setsockopt(zmq.SUBSCRIBE if what == b"add" else zmq.UNSUBSCRIBE, topic)
                if sub in ready:
                    self._arrived(sub.recv_multipart())
        finally:
            sub.close(0)
            orders.close(0)

    def _arrived(self, frames: list[bytes]) -> None:
        if frames[0].startswith(b"ping/"):
            back = self._pings.get(frames[0])
            if back is not None:
                back.set()
            return
        try:
            topic, payload = frames
            msg = unpack(payload)
        except ValueError as exc:                   # must not stop the bus
            print(f"[intervention.bus] ignored a bad message: {exc}")
            return
        self._deliver(topic[:-1].decode(), msg)
