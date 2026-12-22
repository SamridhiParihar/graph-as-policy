"""Every Bus must behave the same: the shared tests run on each one."""
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from intervention.bus import InProcBus, make_bus
from intervention.contracts import MessageMaker, Mode, ack_channel
from intervention.contracts.channels import CONTROL, PAUSE, RESUME, STATUS
from intervention.switch import SimpleSwitch


def free_port():
    """A port p with p and p + 1 free."""
    while True:
        with socket.socket() as a, socket.socket() as b:
            a.bind(("127.0.0.1", 0))
            port = a.getsockname()[1]
            try:
                b.bind(("127.0.0.1", port + 1))
                return port
            except OSError:
                continue


@pytest.fixture(params=["inproc", "zmq"])
def bus(request):
    if request.param == "zmq":
        pytest.importorskip("zmq")
        b = make_bus("zmq", host=True, port=free_port())
    else:
        b = make_bus("inproc")
    yield b
    b.close()


@pytest.fixture
def hub_bus():
    pytest.importorskip("zmq")
    b = make_bus("zmq", host=True, port=free_port())
    yield b
    b.close()


def _wait(pred, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.005)
    return False


# ---- shared: the same on every Bus -----------------------------------------
def test_in_order_to_all_subscribers_of_the_channel(bus):
    mk, a, b, other = MessageMaker("t"), [], [], []
    bus.subscribe("status", a.append)
    bus.subscribe("status", b.append)
    bus.subscribe("status/more", other.append)
    for i in range(500):
        bus.publish("status", mk.make("status", "X", {"i": i}))
    assert _wait(lambda: len(a) == 500 and len(b) == 500)
    assert [m.data["i"] for m in a] == [m.seq for m in b] == list(range(500))
    assert other == []


def test_message_arrives_unchanged(bus):
    got = []
    bus.subscribe("c", got.append)
    data = {"text": "é", "none": None, "on": True, "x": 0.1, "list": [1, 2], "in": {"b": b"\0\1"}, "mode": Mode.HUMAN}
    sent = MessageMaker("me").make("c", "T", data)
    bus.publish("c", sent)
    assert _wait(lambda: got)
    assert got[0] == sent


def test_arrays(bus):
    got = []
    bus.subscribe("c", got.append)
    array = np.arange(12, dtype=np.uint8).reshape(3, 4)
    bus.publish("c", MessageMaker("me").make("c", "T", {"a": array, "n": np.float32(0.5)}))
    assert _wait(lambda: got)
    assert np.array_equal(got[0].data["a"], array) and got[0].data["a"].dtype == np.uint8
    assert got[0].data["n"] == 0.5


def test_request_gets_its_own_ack(bus):
    responder = MessageMaker("switch")
    bus.subscribe("control", lambda m: bus.publish(ack_channel("control"), responder.ack(m, info=m.type)))
    replies = {}

    def ask(name):
        cmd = MessageMaker(name).make("control", name)
        replies[name] = bus.request("control", cmd, timeout_s=3.0)
    threads = [threading.Thread(target=ask, args=(f"p{i}",)) for i in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert {n: r.data["info"] for n, r in replies.items()} == {f"p{i}": f"p{i}" for i in range(8)}


def test_request_times_out_without_listener(bus):
    t0 = time.time()
    assert bus.request("control", MessageMaker("panel").make("control", "PAUSE"), timeout_s=0.2) is None
    assert time.time() - t0 < 1.0


def test_bad_subscriber_does_not_kill_bus(bus):
    mk, good = MessageMaker("t"), []
    bus.subscribe("c", lambda m: 1 / 0)
    bus.subscribe("c", good.append)
    for _ in range(2):
        bus.publish("c", mk.make("c", "X"))
    assert _wait(lambda: len(good) == 2)


def test_many_threads_publish(bus):
    got = []
    bus.subscribe("c", got.append)

    def send(name):
        mk = MessageMaker(name)
        for _ in range(100):
            bus.publish("c", mk.make("c", "X"))
    threads = [threading.Thread(target=send, args=(f"s{i}",)) for i in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert _wait(lambda: len(got) == 500)
    for i in range(5):
        assert [m.seq for m in got if m.source == f"s{i}"] == list(range(100))


def test_switch_obeys_commands(bus):
    switch, modes, mk = SimpleSwitch(bus), [], MessageMaker("panel")
    bus.subscribe(STATUS, lambda m: modes.append(m.data["mode"]))
    try:
        for command, mode in ((PAUSE, Mode.PAUSED), (RESUME, Mode.AUTO)):
            reply = bus.request(CONTROL, mk.make(CONTROL, command), 3.0)
            assert reply is not None and reply.data["ok"] and switch.mode is mode
        assert _wait(lambda: modes == ["PAUSED", "AUTO"])
    finally:
        switch.close()


def test_closing_twice_and_publishing_after_is_harmless(bus):
    bus.close()
    bus.close()
    bus.publish("c", MessageMaker("t").make("c", "X"))


def test_factory():
    assert isinstance(make_bus("inproc"), InProcBus)
    with pytest.raises(ValueError):
        make_bus("pigeon")


# ---- ZMQ only ----------------------------------------------------------------
PRESS = """
import sys
from intervention.bus import make_bus
from intervention.contracts import MessageMaker
key = sys.stdin.readline().strip()
bus, mk = make_bus("zmq", port=int(sys.argv[1]), key=key), MessageMaker("panel")
for command in ("PAUSE", "RESUME"):
    print(command, bus.request("control", mk.make("control", command), 5.0).data["ok"])
bus.close()
"""


def test_commands_from_another_program(hub_bus):
    switch, modes = SimpleSwitch(hub_bus), []
    hub_bus.subscribe(STATUS, lambda m: modes.append(m.data["mode"]))
    try:
        out = subprocess.run([sys.executable, "-c", PRESS, str(hub_bus.port)], input=hub_bus.key,
                             capture_output=True, text=True, timeout=60)
        assert out.stdout.split() == ["PAUSE", "True", "RESUME", "True"], out.stderr
        assert _wait(lambda: modes == ["PAUSED", "AUTO"])
    finally:
        switch.close()


def test_wrong_key_gets_nothing_in_or_out(hub_bus):
    import zmq
    with pytest.raises(ConnectionError):
        make_bus("zmq", port=hub_bus.port, key="wrong", connect_timeout_s=0.5)
    got, mk = [], MessageMaker("t")
    hub_bus.subscribe("c", got.append)
    with zmq.Context() as ctx, ctx.socket(zmq.PUB) as pub, ctx.socket(zmq.SUB) as sub:   # no key at all
        pub.linger = 0
        pub.connect(f"tcp://127.0.0.1:{hub_bus.port}")
        sub.connect(f"tcp://127.0.0.1:{hub_bus.port + 1}")
        sub.subscribe(b"")
        for _ in range(10):
            pub.send_multipart([b"c\0", b"x"])
            hub_bus.publish("c", mk.make("c", "X"))
            time.sleep(0.05)
        assert sub.poll(200) == 0
    assert _wait(lambda: len(got) == 10)


def test_nonsense_is_ignored(hub_bus, capsys):
    got = []
    hub_bus.subscribe("c", got.append)
    for payload in (b"", b"\xc1", b"\x01", b"\x80"):
        hub_bus._send(b"c\0", payload)
    hub_bus.publish("c", MessageMaker("t").make("c", "X"))
    assert _wait(lambda: got)
    assert len(got) == 1 and capsys.readouterr().out.count("bad message") == 4


def test_old_commands_are_dropped_while_the_hub_is_away():
    pytest.importorskip("zmq")
    from intervention.bus.zmq import ZmqBus, ZmqHub
    port, mk, got = free_port(), MessageMaker("t"), []
    hub = ZmqHub(port, "key")
    bus = ZmqBus(port, "key")
    try:
        bus.subscribe("c", got.append)
        hub.close()
        time.sleep(0.3)
        for _ in range(5):
            bus.publish("c", mk.make("c", "OLD"))
        assert bus.request("c", mk.make("c", "OLD"), 0.2) is None
        hub = ZmqHub(port, "key")
        assert _wait(lambda: bus.publish("c", mk.make("c", "NEW")) or got, 5.0)   # connects again by itself
        time.sleep(0.2)
        assert {m.type for m in got} == {"NEW"}
    finally:
        bus.close()
        hub.close()


def test_port_taken_is_an_error(hub_bus):
    import zmq
    with pytest.raises(zmq.ZMQError):
        make_bus("zmq", host=True, port=hub_bus.port)
