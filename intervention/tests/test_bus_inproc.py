import threading
import time

from intervention.bus import InProcBus, make_bus
from intervention.contracts import MessageMaker, ack_channel


def _collect(bus, channel):
    got, ev = [], threading.Event()

    def cb(m):
        got.append(m)
        ev.set()
    bus.subscribe(channel, cb)
    return got, ev


def _wait(pred, timeout=1.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.005)
    return False


def test_factory():
    assert isinstance(make_bus("inproc"), InProcBus)


def test_publish_in_order_to_all_subscribers():
    bus, mk = InProcBus(), MessageMaker("t")
    a, _ = _collect(bus, "status")
    b, _ = _collect(bus, "status")
    other, _ = _collect(bus, "other")
    for i in range(50):
        bus.publish("status", mk.make("status", "X", {"i": i}))
    assert _wait(lambda: len(a) == 50 and len(b) == 50)
    assert [m.data["i"] for m in a] == list(range(50))
    assert [m.seq for m in b] == list(range(50))
    assert other == []
    bus.close()


def test_request_gets_ack():
    bus = InProcBus()
    responder = MessageMaker("switch")
    bus.subscribe("control", lambda m: bus.publish(ack_channel("control"), responder.ack(m, info="ok")))
    panel = MessageMaker("panel")
    cmd = panel.make("control", "PAUSE")
    reply = bus.request("control", cmd, timeout_s=1.0)
    assert reply is not None and reply.data["ok"] and reply.data["ack_of"] == cmd.seq
    bus.close()


def test_request_times_out_without_listener():
    bus = InProcBus()
    t0 = time.time()
    assert bus.request("control", MessageMaker("panel").make("control", "PAUSE"), timeout_s=0.1) is None
    assert time.time() - t0 < 0.5
    bus.close()


def test_bad_subscriber_does_not_kill_bus():
    bus, mk = InProcBus(), MessageMaker("t")
    bus.subscribe("c", lambda m: 1 / 0)
    good, _ = _collect(bus, "c")
    bus.publish("c", mk.make("c", "X"))
    bus.publish("c", mk.make("c", "X"))
    assert _wait(lambda: len(good) == 2)
    bus.close()
