"""How fast is each Bus? Prints one table; needs no robot, sim or GPU.

    uv run --frozen python -m intervention.bus.benchmark

send       time the sender is busy with one `publish`
one way    `publish` until the listener has the message (same program)
command    `request` until its ACK is back; "2 programs" = the answer comes from
           another program, as with a panel in a second terminal
burst      messages per second when sent as fast as possible
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time

from intervention.bus import DEFAULT_PORT, Bus, make_bus
from intervention.contracts.messages import MessageMaker, ack_channel
from intervention.contracts.move import Move

DATA = Move(right=0.5, up=-0.25, drive=True).to_dict()    # the message sent most often


def _summary(seconds: list[float]) -> str:
    s = sorted(seconds)
    return f"{s[len(s) // 2] * 1e3:.3f} / {s[int(len(s) * 0.99)] * 1e3:.3f}"


def _answer(bus: Bus, channel: str) -> None:
    mk = MessageMaker("answerer")
    bus.subscribe(channel, lambda m: bus.publish(ack_channel(channel), mk.ack(m)))


def one_way(bus: Bus, n: int) -> tuple[str, str]:
    mk, sent, arrived, done = MessageMaker("bench"), [], [], threading.Event()

    def listener(_msg) -> None:
        arrived.append(time.perf_counter())
        if len(arrived) == n:
            done.set()
    bus.subscribe("bench/one_way", listener)
    busy = []
    for _ in range(n):
        msg = mk.make("bench/one_way", "MOVE", DATA)
        t0 = time.perf_counter()
        bus.publish("bench/one_way", msg)
        busy.append(time.perf_counter() - t0)
        sent.append(t0)
        time.sleep(0.002)
    if not done.wait(5.0):
        raise RuntimeError(f"only {len(arrived)} of {n} messages arrived")
    return _summary(busy), _summary([b - a for a, b in zip(sent, arrived)])


def commands(bus: Bus, channel: str, n: int) -> str:
    mk, took = MessageMaker("bench"), []
    for _ in range(n):
        t0 = time.perf_counter()
        if bus.request(channel, mk.make(channel, "PAUSE"), 5.0) is None:
            raise RuntimeError("no answer")
        took.append(time.perf_counter() - t0)
    return _summary(took[1:])                     # the first one also sets up the reply channel


def burst(bus: Bus, n: int = 5000) -> str:
    mk, done, count = MessageMaker("bench"), threading.Event(), 0

    def listener(_msg) -> None:
        nonlocal count
        count += 1
        if count == n:
            done.set()
    bus.subscribe("bench/burst", listener)
    msgs = [mk.make("bench/burst", "MOVE", DATA) for _ in range(n)]
    t0 = time.perf_counter()
    for msg in msgs:
        bus.publish("bench/burst", msg)
    if not done.wait(10.0):
        return f"lost {n - count} of {n}"
    return f"{n / (time.perf_counter() - t0):,.0f}/s"


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare the speed of the Bus versions.")
    ap.add_argument("-n", type=int, default=1000, help="messages per measurement")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="zmq: this port and the next one")
    ap.add_argument("--answer", action="store_true", help=argparse.SUPPRESS)      # the second program
    args = ap.parse_args()
    if args.n < 2:
        ap.error("-n must be at least 2")
    if args.answer:
        bus = make_bus("zmq", port=args.port, key=sys.stdin.readline().strip())
        _answer(bus, "bench/far")
        print("ready", flush=True)
        sys.stdin.read()                          # until the first program is done
        bus.close()
        return

    print(f"{args.n} messages each; times in ms: half are faster than the first number, 99% than the second")
    row = "{:<8}{:>16}{:>18}{:>18}{:>22}{:>14}"
    print(row.format("bus", "send", "one way", "command", "command 2 programs", "burst"))
    for kind in ("inproc", "zmq"):
        bus = make_bus("zmq", host=True, port=args.port) if kind == "zmq" else make_bus(kind)
        try:
            busy, way = one_way(bus, args.n)
            _answer(bus, "bench/near")
            near, far = commands(bus, "bench/near", args.n), "-"
            if kind == "zmq":
                with subprocess.Popen([sys.executable, "-m", "intervention.bus.benchmark", "--answer",
                                       "--port", str(args.port)], text=True,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE) as other:
                    other.stdin.write(bus.key + "\n")
                    other.stdin.flush()
                    if other.stdout.readline().strip() != "ready":
                        raise RuntimeError("the second program did not start")
                    far = commands(bus, "bench/far", args.n)
                    other.stdin.close()
            print(row.format(kind, busy, way, near, far, burst(bus)), flush=True)
        finally:
            bus.close()


if __name__ == "__main__":
    main()
