"""Drive the arm from this machine, while the run goes on another one.

The run must use ``--bus zmq``. If it is on another machine, open a tunnel first
(8010 + 8011 = bus, 8009 = live pictures):

    ssh -N -L 8010:localhost:8010 -L 8011:localhost:8011 -L 8009:localhost:8009 <server>

Then one of these. The key is the one the run shows; it is asked for, or read
from INTERVENTION_KEY:

    python -m intervention.remote phone              a page with sticks for your phone
    python -m intervention.remote script moves.json  take over, play a file, hand back
    python -m intervention.remote delay              measure the way there and back

Needs only numpy, msgpack and pyzmq.
"""
from __future__ import annotations

import argparse
import getpass
import os
import secrets
import socket
import subprocess
import sys
import threading
import time

from intervention.bus import DEFAULT_PORT, Bus, make_bus
from intervention.contracts.messages import MessageMaker
from intervention.teleop.gamepad import GamepadTeleop, ScriptedGamepad, play
from intervention.teleop.link import SwitchLink
from intervention.teleop.phone import PhoneServer


def measure_delay(bus: Bus, n: int = 200, every_s: float = 0.05) -> list[float]:
    """Seconds there and back through the hub, sorted; lost ones are left out."""
    channel, back, times = f"delay/{secrets.token_hex(4)}", threading.Event(), []
    mk, newest = MessageMaker("delay"), [-1]

    def heard(msg) -> None:
        if msg.seq == newest[0]:
            back.set()
    bus.subscribe(channel, heard)
    for _ in range(n):
        msg = mk.make(channel, "ECHO")
        newest[0] = msg.seq
        back.clear()
        t0 = time.perf_counter()
        bus.publish(channel, msg)
        if back.wait(2.0):
            times.append(time.perf_counter() - t0)
        time.sleep(every_s)
    return sorted(times)


def _my_address() -> str:
    """This machine's address in the Wi-Fi, for the phone. A VPN must not win here."""
    if sys.platform == "darwin":
        for card in ("en0", "en1"):
            out = subprocess.run(["ipconfig", "getifaddr", card], capture_output=True, text=True)
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))             # sends nothing, only picks a network card
            return s.getsockname()[0]
        except OSError:
            return "localhost"


def _show_qr(text: str) -> None:
    try:
        import qrcode                               # optional
    except ImportError:
        return
    qr = qrcode.QRCode(border=2)
    qr.add_data(text)
    qr.print_ascii(invert=True)


def _phone(bus: Bus, args: argparse.Namespace) -> str:
    link = SwitchLink(bus, "phone")
    try:
        server = PhoneServer(link, args.host, args.page_port, None if args.no_view else args.view_url)
    except OSError as exc:
        return f"no page on port {args.page_port}: {exc}"
    host = _my_address() if args.host == "0.0.0.0" else args.host
    address = f"http://{host}:{server.port}/?key={server.key}"
    _show_qr(address)
    print(f"open on the phone (same Wi-Fi): {address}\nCtrl+C = stop", flush=True)
    try:
        while True:
            time.sleep(1)
    finally:
        server.close()


def _script(bus: Bus, args: argparse.Namespace) -> str:
    source = ScriptedGamepad(args.file)
    problem = play(GamepadTeleop(SwitchLink(bus, "script"), source))
    if not problem:
        print("played and handed back")
    return problem


def _delay(bus: Bus, args: argparse.Namespace) -> str:
    times = measure_delay(bus, args.n)
    if not times:
        return "nothing came back"
    ms = [t * 1000 for t in times]
    print(f"there and back, {len(ms)} of {args.n}: median {ms[len(ms) // 2]:.1f} ms, "
          f"99 % {ms[int(len(ms) * 0.99)]:.1f} ms, worst {ms[-1]:.1f} ms")
    return ""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Drive the arm of a run that uses --bus zmq.")
    ap.add_argument("--bus-port", type=int, default=DEFAULT_PORT, metavar="PORT", help="this port and the next one")
    sub = ap.add_subparsers(dest="what", required=True)
    phone = sub.add_parser("phone", help="a page with sticks for your phone")
    phone.add_argument("--host", default="0.0.0.0", help="0.0.0.0: every device in the network can try to open it")
    phone.add_argument("--page-port", type=int, default=8020, metavar="PORT")
    phone.add_argument("--view-url", default="http://localhost:8009", help="live view to take pictures from")
    phone.add_argument("--no-view", action="store_true", help="no pictures on the phone")
    phone.set_defaults(run=_phone)
    script = sub.add_parser("script", help="take over, play a file, hand back")
    script.add_argument("file")
    script.set_defaults(run=_script)
    delay = sub.add_parser("delay", help="measure the way there and back")
    delay.add_argument("-n", type=int, default=200)
    delay.set_defaults(run=_delay)
    args = ap.parse_args(argv)

    key = os.environ.get("INTERVENTION_KEY") or getpass.getpass("key from the run (stays hidden): ").strip()
    problem = ""
    try:
        bus = make_bus("zmq", port=args.bus_port, key=key)
        try:
            problem = args.run(bus, args)
        finally:
            bus.close()
    except KeyboardInterrupt:
        pass
    except (ConnectionError, OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        problem = str(exc) or repr(exc)
    if problem:
        sys.exit(problem)


if __name__ == "__main__":
    main()
