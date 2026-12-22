"""TerminalPanel driven through a fake terminal (pty)."""
import os
import pty
import select
import time

from intervention.bus import InProcBus
from intervention.contracts import Mode
from intervention.harness import GaPAdapter
from intervention.panel import TerminalPanel
from intervention.switch import SimpleSwitch


def _screen_until(fd, text, timeout=3.0):
    out, end = "", time.time() + timeout
    while text not in out and time.time() < end:
        if select.select([fd], [], [], 0.05)[0]:
            out += os.read(fd, 4096).decode(errors="ignore")
    return out


def test_keys_pause_resume_and_status_line():
    human, term = pty.openpty()
    bus = InProcBus()
    sw = SimpleSwitch(bus, hold_hz=0)
    panel = TerminalPanel(bus, tty_path=os.ttyname(term))
    gap = GaPAdapter(bus)

    gap.node_started("pick.grasp")
    assert "node: pick.grasp" in _screen_until(human, "pick.grasp")
    os.write(human, b"p")
    assert "PAUSE ✅" in _screen_until(human, "PAUSE ✅") and sw.mode is Mode.PAUSED
    os.write(human, b"r")
    assert "RESUME ✅" in _screen_until(human, "RESUME ✅") and sw.mode is Mode.AUTO
    gap.node_finished("pick.grasp", False, "slipped")
    assert "failed: pick.grasp: slipped" in _screen_until(human, "slipped")

    sw.close()
    panel.close()
    bus.close()


def test_no_reply_shows_a_cross():
    human, term = pty.openpty()
    bus = InProcBus()                       # nobody listens on "control"
    panel = TerminalPanel(bus, tty_path=os.ttyname(term), ack_timeout_s=0.1)
    assert panel.send("PAUSE") is False
    assert "PAUSE ❌" in _screen_until(human, "PAUSE ❌")
    panel.close()
    bus.close()
