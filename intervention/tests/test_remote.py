"""Driving from another program: sticks, scripts, the phone page, lost and slow connections."""
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest

from intervention.bus import make_bus
from intervention.contracts import Mode
from intervention.remote import measure_delay
from intervention.robot import HoldProbe, LiberoRobotAdapter
from intervention.switch import SimpleSwitch
from intervention.teleop import GamepadTeleop, ScriptedGamepad, SwitchLink
from intervention.teleop.gamepad import play, to_move
from intervention.teleop.phone import PhoneServer
from intervention.tests.test_bus import free_port
from intervention.tests.test_stop_in_move import _wait
from intervention.tests.test_takeover import DriveEnv, _in_move


class Tunnel:
    """Plays the SSH tunnel: forwards one port, and can hold everything back for a while."""

    def __init__(self, to_port):
        self._open = threading.Event()
        self._open.set()
        self._to = to_port
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.port = self._listener.getsockname()[1]
        self._socks = []
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                a, _ = self._listener.accept()
                b = socket.create_connection(("127.0.0.1", self._to))
            except OSError:
                return
            self._socks += [a, b]
            for x, y in ((a, b), (b, a)):
                threading.Thread(target=self._pump, args=(x, y), daemon=True).start()

    def _pump(self, src, dst):
        try:
            while data := src.recv(65536):
                self._open.wait()
                dst.sendall(data)
        except OSError:
            pass

    def stall(self):
        self._open.clear()

    def go_on(self):
        self._open.set()

    def close(self):
        self.go_on()
        self._listener.close()
        for s in self._socks:
            s.close()


@pytest.fixture(params=["inproc", "zmq"])
def rig(request):
    """The robot's side (bus) and the human's side (far): on zmq two separate connections."""
    if request.param == "zmq":
        pytest.importorskip("zmq")
        bus = make_bus("zmq", host=True, port=free_port())
        far = make_bus("zmq", port=bus.port, key=bus.key)
    else:
        bus = far = make_bus("inproc")
    env = DriveEnv()
    switch = SimpleSwitch(bus, hold_hz=200)
    robot = LiberoRobotAdapter(env, switch)
    probe = HoldProbe(robot)
    switch.attach_robot(probe)
    mk_link = SwitchLink(far, "test")
    r = SimpleNamespace(env=env, bus=bus, far=far, switch=switch, robot=robot, link=mk_link,
                        send=lambda command: {"ok": mk_link.command(command)[0]})
    assert _wait_ok(lambda: mk_link.state()["online"])
    yield r
    switch.close()
    if far is not bus:
        far.close()
    bus.close()


def _wait_ok(pred, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.005)
    return False


def _script(tmp_path, parts):
    path = tmp_path / "moves.json"
    path.write_text(json.dumps(parts))
    return path


# ---- sticks ------------------------------------------------------------------
def test_sticks_to_move():
    m = to_move({"left": [1, -1], "right": [1, 1], "drive": True, "gripper": 1})
    assert (m.right, m.away, m.turn, m.up, m.gripper, m.drive) == (1, -1, -1, 1, 1, True)
    assert not to_move({"left": [0.1, -0.1], "drive": True}).moving      # a resting thumb
    assert 0 < to_move({"left": [0.5, 0], "drive": True}).right < 0.5    # precise near the middle
    assert not to_move({"left": [1, 0]}).moving
    for bad in ({"left": [1]}, {"left": 3}, {"left": ["x", 0]}, {"right": [0, float("nan")]}):
        with pytest.raises((ValueError, TypeError)):
            to_move(bad)


def test_bad_scripts_are_found_before_driving(tmp_path):
    for parts in ([], {}, [{"left": [1, 0]}], [{"seconds": 0}], [{"seconds": 1, "lefft": [1, 0]}],
                  [{"seconds": 1, "left": [1]}]):
        with pytest.raises((ValueError, KeyError, TypeError)):
            ScriptedGamepad(_script(tmp_path, parts))


def test_example_script_is_fine():
    ScriptedGamepad("examples/intervention/gamepad_up_side_down.json")


# ---- a script drives ---------------------------------------------------------
def test_script_takes_over_drives_and_hands_back(tmp_path, rig):
    result = []
    t = threading.Thread(target=lambda: result.append(rig.robot.stream_joint_trajectory([1])), daemon=True)
    t.start()
    _wait(lambda: rig.env._sim_step_count >= 10)
    source = ScriptedGamepad(_script(tmp_path, [{"seconds": 0.4, "right": [0, 1]}, {"seconds": 0.2, "gripper": 0}]))
    start = rig.env.joints
    assert play(GamepadTeleop(rig.link, source)) == ""
    assert rig.switch.mode is Mode.AUTO and rig.switch.drive_ticks > 5
    assert rig.env.joints[2] > start[2] + 0.005 and rig.env._gripper_fraction == 0.0
    assert rig.switch.dropped_moves == 0
    t.join(3.0)


def test_script_stops_when_somebody_pauses(tmp_path, rig):
    t, _ = _in_move(rig)
    source = ScriptedGamepad(_script(tmp_path, [{"seconds": 5, "left": [1, 0]}]))
    out = []
    p = threading.Thread(target=lambda: out.append(play(GamepadTeleop(rig.link, source))), daemon=True)
    p.start()
    _wait(lambda: rig.switch.drive_ticks > 5)
    rig.switch.set_mode(Mode.PAUSED)
    p.join(3.0)
    assert out and "PAUSED" in out[0] and rig.switch.mode is Mode.PAUSED


# ---- the phone page ------------------------------------------------------------
@pytest.fixture
def phone(rig):
    server = PhoneServer(rig.link, "127.0.0.1", 0, key="right")
    yield server
    server.close()


def _post(server, path, body, key="right"):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{server.port}{path}", data, {"X-Key": key} if key else {})
    try:
        with urllib.request.urlopen(request, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        return exc.code, None


def test_phone_takes_over_drives_and_hands_back(rig, phone):
    result = []
    t = threading.Thread(target=lambda: result.append(rig.robot.stream_joint_trajectory([1])), daemon=True)
    t.start()
    _wait(lambda: rig.env._sim_step_count >= 10)
    assert _post(phone, "/command", {"command": "TAKEOVER"})[1]["ok"]
    _wait(lambda: _post(phone, "/state", {})[1].get("ready"))
    start, state = rig.env.joints, _post(phone, "/state", {})[1]
    for _ in range(8):
        state = _post(phone, "/sticks", {"left": [1, 0], "drive": True, "clock": state["clock"]})[1]
        time.sleep(0.03)
    _post(phone, "/sticks", {"drive": False, "clock": state["clock"]})
    assert rig.env.joints[0] > start[0] + 0.005
    refused = _post(phone, "/command", {"command": "RESUME"})[1]
    assert not refused["ok"] and "hand back" in refused["why"]
    assert _post(phone, "/command", {"command": "HANDBACK"})[1]["ok"] and rig.switch.mode is Mode.AUTO
    t.join(3.0)


@pytest.mark.parametrize("key", [None, "", "wrong"])
def test_phone_needs_the_key(rig, phone, key):
    for path in ("/command", "/sticks", "/state"):
        assert _post(phone, path, {"command": "PAUSE"}, key)[0] == 403
    for path in ("/", "/frame.jpg?seen=0"):
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(f"http://127.0.0.1:{phone.port}{path}", timeout=5)
        assert e.value.code == 403
    assert rig.switch.mode is Mode.AUTO


def test_phone_bad_requests(phone):
    for path, body in (("/command", {"command": "EXPLODE"}), ("/command", [1]), ("/sticks", b"{"), ("/sticks", [1]),
                       ("/sticks", {"left": [1]}), ("/sticks", b"1" * 5000)):
        assert _post(phone, path, body)[0] == 400
    assert _post(phone, "/other", {})[0] == 404


def test_phone_shows_the_live_view(rig):
    from intervention.view import WebView
    images = {"cam": np.zeros((8, 8, 3), np.uint8)}
    view = WebView(SimpleNamespace(get_images=lambda: images), rig.bus, port=0)
    server = PhoneServer(rig.link, "127.0.0.1", 0, view.address, key="right")
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{server.port}/frame.jpg?seen=0&key=right", timeout=5) as r:
            assert r.status == 200 and r.read(2) == b"\xff\xd8" and r.headers["X-Seq"] == "1"
        view.close()
        assert server.picture(0)[0] == 503
    finally:
        view.close()
        server.close()


# ---- the connection ------------------------------------------------------------
@pytest.fixture
def tunnelled():
    """Like rig on zmq, but the human's side goes through a Tunnel that can stall."""
    pytest.importorskip("zmq")
    from intervention.bus.zmq import ZmqBus
    bus = make_bus("zmq", host=True, port=free_port())
    tunnels = [Tunnel(bus.port), Tunnel(bus.port + 1)]
    far = object.__new__(ZmqBus)
    connect, ports = ZmqBus._socket, iter([t.port for t in tunnels])

    def through_tunnel(self, kind):
        sock = connect(self, kind)
        real, port = sock.connect, next(ports)
        return _Redirect(sock, lambda address: real(f"tcp://127.0.0.1:{port}"))
    ZmqBus._socket = through_tunnel
    try:
        ZmqBus.__init__(far, bus.port, bus.key)
    finally:
        ZmqBus._socket = connect
    env, switch = DriveEnv(), SimpleSwitch(bus, hold_hz=200)
    robot = LiberoRobotAdapter(env, switch)
    probe = HoldProbe(robot)
    switch.attach_robot(probe)
    link = SwitchLink(far, "test")
    assert _wait_ok(lambda: link.state()["online"])
    yield SimpleNamespace(env=env, switch=switch, robot=robot, link=link, tunnels=tunnels,
                          send=lambda command: {"ok": link.command(command)[0]})
    switch.close()
    for t in tunnels:
        t.close()
    far.close()
    bus.close()


def _Redirect(sock, connect):
    sock.__dict__["connect"] = connect
    return sock


def test_moves_stuck_in_the_tunnel_never_drive(tunnelled):
    from intervention.contracts import Move
    rig = tunnelled
    _in_move(rig)
    go = Move(right=1.0, drive=True)
    for _ in range(10):
        rig.link.send_move(go, rig.link.state()["clock"])
        time.sleep(0.03)
    assert rig.switch.drive_ticks > 0 and rig.switch.dropped_moves == 0
    rig.tunnels[0].stall()                          # the way to the robot is stuck
    for _ in range(15):
        rig.link.send_move(go, rig.link.state()["clock"])
        time.sleep(0.03)
    time.sleep(0.4)
    ticks, joints = rig.switch.drive_ticks, rig.env.joints
    rig.tunnels[0].go_on()                          # now all of them arrive at once
    assert _wait_ok(lambda: rig.switch.dropped_moves > 5)
    time.sleep(0.2)
    assert rig.switch.drive_ticks == ticks and np.allclose(rig.env.joints, joints, atol=1e-6)
    n = rig.switch.drive_ticks
    for _ in range(10):                             # and driving works again
        rig.link.send_move(go, rig.link.state()["clock"])
        time.sleep(0.03)
    assert rig.switch.drive_ticks > n


def test_arm_stops_when_the_human_no_longer_hears_the_robot(tunnelled):
    from intervention.contracts import Move
    rig = tunnelled
    _in_move(rig)
    rig.tunnels[1].stall()                          # the way back is stuck: the human steers blind
    time.sleep(0.4)
    n = rig.switch.drive_ticks
    for _ in range(20):
        rig.link.send_move(Move(right=1.0, drive=True), rig.link.state()["clock"])
        time.sleep(0.03)
    assert rig.switch.drive_ticks == n and rig.switch.dropped_moves > 5
    assert _wait_ok(lambda: not rig.link.state()["online"])


def test_measure_delay(rig):
    times = measure_delay(rig.far, 10, 0.0)
    assert len(times) == 10 and times[-1] < 1.0


def test_program_from_the_command_line(rig, tmp_path):
    if rig.far is rig.bus:
        pytest.skip("needs zmq")
    out = subprocess.run([sys.executable, "-m", "intervention.remote", "--bus-port", str(rig.bus.port), "delay", "-n", "5"],
                         env={**os.environ, "INTERVENTION_KEY": rig.bus.key}, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and "5 of 5" in out.stdout, out.stderr
