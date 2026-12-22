"""The web page's buttons and keys: only with the secret key, and only sane requests."""
import json
import urllib.error
import urllib.request

import pytest

from intervention.bus import InProcBus
from intervention.contracts import Mode
from intervention.robot import LiberoRobotAdapter
from intervention.run import parse_args
from intervention.switch import SimpleSwitch
from intervention.teleop import WebTeleop
from intervention.tests.fakes import FakeEnv
from intervention.view import WebView


@pytest.fixture
def rig():
    bus = InProcBus()
    switch = SimpleSwitch(bus)
    robot = LiberoRobotAdapter(FakeEnv(), switch)
    switch.attach_robot(robot)
    teleop = WebTeleop(bus, lambda: {"mode": switch.mode.value}, key="right")
    view = WebView(robot, bus, port=0, teleop=teleop)
    yield view, switch, bus, robot
    view.close()
    switch.close()
    bus.close()


def _post(view, path, body, key="right"):
    base = view.address.split("/?")[0]
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    request = urllib.request.Request(base + path, data, {"X-Key": key} if key else {})
    try:
        with urllib.request.urlopen(request, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        return exc.code, None


def test_buttons(rig):
    view, switch, *_ = rig
    assert view.address.endswith("/?key=right")
    assert _post(view, "/command", {"command": "TAKEOVER"}) == (200, {"ok": True, "why": "", "mode": "HUMAN"})
    status, reply = _post(view, "/command", {"command": "RESUME"})
    assert status == 200 and not reply["ok"] and "hand back" in reply["why"]
    assert _post(view, "/command", {"command": "HANDBACK"})[1]["mode"] == "AUTO"


@pytest.mark.parametrize("key", [None, "", "wrong", "r\u00edght"])
def test_nothing_works_without_the_key(rig, key):
    view, switch, *_ = rig
    for path, body in (("/command", {"command": "PAUSE"}), ("/move", {"drive": True}), ("/state", {})):
        assert _post(view, path, body, key)[0] == 403
    assert switch.mode is Mode.AUTO


def test_bad_requests(rig):
    view = rig[0]
    for path, body in (("/command", {"command": "EXPLODE"}), ("/command", {}), ("/command", [1]), ("/move", b"{"),
                       ("/move", [1]), ("/move", {"up": "x"}), ("/move", b"1" * 5000)):
        assert _post(view, path, body)[0] == 400
    assert _post(view, "/other", {})[0] == 404
    assert _post(view, "/state", {})[0] == 200


def test_view_only_page_takes_no_commands(rig):
    _, switch, bus, robot = rig
    view = WebView(robot, bus, port=0)
    assert "key" not in view.address
    assert _post(view, "/command", {"command": "PAUSE"})[0] == 404 and switch.mode is Mode.AUTO
    view.close()


def test_setting():
    assert parse_args(["g", "s/0", "out"]).teleop == "none"
    with pytest.raises(SystemExit):
        parse_args(["g", "s/0", "out", "--teleop", "web", "--no-takeover"])
