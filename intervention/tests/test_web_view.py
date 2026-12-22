import threading
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

from intervention.bus import InProcBus
from intervention.contracts import Mode
from intervention.robot import HoldProbe, LiberoRobotAdapter
from intervention.run import parse_args
from intervention.switch import SimpleSwitch
from intervention.tests.fakes import FakeEnv
from intervention.view import WebView


def _picture():
    """Red top half, stored upside down like the simulator does."""
    img = np.zeros((64, 96, 3), dtype=np.uint8)
    img[32:] = (255, 0, 0)
    return img


class CameraEnv(FakeEnv):
    """cameras_on: every sim step puts pictures in the obs. Off: only `sim.render` draws."""

    camera_names = ["agentview", "robot0_eye_in_hand"]
    _render_width, _render_height = 96, 64

    def __init__(self):
        super().__init__()
        self.cameras_on = True
        self.renders = 0
        self.draw_threads = set()
        raw_step = self.handle.step

        def step(action):
            obs, *rest = raw_step(action)
            if self.cameras_on:
                obs.update({f"{c}_image": _picture() for c in self.camera_names},
                           agentview_depth=np.zeros((64, 96, 1)))
            return (obs, *rest)
        self.handle.step = step
        self.handle.env.sim.render = self._render

    def _render(self, camera_name, width, height, depth):
        self.renders += 1
        self.draw_threads.add(threading.get_ident())
        return _picture()

    def move(self):
        """One raw sim step, like the real env's move methods do."""
        self._current_obs, *_ = self.handle.step(np.zeros(8))


@pytest.fixture
def rig():
    env, bus = CameraEnv(), InProcBus()
    switch = SimpleSwitch(bus, hold_hz=100)
    robot = LiberoRobotAdapter(env, switch)
    switch.attach_robot(HoldProbe(robot))
    view = WebView(robot, bus, port=0, max_fps=50)
    yield env, switch, robot, view
    view.close()
    switch.close()
    bus.close()


def _get(view, path="/", timeout=5):
    with urllib.request.urlopen(view.address + path, timeout=timeout) as r:
        return r.status, r.headers, r.read()


def test_env_pictures_upright_no_copy_no_extra_drawing(rig):
    env, _, robot, _ = rig
    env.move()
    images = robot.get_images()
    assert list(images) == ["agentview", "robot0_eye_in_hand"]       # depth is left out
    assert tuple(images["agentview"][0, 0]) == (255, 0, 0)           # red half is on top
    assert np.shares_memory(images["agentview"], env._current_obs["agentview_image"])
    assert robot.get_images() is images
    env.move()
    assert robot.get_images() is not images
    assert env.renders == 0


def test_cameras_off_draws_only_while_watched_and_not_too_often(rig):
    env, _, robot, _ = rig
    env.move()
    env.cameras_on = False
    env.move()
    assert env.renders == 0 and robot._ia_images == {}               # nobody watches
    robot.get_images()                                               # somebody watches now
    robot._ia_drawn_at = 0.0
    for _ in range(20):
        env.move()
    assert env.renders == 2                                          # one picture per camera
    assert tuple(robot.get_images()["agentview"][0, 0]) == (255, 0, 0)


def test_empty_picture_after_camera_is_switched_on_is_ignored(rig):
    env, _, robot, _ = rig
    robot._after_step({"agentview_image": np.zeros((64, 96, 3))})    # float placeholder
    assert robot.get_images() == {}


def test_drawing_error_never_reaches_the_harness(rig, capsys):
    env, _, robot, _ = rig
    env.cameras_on = False
    env.handle.env.sim.render = None
    robot.get_images()
    env.move()
    env.move()
    assert capsys.readouterr().out.count("no live picture") == 1


def test_page_and_picture(rig):
    env, view = rig[0], rig[3]
    env.move()
    assert b"<img" in _get(view)[2]
    status, headers, body = _get(view, "/frame.jpg?seen=0")
    assert status == 200 and headers["X-Seq"] == "1" and headers["X-Mode"] == "AUTO"
    img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (64, 192, 3)                                 # two cameras side by side
    b, g, r = img[28, 90]
    assert r > 200 and b < 60 and g < 60                             # colours not swapped
    with pytest.raises(urllib.error.HTTPError):
        _get(view, "/other")


def test_nothing_encoded_without_a_viewer_or_a_new_picture(rig):
    env, _, _, view = rig
    for _ in range(5):
        env.move()
        time.sleep(0.03)
    assert view.seq == 0
    _get(view, "/frame.jpg?seen=0")
    assert _get(view, "/frame.jpg?seen=1")[0] == 204                 # arm did not move
    assert view.seq == 1


def test_stays_live_while_paused_and_only_the_harness_thread_draws(rig):
    env, switch, robot, view = rig
    env.cameras_on = False                                           # as in the middle of a move
    switch.set_mode(Mode.PAUSED)
    harness = threading.Thread(target=robot._step_once)
    harness.start()
    seen, modes = 0, set()
    for _ in range(5):
        status, headers, _ = _get(view, f"/frame.jpg?seen={seen}")
        assert status == 200 and int(headers["X-Seq"]) != seen
        seen = int(headers["X-Seq"])
        modes.add(headers["X-Mode"])
    assert modes == {"PAUSED"}
    assert env.draw_threads == {harness.ident}
    switch.set_mode(Mode.AUTO)
    harness.join(timeout=2)
    assert not harness.is_alive()


def test_view_never_waits_for_the_sim_lock(rig):
    env, _, robot, view = rig
    env.move()
    with robot._ia_lock:                                             # a long move is running
        assert _get(view, "/frame.jpg?seen=0", timeout=1)[0] == 200


def test_max_fps(rig):
    env, _, robot, _ = rig
    view = WebView(robot, port=0, max_fps=10)
    seen, end = 0, time.monotonic() + 1.0
    while time.monotonic() < end:
        env.move()
        new = view.next_jpeg(seen)
        seen = new[0] if new else seen
    view.close()
    assert 5 <= view.seq <= 12


def test_port_taken_and_close_twice(rig):
    _, _, robot, view = rig
    port = int(view.address.rsplit(":", 1)[1])
    with pytest.raises(OSError):
        WebView(robot, port=port)
    view.close()
    view.close()
    WebView(robot, port=port).close()                                # port is free again


def test_view_setting():
    assert parse_args(["g", "s/0", "out"]).view == "none"
    assert parse_args(["g", "s/0", "out", "--view", "web"]).view_port == 8009
    with pytest.raises(SystemExit):
        parse_args(["g", "s/0", "out", "--view", "web", "--no-takeover"])
