"""Every interface and contract imports cleanly."""


def test_imports():
    from intervention.bus import Bus, InProcBus, make_bus  # noqa: F401
    from intervention.contracts import Message, Mode
    from intervention.harness import HarnessAdapter
    from intervention.panel import ControlPanel
    from intervention.recorder import EpisodeWriter
    from intervention.resume import ResumePolicy
    from intervention.robot import LiberoRobotAdapter, RobotAdapter  # noqa: F401
    from intervention.switch import SimpleSwitch, Switch  # noqa: F401
    from intervention.teleop import GamepadSource, TeleopDevice
    from intervention.view import LiveView, WebView  # noqa: F401
    import intervention.run  # noqa: F401

    assert Mode.AUTO == "AUTO"
    assert Message(channel="c", type="T", seq=0, t=0.0, source="s").version == 1
    assert all(c is not None for c in (Bus, HarnessAdapter, ControlPanel, EpisodeWriter,
               ResumePolicy, RobotAdapter, Switch, GamepadSource, TeleopDevice))
