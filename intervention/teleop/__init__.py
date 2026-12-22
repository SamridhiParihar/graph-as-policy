"""Teleop devices. base.py = interfaces; web.py = keys + buttons on the live-view page;
gamepad.py = sticks (from a file or a phone); phone.py = the phone's page."""
from intervention.teleop.base import GamepadSource, TeleopDevice
from intervention.teleop.gamepad import GamepadTeleop, PhoneGamepad, ScriptedGamepad
from intervention.teleop.link import SwitchLink
from intervention.teleop.web import WebTeleop

__all__ = ["GamepadSource", "GamepadTeleop", "PhoneGamepad", "ScriptedGamepad", "SwitchLink",
           "TeleopDevice", "WebTeleop"]
