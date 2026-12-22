"""Switch: who drives the arm. base.py = interface; simple.py = AUTO/PAUSED + hold."""
from intervention.switch.base import Switch
from intervention.switch.simple import SimpleSwitch

__all__ = ["SimpleSwitch", "Switch"]
