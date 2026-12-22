"""ControlPanel. base.py = interface; terminal.py = keys; scripted.py = automatic tests."""
from intervention.panel.base import ControlPanel
from intervention.panel.scripted import ScriptedPanel
from intervention.panel.terminal import TerminalPanel

__all__ = ["ControlPanel", "ScriptedPanel", "TerminalPanel"]
