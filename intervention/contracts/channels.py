"""Every Bus channel (topic) name and the message types sent on it.

One place for all names, so a typo cannot silently create a new, empty
channel. When a part needs a new channel or message type, add it here.
"""
from __future__ import annotations

from intervention.contracts.messages import ack_channel

# ---- control: panel -> Switch (commands, each answered with an ACK) --------
CONTROL = "control"
CONTROL_ACK = ack_channel(CONTROL)        # Switch -> panel: "got it"
PAUSE = "PAUSE"                           # AUTO -> PAUSED
RESUME = "RESUME"                         # PAUSED -> AUTO (nobody drove)
TAKEOVER = "TAKEOVER"                     # AUTO / PAUSED -> HUMAN
HANDBACK = "HANDBACK"                     # HUMAN -> AUTO, or -> RESYNC if the human must choose where to go on
CONTINUE = "CONTINUE"                     # RESYNC -> AUTO; data: choice (an id from STATE)

# ---- teleop: device -> Switch (stream: a newer Move replaces the older one) --
TELEOP = "teleop"
MOVE = "MOVE"                             # data: see contracts/move.py, plus clock: the newest one from STATE

# ---- switch state: Switch -> teleop devices (stream, repeated all the time) --
SWITCH_STATE = "switch_state"
STATE = "STATE"                           # data: clock (the Switch's own), mode, driven, ready, gripper;
                                          # in RESYNC also: choices, warning, and suggestion
                                          # (thinking, automatic, choice, reason) if the policy makes one

# ---- status: Switch -> anyone (stream) --------------------------------------
STATUS = "status"
MODE = "MODE"                             # data: mode, prev, reason

# ---- status: harness adapter -> anyone (stream) -----------------------------
NODE_STARTED = "NODE_STARTED"             # data: node_id
NODE_FINISHED = "NODE_FINISHED"           # data: node_id, success, error (both empty: it was stopped)
NODE_RESTARTED = "NODE_RESTARTED"         # data: node_id (starts again after a hand-back)

# ---- status: Switch -> anyone, after a hand-back ----------------------------
CONTINUED = "CONTINUED"                   # data: choice (see contracts/resume.py), who, choices: all there were,
                                          # suggestion: as in STATE or None, robot: its state just then
