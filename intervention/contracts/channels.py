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

# ---- status: Switch -> anyone (stream) --------------------------------------
STATUS = "status"
MODE = "MODE"                             # data: mode, prev, reason

# ---- status: harness adapter -> anyone (stream) -----------------------------
NODE_STARTED = "NODE_STARTED"             # data: node_id
NODE_FINISHED = "NODE_FINISHED"           # data: node_id, success, error
