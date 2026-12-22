"""Who is in charge of the arm."""
from __future__ import annotations

from enum import Enum


class Mode(str, Enum):
    AUTO = "AUTO"        # harness drives, moves pass straight through
    PAUSED = "PAUSED"    # nobody drives, Switch actively holds the arm
    HUMAN = "HUMAN"      # teleop drives, harness waits
    RESYNC = "RESYNC"    # after hand-back: resume policy picks the node to continue from
