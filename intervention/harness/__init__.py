"""HarnessAdapter (harness <-> module). base.py = interface; gap.py = GaP."""
from intervention.harness.base import HarnessAdapter
from intervention.harness.gap import GaPAdapter

__all__ = ["GaPAdapter", "HarnessAdapter"]
