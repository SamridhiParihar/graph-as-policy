"""Bus: how parts talk. base.py = interface; inproc.py (more later: tcp, zmq)."""
from intervention.bus.base import Bus
from intervention.bus.factory import make_bus
from intervention.bus.inproc import InProcBus

__all__ = ["Bus", "InProcBus", "make_bus"]
