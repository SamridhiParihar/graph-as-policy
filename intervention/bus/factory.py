"""Pick a Bus by name (one setting: inproc | zmq)."""
from __future__ import annotations

from intervention.bus.base import Bus

KINDS = ("inproc", "zmq")
DEFAULT_PORT = 8010           # zmq: this port and the next one


def make_bus(kind: str = "inproc", **kwargs) -> Bus:
    if kind == "inproc":
        from intervention.bus.inproc import InProcBus
        return InProcBus(**kwargs)
    if kind == "zmq":
        try:
            import zmq  # noqa: F401 - optional, only this Bus needs it
        except ImportError as exc:
            raise RuntimeError("bus 'zmq' needs the package pyzmq (27.x)") from exc
        from intervention.bus.zmq import ZmqBus
        return ZmqBus(**kwargs)
    raise ValueError(f"unknown bus kind: {kind!r}, choose from {KINDS}")
