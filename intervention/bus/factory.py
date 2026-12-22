"""Pick a Bus by name (one setting: inproc | tcp | zmq)."""
from __future__ import annotations

from intervention.bus.base import Bus


def make_bus(kind: str = "inproc", **kwargs) -> Bus:
    if kind == "inproc":
        from intervention.bus.inproc import InProcBus
        return InProcBus(**kwargs)
    if kind in ("tcp", "zmq"):
        raise NotImplementedError(f"bus '{kind}' is not built yet")
    raise ValueError(f"unknown bus kind: {kind!r}")
