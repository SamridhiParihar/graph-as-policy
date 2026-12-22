"""GaPAdapter: GaP's executor reports its nodes here -> Bus "status" channel.

Plug-in: ``gap.runtime.execute.execute(graph, conn, intervention=GaPAdapter(bus))``
"""
from __future__ import annotations

from intervention.bus.base import Bus
from intervention.contracts.channels import NODE_FINISHED, NODE_STARTED, STATUS
from intervention.contracts.messages import MessageMaker
from intervention.harness.base import HarnessAdapter


class GaPAdapter(HarnessAdapter):
    def __init__(self, bus: Bus) -> None:
        self._bus = bus
        self._mk = MessageMaker("gap")

    def node_started(self, node_id: str) -> None:
        self._bus.publish(STATUS, self._mk.make(STATUS, NODE_STARTED, {"node_id": node_id}))

    def node_finished(self, node_id: str, success: bool, error: str | None) -> None:
        self._bus.publish(STATUS, self._mk.make(STATUS, NODE_FINISHED,
                          {"node_id": node_id, "success": success, "error": error}))

    def restart_requested(self) -> str | None:
        return None        # nobody can drive the arm yet, so always carry on
