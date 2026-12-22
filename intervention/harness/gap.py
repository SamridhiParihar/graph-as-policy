"""GaPAdapter: GaP's executor reports its nodes here -> Bus "status" channel.

Plug-in: ``gap.runtime.execute.execute(graph, conn, intervention=GaPAdapter(bus, switch))``

Each node is one step for the Switch. GaP calls these in the thread that runs the node.
Without a switch it only reports.
"""
from __future__ import annotations

from intervention.bus.base import Bus
from intervention.contracts.channels import NODE_FINISHED, NODE_RESTARTED, NODE_STARTED, STATUS
from intervention.contracts.messages import MessageMaker
from intervention.contracts.restart import StepOutdated
from intervention.harness.base import HarnessAdapter
from intervention.switch.base import Switch


class GaPAdapter(HarnessAdapter):
    def __init__(self, bus: Bus, switch: Switch | None = None) -> None:
        self._bus = bus
        self._switch = switch
        self._mk = MessageMaker("gap")

    def node_started(self, node_id: str) -> None:
        if self._switch is not None:
            self._switch.begin_step()
        self._bus.publish(STATUS, self._mk.make(STATUS, NODE_STARTED, {"node_id": node_id}))

    def node_finished(self, node_id: str, success: bool, error: str | None) -> None:
        if self._switch is not None:
            self._switch.end_step()
        self._bus.publish(STATUS, self._mk.make(STATUS, NODE_FINISHED,
                          {"node_id": node_id, "success": success, "error": error}))

    def wants_restart(self, node_id: str, stopped_by: BaseException) -> bool:
        if not isinstance(stopped_by, StepOutdated):
            return False
        self._bus.publish(STATUS, self._mk.make(STATUS, NODE_RESTARTED, {"node_id": node_id}))
        return True
