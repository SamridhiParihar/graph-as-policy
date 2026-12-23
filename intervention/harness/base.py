"""HarnessAdapter: how a harness (GaP) talks to the module."""
from __future__ import annotations

from abc import ABC, abstractmethod


class HarnessAdapter(ABC):
    @abstractmethod
    def node_started(self, node_id: str) -> None:
        """Report: a node began."""

    @abstractmethod
    def node_finished(self, node_id: str, success: bool, error: str | None) -> None:
        """Report: a node ended, and why it failed if it did."""

    @abstractmethod
    def wants_restart(self, node_id: str, stopped_by: BaseException) -> bool:
        """`stopped_by` ended this node early, and no other node was chosen. True = run the node again from its
        beginning, False = let it end as usual."""
