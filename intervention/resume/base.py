"""ResumePolicy: where to continue after hand-back."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class ResumePolicy(ABC):
    @abstractmethod
    def choose(self, context: dict[str, Any]) -> tuple[str, str]:
        """Return (node_id, who_chose), e.g. ("pick_bowl.grasp", "human")."""
