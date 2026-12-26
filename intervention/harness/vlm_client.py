"""VlmClient: asks GaP's ``vlm`` tool, in a helper process of its own.

Not the one the graph uses: GaP starts that only for graphs that need it, and it
answers one question at a time. A slow answer here must not hold up the graph.
"""
from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

TOOL = "vlm.query"
CALL_TIMEOUT_S = 60.0         # then a forgotten question ends its helper


class VlmClient:
    def __init__(self, skills: Any, boot: Callable[[Any], tuple[Any, Any]] | None = None) -> None:
        """skills: GaP's skill registry, which knows where the ``vlm`` bundle is."""
        self._skills = skills
        self._boot = boot or _boot
        self._lock = threading.Lock()
        self._free: list[tuple[Any, Any]] = []         # (its tools, its manager), not in use
        self._all: list[Any] = []                      # managers to shut down
        self._closed = False

    def prepare(self) -> None:
        """Start the helper now, so the first question does not wait for it."""
        threading.Thread(target=self._prepare, name="vlm-start", daemon=True).start()

    def _prepare(self) -> None:
        try:
            self._give_back(self._take())
        except Exception as exc:  # noqa: BLE001 - tried again with the first question
            print(f"[intervention.harness] the AI helper did not start: {exc!r}", flush=True)

    def ask(self, prompt: str, images: list[Any]) -> str:
        helper = self._take()
        try:
            text = helper[0].invoke(TOOL, prompt=prompt, images=images)["text"]
        except BaseException:
            self._drop(helper[1])
            raise
        self._give_back(helper)
        return text

    def close(self) -> None:
        with self._lock:
            self._closed = True
            managers, self._all, self._free = self._all, [], []
        for manager in managers:
            manager.shutdown_all()

    # ---- internals ---------------------------------------------------------
    def _take(self) -> tuple[Any, Any]:
        """A helper nobody else is waiting for."""
        with self._lock:
            if self._closed:
                raise RuntimeError("the run is over")
            if self._free:
                return self._free.pop()
        helper = self._boot(self._skills)
        with self._lock:
            if not self._closed:
                self._all.append(helper[1])
                return helper
        helper[1].shutdown_all()                       # the run ended meanwhile
        raise RuntimeError("the run is over")

    def _give_back(self, helper: tuple[Any, Any]) -> None:
        with self._lock:
            if not self._closed:
                self._free.append(helper)

    def _drop(self, manager: Any) -> None:
        with self._lock:
            if manager in self._all:
                self._all.remove(manager)
        manager.shutdown_all()


def _boot(skills: Any) -> tuple[Any, Any]:
    from gap_core.tools import ToolRegistry

    from gap.runtime.tool_bundle_manager import ToolBundleManager

    tools = ToolRegistry()
    manager = ToolBundleManager(skills, tools, evict_grace_s=0.5, call_timeout_s=CALL_TIMEOUT_S)
    manager.boot_all(["vlm"])
    return tools, manager
