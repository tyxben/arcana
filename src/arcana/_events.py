"""Internal fail-open event pub/sub bus for Arcana Runtime lifecycle hooks.

Extracted from ``arcana.runtime_core`` so event hook dispatch lives in a
focused module. Re-exported from ``arcana.runtime_core`` for backward
compatibility.

Layering: L2 internal helper — stdlib only, zero internal Arcana imports
(AST Redline 3).
"""

from __future__ import annotations

import asyncio
import fnmatch
import logging
from collections import defaultdict
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

EventCallback = Callable[..., Any]


class _EventBus:
    """Lightweight pub/sub for runtime events."""

    def __init__(self) -> None:
        self._listeners: dict[str, list[tuple[EventCallback, str | None]]] = defaultdict(list)

    def on(
        self, event: str, callback: EventCallback, *, matcher: str | None = None
    ) -> None:
        self._listeners[event].append((callback, matcher))

    def off(self, event: str, callback: EventCallback) -> None:
        listeners = self._listeners.get(event, [])
        for pair in listeners:
            if pair[0] is callback:
                listeners.remove(pair)
                break

    async def emit(self, event_name: str, **kwargs: Any) -> None:
        # ``event_name`` (not ``event``) so callers can pass a typed payload as
        # an ``event=`` keyword without colliding with the positional name.
        # Observer hooks fail open: a raising listener is logged and ignored,
        # never allowed to crash the run or alter control flow. This is what
        # keeps lifecycle hooks observers rather than hidden planners
        # (Constitution v3.6).
        for cb, matcher in self._listeners.get(event_name, []):
            # Optional tool-name matcher (fnmatch-style): the callback only
            # fires for events whose payload carries a matching ``tool_name``
            # (tool_start/tool_end). Events without a tool name never match.
            if matcher is not None:
                tool_name = getattr(kwargs.get("event"), "tool_name", None)
                if tool_name is None or not fnmatch.fnmatchcase(tool_name, matcher):
                    continue
            try:
                result = cb(**kwargs)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                logger.warning(
                    "Runtime event hook for %r raised; ignoring "
                    "(observer hooks fail open).",
                    event_name,
                    exc_info=True,
                )

    # ------------------------------------------------------------------
    # Typed run-level lifecycle helpers (counterpart to _EventDispatcher)
    # ------------------------------------------------------------------

    async def emit_run_start(self, *, run_id: str, goal: str) -> None:
        """Emit the run-level ``run_start`` observer hook."""
        await self.emit("run_start", run_id=run_id, goal=goal)

    async def emit_run_error(self, *, run_id: str, error: BaseException) -> None:
        """Emit the run-level ``error`` observer hook."""
        await self.emit("error", run_id=run_id, error=error)

    async def emit_run_end(
        self,
        *,
        run_id: str,
        result: Any,
        stats: Any,
    ) -> None:
        """Emit the run-level ``run_end`` observer hook."""
        await self.emit("run_end", run_id=run_id, result=result, stats=stats)
