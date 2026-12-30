"""Internal fail-open event pub/sub bus for Arcana Runtime lifecycle hooks.

Extracted from ``arcana.runtime_core`` so event hook dispatch lives in a
focused module. Re-exported from ``arcana.runtime_core`` for backward
compatibility.

Layering: L2 internal helper — stdlib only, zero internal Arcana imports
(AST Redline 3).
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import fnmatch
import logging
from collections import defaultdict
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

EventCallback = Callable[..., Any]


def _safe_clone_for_observer(obj: Any) -> Any:
    """Return an observer-isolated copy without crashing on uncopyable fields.

    Tries deep copy first; if an attribute (e.g., a Pydantic ``PrivateAttr``
    holding a ``threading.Lock``) is not deep-copyable, falls back to a shallow
    copy while cloning mutable top-level containers so observer mutations
    cannot leak back to the caller or sibling observers.
    """
    if obj is None or isinstance(obj, (str, int, float, bool, bytes)):
        return obj
    model_copy = getattr(obj, "model_copy", None)
    if callable(model_copy):
        try:
            return model_copy(deep=True)
        except (TypeError, RecursionError):
            shallow = model_copy(deep=False)
            fields = getattr(type(shallow), "model_fields", None) or {}
            for fname in fields:
                val = getattr(shallow, fname, None)
                if isinstance(val, (list, dict, set)):
                    try:
                        setattr(shallow, fname, copy.deepcopy(val))
                    except (TypeError, RecursionError):
                        setattr(shallow, fname, copy.copy(val))
            return shallow
    try:
        return copy.deepcopy(obj)
    except (TypeError, RecursionError):
        shallow = copy.copy(obj)
        if dataclasses.is_dataclass(shallow):
            for f in dataclasses.fields(shallow):
                val = getattr(shallow, f.name, None)
                if isinstance(val, (list, dict, set)):
                    try:
                        setattr(shallow, f.name, copy.deepcopy(val))
                    except (TypeError, RecursionError):
                        setattr(shallow, f.name, copy.copy(val))
        return shallow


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
        """Emit the run-level ``run_end`` observer hook.

        Skips cloning altogether when no ``run_end`` observers are registered,
        and gives each registered observer its own safely-cloned snapshot so
        neither the caller's returned object nor sibling observers can be
        mutated by an observer callback.
        """
        listeners = self._listeners.get("run_end", [])
        if not listeners:
            return
        for cb, matcher in list(listeners):
            if matcher is not None:
                continue
            try:
                res_copy = _safe_clone_for_observer(result)
                stats_copy = _safe_clone_for_observer(stats)
                out = cb(run_id=run_id, result=res_copy, stats=stats_copy)
                if asyncio.iscoroutine(out):
                    await out
            except Exception:
                logger.warning(
                    "Runtime event hook for 'run_end' raised; ignoring "
                    "(observer hooks fail open).",
                    exc_info=True,
                )
