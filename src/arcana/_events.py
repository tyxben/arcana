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


def _safe_clone_for_observer(
    obj: Any, *, _memo: dict[int, Any] | None = None
) -> Any:
    """Return an observer-isolated copy without crashing on uncopyable fields.

    Tries deep copy first; if an attribute (e.g., a Pydantic ``PrivateAttr``
    holding a ``threading.Lock``) is not deep-copyable, falls back to a shallow
    copy and recursively clones field values (including nested ``BaseModel``,
    dataclasses, and mutable containers) with a ``memo`` map so shared internal
    references preserve identity within the clone without ever aliasing the
    caller's original object.
    """
    if obj is None or isinstance(obj, (str, int, float, bool, bytes)):
        return obj
    memo = _memo if _memo is not None else {}
    obj_id = id(obj)
    if obj_id in memo:
        return memo[obj_id]

    model_copy = getattr(obj, "model_copy", None)
    if callable(model_copy):
        try:
            cloned = model_copy(deep=True)
            memo[obj_id] = cloned
            return cloned
        except (TypeError, RecursionError):
            shallow = model_copy(deep=False)
            memo[obj_id] = shallow
            fields = getattr(type(shallow), "model_fields", None) or {}
            for fname in fields:
                val = getattr(shallow, fname, None)
                if val is not None and not isinstance(val, (str, int, float, bool, bytes)):
                    try:
                        object.__setattr__(
                            shallow, fname, _safe_clone_for_observer(val, _memo=memo)
                        )
                    except Exception:  # noqa: BLE001
                        pass
            extra = getattr(shallow, "__pydantic_extra__", None)
            if isinstance(extra, dict):
                cloned_extra = {
                    k: _safe_clone_for_observer(v, _memo=memo) for k, v in extra.items()
                }
                try:
                    object.__setattr__(shallow, "__pydantic_extra__", cloned_extra)
                except Exception:  # noqa: BLE001
                    pass
            priv = getattr(shallow, "__pydantic_private__", None)
            if isinstance(priv, dict):
                cloned_priv = {
                    k: _safe_clone_for_observer(v, _memo=memo) for k, v in priv.items()
                }
                try:
                    object.__setattr__(shallow, "__pydantic_private__", cloned_priv)
                except Exception:  # noqa: BLE001
                    pass
            return shallow

    if isinstance(obj, list):
        cloned_list: list[Any] = []
        memo[obj_id] = cloned_list
        cloned_list.extend(_safe_clone_for_observer(item, _memo=memo) for item in obj)
        return cloned_list
    if isinstance(obj, tuple):
        # Preserve namedtuple subclasses while recursively cloning mutable members.
        items = [_safe_clone_for_observer(item, _memo=memo) for item in obj]
        cloned_tuple = (
            type(obj)(*items) if hasattr(type(obj), "_fields") else tuple(items)
        )
        memo[obj_id] = cloned_tuple
        return cloned_tuple
    if isinstance(obj, dict):
        cloned_dict: dict[Any, Any] = {}
        memo[obj_id] = cloned_dict
        for k, v in obj.items():
            cloned_dict[k] = _safe_clone_for_observer(v, _memo=memo)
        return cloned_dict
    if isinstance(obj, set):
        cloned_set: set[Any] = set()
        memo[obj_id] = cloned_set
        for item in obj:
            cloned_set.add(_safe_clone_for_observer(item, _memo=memo))
        return cloned_set

    try:
        cloned = copy.deepcopy(obj)
        memo[obj_id] = cloned
        return cloned
    except (TypeError, RecursionError):
        try:
            shallow = copy.copy(obj)
        except (TypeError, RecursionError):
            memo[obj_id] = obj
            return obj
        memo[obj_id] = shallow
        if dataclasses.is_dataclass(shallow):
            for f in dataclasses.fields(shallow):
                val = getattr(shallow, f.name, None)
                if val is not None and not isinstance(val, (str, int, float, bool, bytes)):
                    try:
                        object.__setattr__(
                            shallow, f.name, _safe_clone_for_observer(val, _memo=memo)
                        )
                    except Exception:  # noqa: BLE001
                        pass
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
