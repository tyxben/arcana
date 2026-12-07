"""Adapter wrapping Python callables as ``ToolProvider`` instances.

Lives in ``arcana.tool_gateway`` so ``arcana.runtime_core`` and
``arcana._chat_session`` do not need to reverse-import ``arcana.sdk``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from arcana.contracts.tool import (
    ToolCall,
    ToolError,
    ToolErrorCategory,
    ToolResult,
    ToolSpec,
)
from arcana.tool_gateway.base import ToolExecutionError


class _FunctionToolProvider:
    """Wraps a decorated function as a ToolProvider."""

    def __init__(self, spec: ToolSpec, func: Callable) -> None:  # type: ignore[type-arg]
        self._spec = spec
        self._func = func

    @property
    def spec(self) -> ToolSpec:
        return self._spec

    async def execute(self, call: ToolCall) -> ToolResult:
        try:
            if asyncio.iscoroutinefunction(self._func):
                result = await self._func(**call.arguments)
            else:
                result = self._func(**call.arguments)
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                success=True,
                output=result,
            )
        except ToolExecutionError as e:
            # Preserve the author's transient/permanent signal so the
            # gateway's retry loop can act on ``retryable=True``.
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                success=False,
                error=ToolError(
                    category=(
                        ToolErrorCategory.TRANSPORT
                        if e.retryable
                        else ToolErrorCategory.LOGIC
                    ),
                    message=str(e),
                    code=e.error_code,
                ),
            )
        except Exception as e:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                success=False,
                error=ToolError(category=ToolErrorCategory.UNEXPECTED, message=str(e)),
            )

    async def health_check(self) -> bool:
        return True
