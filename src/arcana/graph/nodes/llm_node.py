"""LLMNode - wraps gateway.generate() for use in graph workflows."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from arcana.contracts.llm import LLMRequest, Message, MessageRole, ModelConfig
from arcana.contracts.trace import TraceContext

if TYPE_CHECKING:
    from arcana.gateway.base import ModelGateway
    from arcana.gateway.registry import ModelGatewayRegistry


class LLMNode:
    """
    Graph node that calls an LLM via the gateway.

    Reads messages from state and returns the LLM response. Enforces an
    optional ``BudgetTracker`` and threads a ``TraceContext`` into the gateway
    so graph LLM calls cannot silently bypass Runtime budget or tracing.
    """

    def __init__(
        self,
        gateway: ModelGateway | ModelGatewayRegistry,
        *,
        model_config: ModelConfig | None = None,
        system_prompt: str | None = None,
        budget_tracker: Any = None,
    ) -> None:
        self._gateway = gateway
        self._model_config = model_config
        self._system_prompt = system_prompt
        self._budget_tracker = budget_tracker

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """Execute LLM call with messages from state."""
        if self._budget_tracker is not None:
            self._budget_tracker.check_budget()
            self._budget_tracker.consume_iteration()

        messages = state.get("messages", [])

        # Build message list
        request_messages: list[Message] = []

        # Add system prompt if configured
        if self._system_prompt:
            request_messages.append(
                Message(role=MessageRole.SYSTEM, content=self._system_prompt)
            )

        # Convert state messages to Message objects
        for msg in messages:
            if isinstance(msg, Message):
                request_messages.append(msg)
            elif isinstance(msg, dict):
                request_messages.append(Message(**msg))

        # Build request
        config = self._model_config or ModelConfig(provider="default", model_id="default")
        request = LLMRequest(messages=request_messages)
        trace_ctx = TraceContext(run_id=str(state.get("run_id") or uuid4()))

        # Call gateway with trace_ctx when supported (keep 2-arg mock compat)
        gen = self._gateway.generate
        try:
            sig = inspect.signature(gen)
            accepts_trace = "trace_ctx" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            accepts_trace = True

        if accepts_trace:
            response = await gen(request, config, trace_ctx=trace_ctx)
        else:
            response = await gen(request, config)

        if self._budget_tracker is not None and response.usage:
            self._budget_tracker.add_usage(response.usage)
            self._budget_tracker.check_budget()

        # Build response message
        response_msg: dict[str, Any] = {
            "role": "assistant",
            "content": response.content or "",
        }

        # Include tool calls if present
        if response.tool_calls:
            response_msg["tool_calls"] = [
                tc.model_dump() for tc in response.tool_calls
            ]

        return {"messages": [response_msg]}
