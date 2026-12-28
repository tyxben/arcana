"""Internal streaming execution and structured-output validation helpers.

Extracted from ``arcana.runtime_core`` so ``Runtime.stream()`` delegates to a
focused module while preserving exact streaming, pause/resume, structured
output, and usage accounting semantics.

Layering: L2 internal helper — must NEVER import ``arcana.sdk`` or
``arcana.runtime_core`` at runtime (AST Redline 3). ``Runtime`` is imported
under ``TYPE_CHECKING`` only.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

from arcana._config import _UNSET, Budget
from arcana._provider_setup import resolve_override_model_config
from arcana.contracts.streaming import StreamEvent, StreamEventType

if TYPE_CHECKING:
    from arcana.runtime_core import Runtime


async def validate_stream_structured_output(
    event: StreamEvent,
    *,
    response_format: type[BaseModel],
    on_parse_error: Callable[..., Any] | None = None,
) -> StreamEvent:
    """Validate ``RUN_COMPLETE.content`` against ``response_format`` (mirrors Session.run)."""
    from arcana.runtime._structured_output import validate_structured_output

    outcome = await validate_structured_output(
        event.content or "",
        response_format,
        on_parse_error=on_parse_error,
    )
    if outcome.model is not None:
        return event.model_copy(
            update={
                "content": outcome.model.model_dump_json(),
                "metadata": {
                    **event.metadata,
                    "structured_output": outcome.model.model_dump(mode="json"),
                },
            }
        )

    return event.model_copy(
        update={
            "status": "failed",
            "error": (
                str(outcome.error)
                if outcome.error is not None
                else "Structured output validation failed"
            ),
        }
    )


async def stream_runtime_run(
    runtime: Runtime,
    goal: str,
    *,
    engine: str = "conversation",
    max_turns: int | None = None,
    budget: Budget | None = None,
    tools: list[Any] | None = None,
    skills: list[str] | None = None,
    input_handler: Callable[..., Any] | None = None,
    confirmation_handler: Callable[..., Any] | None = None,
    system: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    auto_route: bool = True,
    response_format: type[BaseModel] | None = None,
    on_parse_error: Callable[..., Any] | None = None,
    on_budget_exceeded: Literal["raise", "pause"] | None = None,
    max_context_tokens: Any = _UNSET,
) -> AsyncGenerator[StreamEvent, None]:
    """Stream agent execution events for ``Runtime.stream()``.

    Only the ``conversation`` engine supports streaming. Mirrors ``run()``
    semantics for ``on_budget_exceeded="pause"`` (emits ``RUN_COMPLETE`` with
    ``status="paused"`` and a resumable ``run_id``) and final-answer
    ``response_format`` validation.
    """
    if engine != "conversation":
        raise ValueError("Streaming only supported with engine='conversation'")

    if on_budget_exceeded is not None and on_budget_exceeded not in ("raise", "pause"):
        raise ValueError(
            f"on_budget_exceeded must be 'raise' or 'pause', got {on_budget_exceeded!r}"
        )
    effective_on_budget = on_budget_exceeded or runtime._on_budget_exceeded

    # Auto-connect MCP on first stream
    if runtime._mcp_configs and not runtime._mcp_client:
        await runtime.connect_mcp()

    # Memory: retrieve relevant facts (same path as run())
    memory_context = ""
    if runtime._memory_store and runtime._memory_store.fact_count > 0:
        memory_context = runtime._memory_store.retrieve(goal)

    from arcana._agent_factory import (
        CheckpointOptions,
        RunOptions,
        assemble_agent_for_runtime,
    )
    from arcana.routing.classifier import RuleBasedClassifier

    if provider or model or temperature is not None:
        model_config = resolve_override_model_config(
            config=runtime._config,
            gateway=runtime._gateway,
            provider=provider,
            model=model,
            temperature=temperature,
            build_fn=runtime._build_model_config,
        )
    else:
        model_config = runtime._resolve_model_config()
    classifier = RuleBasedClassifier() if auto_route else None

    if budget is not None:
        from arcana.gateway.budget import BudgetTracker

        budget_tracker = BudgetTracker(
            max_cost_usd=budget.max_cost_usd,
            max_tokens=budget.max_tokens,
            max_time_ms=budget.max_time_ms,
            max_iterations=budget.max_iterations,
        )
    else:
        budget_tracker = runtime._create_budget_tracker()

    state_manager: Any = None
    if effective_on_budget == "pause":
        from arcana.runtime.state_manager import StateManager

        state_manager = StateManager(
            trace_writer=runtime._trace_writer,
            checkpoint_dir=runtime._config.checkpoint_dir,
            storage=getattr(runtime, "_storage", None),
        )

    response_format_schema: dict[str, Any] | None = (
        response_format.model_json_schema() if response_format is not None else None
    )
    tool_gateway = runtime._tool_gateway_for_run(
        tools, confirmation_handler=confirmation_handler
    )

    agent = assemble_agent_for_runtime(
        runtime,
        model_config=model_config,
        tool_gateway=tool_gateway,
        budget_tracker=budget_tracker,
        checkpoint_options=CheckpointOptions(state_manager=state_manager),
        run_options=RunOptions(
            max_turns=max_turns or runtime._config.max_turns,
            system_prompt=system,
            auto_route=auto_route,
            intent_classifier=classifier,
            response_format_schema=response_format_schema,
            on_budget_exceeded=effective_on_budget,
            memory_context=memory_context or None,
            input_handler=input_handler,
            explicit_skills=skills,
            max_context_tokens=max_context_tokens,
        ),
    )

    agent_stream = agent.astream(goal)
    try:
        async for event in agent_stream:
            if (
                event.event_type == StreamEventType.RUN_COMPLETE
                and response_format is not None
                and event.status == "completed"
            ):
                event = await runtime._validate_stream_structured_output(
                    event,
                    response_format=response_format,
                    on_parse_error=on_parse_error,
                )
            yield event
    finally:
        try:
            aclose = getattr(agent_stream, "aclose", None)
            if aclose is not None:
                await aclose()
        finally:
            state = getattr(agent, "_state", None)
            if state is not None:
                runtime._record_usage(state.tokens_used, state.cost_usd)
