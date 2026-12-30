"""Internal single-run execution, collaboration pool, and deprecated graph helpers.

Extracted from ``arcana.runtime_core`` so the runtime facade stays concise and
focused on lifecycle orchestration while preserving identical behavior for
``run()``, ``collaborate()``, ``_create_pool_session()``, and deprecated v1.4
graph helpers.

Layering: L2 internal helper — must NEVER import ``arcana.sdk`` or
``arcana.runtime_core`` at runtime (AST Redline 3). ``Runtime`` is imported
under ``TYPE_CHECKING`` only.
"""

from __future__ import annotations

import asyncio
import contextvars
import json as _json
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

from arcana._config import _UNSET, Budget
from arcana.contracts.lifecycle import RunEndStats

if TYPE_CHECKING:
    from arcana._chat_session import ChatSession
    from arcana._session import RunResult
    from arcana.graph.nodes.llm_node import LLMNode
    from arcana.graph.nodes.tool_node import ToolNode
    from arcana.graph.state_graph import StateGraph
    from arcana.multi_agent.agent_pool import AgentPool
    from arcana.runtime_core import Runtime

logger = logging.getLogger(__name__)

# Per-task ContextVar holding a single-write batch attribution slot so
# execute_batch captures the outermost failing task's run_id without mutating
# exception instances and without being overwritten by nested runtime.run()
# calls inside tools or async error hooks.
_BATCH_RUN_ID_SLOT: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "_arcana_batch_run_id_slot", default=None
)


def begin_batch_run_id_capture() -> list[str]:
    """Attach a fresh single-write capture slot to the current asyncio task."""
    slot = [""]
    _BATCH_RUN_ID_SLOT.set(slot)
    return slot


async def execute_run(
    runtime: Runtime,
    goal: str,
    *,
    engine: str = "conversation",
    max_turns: int | None = None,
    budget: Budget | None = None,
    tools: list[Any] | None = None,
    skills: list[str] | None = None,
    auto_route: bool = True,
    response_format: type[BaseModel] | None = None,
    images: list[str] | None = None,
    input_handler: Callable[..., Any] | None = None,
    confirmation_handler: Callable[..., Any] | None = None,
    system: str | None = None,
    context: dict[str, Any] | str | None = None,
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    on_parse_error: Callable[..., Any] | None = None,
    on_budget_exceeded: Literal["raise", "pause"] | None = None,
    max_context_tokens: Any = _UNSET,
) -> RunResult:
    """Execute a single task run on ``runtime`` with lifecycle events and usage tracking."""
    if on_budget_exceeded is not None and on_budget_exceeded not in ("raise", "pause"):
        raise ValueError(
            f"on_budget_exceeded must be 'raise' or 'pause', got {on_budget_exceeded!r}"
        )

    # Auto-connect MCP on first run
    if runtime._mcp_configs and not runtime._mcp_client:
        await runtime.connect_mcp()

    # Inject context into goal
    if context is not None:
        if isinstance(context, dict):
            context_str = _json.dumps(context, ensure_ascii=False, indent=2)
        else:
            context_str = str(context)
        goal = f"{goal}\n\n<context>\n{context_str}\n</context>"

    # Hint when many tools are registered
    if runtime._tool_registry and len(runtime._tool_registry.list_tools()) > 5:
        logger.info(
            "Runtime has %d tools registered; consider using "
            "LazyToolRegistry to reduce prompt size.",
            len(runtime._tool_registry.list_tools()),
        )

    # Memory: retrieve relevant facts for this goal
    memory_context = ""
    if runtime._memory_store and runtime._memory_store.fact_count > 0:
        memory_context = runtime._memory_store.retrieve(goal)

    session = runtime._create_session(
        engine=engine,
        max_turns=max_turns,
        budget=budget,
        extra_tools=tools,
        skill_names=skills,
        auto_route=auto_route,
        memory_context=memory_context,
        response_format=response_format,
        images=images,
        input_handler=input_handler,
        confirmation_handler=confirmation_handler,
        system=system,
        provider=provider,
        model=model,
        temperature=temperature,
        on_parse_error=on_parse_error,
        on_budget_exceeded=on_budget_exceeded,
        max_context_tokens=max_context_tokens,
    )

    run_id = getattr(session, "run_id", "unknown")
    slot = _BATCH_RUN_ID_SLOT.get()
    if slot is not None and not slot[0]:
        slot[0] = run_id
    await runtime._events.emit_run_start(run_id=run_id, goal=goal)

    result: RunResult | None = None
    try:
        result = await session.run(goal)
    except (asyncio.CancelledError, KeyboardInterrupt) as exc:
        # Ensure partial budget is still tracked before re-raising
        logger.info("Run %s cancelled; recording partial budget.", run_id)
        await runtime._events.emit_run_error(run_id=run_id, error=exc)
        raise
    except Exception as exc:
        await runtime._events.emit_run_error(run_id=run_id, error=exc)
        raise
    finally:
        # Always accumulate whatever budget was used, even on cancellation.
        # Session's budget tracker has the authoritative partial usage.
        if result is not None:
            runtime._record_usage(result.tokens_used, result.cost_usd)
        elif session.state is not None:
            # Cancelled before RunResult was built -- pull from AgentState
            runtime._record_usage(session.state.tokens_used, session.state.cost_usd)
        else:
            budget_obj = getattr(session, "budget", None)
            if budget_obj is not None:
                b_tok = getattr(budget_obj, "tokens_used", 0)
                b_cost = getattr(budget_obj, "cost_usd", 0.0)
                if (
                    isinstance(b_tok, int)
                    and not isinstance(b_tok, bool)
                    and isinstance(b_cost, (int, float))
                    and not isinstance(b_cost, bool)
                    and (b_tok > 0 or b_cost > 0.0)
                ):
                    runtime._record_usage(b_tok, float(b_cost))

    # Memory: store result facts
    if runtime._memory_store and result.success:
        runtime._memory_store.store_run_result(
            goal=goal,
            answer=str(result.output) if result.output else "",
            run_id=result.run_id,
        )

    await runtime._events.emit_run_end(
        run_id=run_id,
        result=result,
        stats=RunEndStats(
            total_turns=result.steps,
            total_tokens=result.tokens_used,
            total_cost_usd=result.cost_usd,
        ),
    )

    return result


def build_llm_node(
    runtime: Runtime,
    *,
    system_prompt: str | None = None,
    budget: Budget | None = None,
) -> LLMNode:
    """Create a deprecated ``LLMNode`` pre-wired with ``runtime`` resources."""
    from arcana.graph.nodes.llm_node import LLMNode
    from arcana.utils.deprecation import emit_deprecation_warning

    emit_deprecation_warning(
        "Runtime.make_llm_node() (arcana.graph) is deprecated as of v1.4.0 "
        "and will be split into the standalone 'arcana-graph' package in v2.0.0. "
        "Migrate to 'arcana-graph', Runtime.chain(), or plain Python control flow."
    )

    model_config = runtime._resolve_model_config()
    if budget is not None:
        from arcana.gateway.budget import BudgetTracker

        tracker = BudgetTracker(
            max_cost_usd=budget.max_cost_usd,
            max_tokens=budget.max_tokens,
            max_time_ms=budget.max_time_ms,
            max_iterations=budget.max_iterations,
        )
    else:
        tracker = runtime._create_budget_tracker()
    return LLMNode(
        runtime._gateway,
        model_config=model_config,
        system_prompt=system_prompt,
        budget_tracker=tracker,
    )


def build_tool_node(runtime: Runtime) -> ToolNode:
    """Create a deprecated ``ToolNode`` pre-wired with ``runtime``'s tool gateway."""
    from arcana.graph.nodes.tool_node import ToolNode
    from arcana.utils.deprecation import emit_deprecation_warning

    emit_deprecation_warning(
        "Runtime.make_tool_node() (arcana.graph) is deprecated as of v1.4.0 "
        "and will be split into the standalone 'arcana-graph' package in v2.0.0. "
        "Migrate to 'arcana-graph', Runtime.chain(), or plain Python control flow."
    )

    if runtime._tool_gateway is None:
        raise ValueError(
            "No tools registered. Pass tools= to Runtime() before calling make_tool_node()."
        )
    return ToolNode(runtime._tool_gateway)


def build_state_graph(state_schema: type | None = None) -> StateGraph:
    """Create a deprecated ``StateGraph`` instance."""
    from arcana.graph.state_graph import StateGraph
    from arcana.utils.deprecation import emit_deprecation_warning

    emit_deprecation_warning(
        "Runtime.graph() (arcana.graph / StateGraph) is deprecated as of v1.4.0 "
        "and will be split into the standalone 'arcana-graph' package in v2.0.0. "
        "Migrate to 'arcana-graph', Runtime.chain(), or plain Python control flow."
    )

    return StateGraph(state_schema=state_schema)


def create_collaborate_pool(
    runtime: Runtime,
    *,
    budget: Budget | None = None,
    cognitive_primitives: list[str] | None = None,
    channel_history_limit: int | None = None,
    bundle_id: str | None = None,
    permission_policy: Any = None,
    approval_handler: Any = None,
) -> AgentPool:
    """Create a multi-agent ``AgentPool`` wired to ``runtime``."""
    from arcana.gateway.budget import BudgetTracker
    from arcana.multi_agent.agent_pool import AgentPool

    budget_tracker = None
    if budget:
        budget_tracker = BudgetTracker(
            max_cost_usd=budget.max_cost_usd,
            max_tokens=budget.max_tokens,
            max_time_ms=budget.max_time_ms,
            max_iterations=budget.max_iterations,
        )

    return AgentPool(
        runtime,
        budget_tracker=budget_tracker,
        default_cognitive_primitives=cognitive_primitives,
        channel_history_limit=channel_history_limit,
        bundle_id=bundle_id,
        permission_policy=permission_policy,
        approval_handler=approval_handler,
    )


def create_pool_session(
    runtime: Runtime,
    *,
    name: str,
    system: str,
    tools: list[Any] | None = None,
    provider: str | None = None,
    model: str | None = None,
    max_history: int | None = None,
    budget_tracker: Any = None,
    cognitive_primitives: list[str] | None = None,
    extra_trace_metadata: dict[str, Any] | None = None,
    permission_policy: Any = None,
    confirmation_callback: Callable[..., Any] | None = None,
    authority: Any = None,
) -> ChatSession:
    """Create a ``ChatSession`` for use in an ``AgentPool`` or subagent service."""
    from arcana._chat_session import ChatSession

    effective_authority = authority
    if effective_authority is None:
        effective_authority = runtime._authority.narrow(
            permission_policy=permission_policy,
            approval_handler=confirmation_callback,
            budget=budget_tracker,
            trace_tags=extra_trace_metadata,
        )
    return ChatSession(
        runtime=runtime,
        system_prompt=system,
        max_history=max_history,
        _budget_tracker=budget_tracker,
        _provider=provider,
        _model=model,
        _tools=tools,
        _cognitive_primitives=cognitive_primitives,
        _pool_agent_name=name,
        _extra_trace_metadata=extra_trace_metadata,
        _authority=effective_authority,
    )
