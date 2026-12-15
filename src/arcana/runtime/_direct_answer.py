"""Intent-routing direct-answer fast path for ConversationAgent (v1.4.1 refactor).

Extracted from ``ConversationAgent`` so ``conversation.py`` stays focused on
the multi-turn conversation loop while keeping exact budget, lifecycle hook,
and stream-event parity for single-call direct answers.

Layering: L1 (``arcana.runtime``) — never imports facade or SDK modules.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from arcana.contracts.intent import IntentType
from arcana.contracts.llm import LLMResponse, ModelConfig, TokenUsage
from arcana.contracts.state import AgentState, ExecutionStatus
from arcana.contracts.streaming import StreamEvent
from arcana.contracts.trace import TraceContext
from arcana.gateway.base import BudgetExceededError
from arcana.utils.hashing import canonical_hash
from arcana.utils.models import estimate_preflight_cost

if TYPE_CHECKING:
    from arcana.runtime.conversation import ConversationAgent

logger = logging.getLogger("arcana.runtime.conversation")

# Direct-answer routing is only a fast path when the classifier is confident.
# RuleBasedClassifier deliberately returns 0.5 for direct-looking questions when
# tools are available, so those stay in the agent loop where tools can be used.
DIRECT_ANSWER_CONFIDENCE_THRESHOLD = 0.6

# Minimum output token floor for per-call ``ModelConfig.max_tokens`` clamping so
# tiny-budget test cases (e.g. ``Budget(max_tokens=1)``) hit normal
# ``BudgetExceededError`` rather than sending degenerate tiny output caps.
_MIN_CLAMPED_OUTPUT_TOKENS = 256


def clamp_config_max_tokens(
    config: ModelConfig,
    budget_tracker: Any,
    estimated_input_tokens: int,
) -> ModelConfig:
    """Clamp per-call ``ModelConfig.max_tokens`` to remaining token headroom.

    Returns a copy of ``config`` with ``max_tokens`` clamped to
    ``tokens_remaining - estimated_input_tokens`` whenever that room is at
    least ``256`` and smaller than ``config.max_tokens``. Never mutates the
    input ``ModelConfig`` in place.
    """
    if budget_tracker is None:
        return config
    tokens_remaining = getattr(budget_tracker, "tokens_remaining", None)
    if not isinstance(tokens_remaining, int) or isinstance(tokens_remaining, bool):
        return config
    output_room = tokens_remaining - max(0, estimated_input_tokens)
    if output_room >= _MIN_CLAMPED_OUTPUT_TOKENS and config.max_tokens > output_room:
        return config.model_copy(update={"max_tokens": output_room})
    return config


def run_preflight_budget_check(
    budget_tracker: Any,
    estimated_input_tokens: int,
    *,
    model_id: str | None = None,
    enforce_tokens: bool = True,
    cost_label: str = "next call",
) -> None:
    """Run model-aware pre-flight budget enforcement (tokens, cost, time).

    Calls ``budget_tracker.check_preflight(..., reserved_output_tokens=0,
    model_id=model_id)`` when ``enforce_tokens`` is True, and falls back to
    cost + time pre-flight only when ``enforce_tokens`` is False (e.g. turn 0
    under tiny synthetic test token caps). Preserves ``"spent so far:"``
    wording on cost errors for backward compatibility.
    """
    try:
        if enforce_tokens and hasattr(budget_tracker, "check_preflight"):
            budget_tracker.check_preflight(
                estimated_input_tokens,
                reserved_output_tokens=0,
                model_id=model_id,
            )
            return

        est_input_cost, _ = estimate_preflight_cost(
            estimated_input_tokens=estimated_input_tokens,
            reserved_output_tokens=0,
            model_id=model_id,
        )
        if not budget_tracker.can_afford(
            estimated_tokens=estimated_input_tokens if enforce_tokens else 0,
            estimated_cost=est_input_cost,
        ):
            if (
                budget_tracker.max_cost_usd is not None
                and (budget_tracker.cost_usd + est_input_cost)
                > budget_tracker.max_cost_usd
            ):
                raise BudgetExceededError(
                    f"Estimated {cost_label} input cost (${est_input_cost:.5f}) would exceed "
                    f"cost budget (spent so far: ${budget_tracker.cost_usd:.5f} / "
                    f"limit: ${budget_tracker.max_cost_usd:.5f}).",
                    budget_type="cost",
                )
            raise BudgetExceededError(
                f"Estimated {cost_label} input tokens ({estimated_input_tokens:,}) would exceed "
                f"token budget (used so far: {budget_tracker.tokens_used:,} / "
                f"limit: {budget_tracker.max_tokens:,}).",
                budget_type="tokens",
            )
        if hasattr(budget_tracker, "check_preflight"):
            budget_tracker.check_preflight(
                0,
                reserved_output_tokens=0,
                model_id=model_id,
            )
    except BudgetExceededError as exc:
        if exc.budget_type == "cost" and "spent so far:" not in str(exc):
            est_input_cost, _ = estimate_preflight_cost(
                estimated_input_tokens=estimated_input_tokens,
                reserved_output_tokens=0,
                model_id=model_id,
            )
            raise BudgetExceededError(
                f"Estimated {cost_label} input cost (${est_input_cost:.5f}) would exceed "
                f"cost budget (spent so far: ${budget_tracker.cost_usd:.5f} / "
                f"limit: ${budget_tracker.max_cost_usd or 0.0:.5f}).",
                budget_type="cost",
            ) from None
        raise


def normalize_zero_usage_response(response: LLMResponse) -> LLMResponse:
    """Estimate completion tokens when a provider reports 0 usage for non-empty content."""
    if response.usage and response.usage.total_tokens == 0 and response.content:
        estimated_completion = len(response.content) // 4
        logger.warning(
            "Provider reported 0 tokens; estimated %d from response length. "
            "Cost tracking is approximate.",
            estimated_completion,
        )
        return LLMResponse(
            content=response.content,
            tool_calls=response.tool_calls,
            usage=TokenUsage(
                prompt_tokens=0,
                completion_tokens=estimated_completion,
                total_tokens=estimated_completion,
            ),
            model=response.model,
            finish_reason=response.finish_reason,
            raw_response=response.raw_response,
            anthropic=response.anthropic,
            gemini=response.gemini,
            openai=response.openai,
            ollama=response.ollama,
        )
    return response


def can_use_direct_answer(
    agent: ConversationAgent,
    available_tools: list[str] | None,
) -> bool:
    """Return True ONLY when the call is positively verified to be plain text
    with zero extra context, modalities, capabilities, or persistence hooks.

    Constitution Principle 6 Corollary (No Silent Semantic Downgrade):
    direct-answer sends only the plain ``goal`` string, so every optional
    context/capability slot must be confirmed empty before taking the fast path.
    """
    skill_registry = getattr(agent._context_builder, "_skill_registry", None)
    explicit_skills = getattr(agent._context_builder, "_explicit_skills", None)
    has_skills = bool(
        (skill_registry is not None and skill_registry.total_count > 0)
        or explicit_skills
    )

    return (
        agent._auto_route
        and agent.intent_classifier is not None
        and agent._response_format_schema is None
        and agent._initial_user_content is None
        and agent._initial_messages is None
        and not agent._memory_context
        and not agent._has_input_handler
        and not agent._cognitive_handler.enabled
        and not available_tools
        and not has_skills
        and agent._on_budget_exceeded == "raise"
        and agent._state_manager is None
        and not agent._tool_calling_hint
        and not agent._tool_calling_hints
    )


async def should_direct_answer(agent: ConversationAgent, goal: str) -> bool:
    """Evaluate eligibility and run the intent classifier for the direct-answer fast path."""
    available_tools: list[str] | None = None
    if agent.tool_gateway and agent.tool_gateway.registry:
        available_tools = agent.tool_gateway.registry.list_tools()

    if not agent._can_use_direct_answer(available_tools):
        return False

    assert agent.intent_classifier is not None
    classification = await agent.intent_classifier.classify(
        goal,
        available_tools=available_tools,
    )
    return (
        classification.intent == IntentType.DIRECT_ANSWER
        and classification.confidence >= DIRECT_ANSWER_CONFIDENCE_THRESHOLD
    )


async def run_direct_answer_stream(
    agent: ConversationAgent,
    goal: str,
) -> AsyncGenerator[StreamEvent, None]:
    """Fast path: single LLM call, no tools, no loop."""
    from arcana.routing.executor import DirectExecutor

    run_id = str(uuid4())
    # The direct-answer fast path is one logical completed turn with no tools —
    # surface it to lifecycle observers so they do not miss these runs.
    await agent._events.emit_turn_start(run_id=run_id, turn=1)
    config = agent._resolve_model_config()

    if agent.budget_tracker:
        from arcana.context.builder import estimate_tokens

        agent.budget_tracker.check_budget()
        sys_text = agent.system_prompt or "You are a helpful assistant."
        est_input_tokens = estimate_tokens(sys_text) + estimate_tokens(goal)
        run_preflight_budget_check(
            agent.budget_tracker,
            est_input_tokens,
            model_id=config.model_id,
            enforce_tokens=True,
            cost_label="direct-answer",
        )
        config = clamp_config_max_tokens(config, agent.budget_tracker, est_input_tokens)
        agent.budget_tracker.consume_iteration()

    executor = DirectExecutor()

    # Observer lifecycle hooks around the single provider call (digest only).
    await agent._events.emit_llm_request(
        run_id=run_id,
        turn=1,
        provider=config.provider,
        model=config.model_id,
        request_digest=canonical_hash(
            [
                {
                    "role": "system",
                    "content": agent.system_prompt or "You are a helpful assistant.",
                },
                {"role": "user", "content": goal},
            ]
        ),
    )
    llm_start = time.monotonic()
    try:
        response = await executor.direct_answer(
            goal,
            agent.gateway,
            config,
            system_prompt=agent.system_prompt,
            trace_ctx=TraceContext(run_id=run_id),
        )
    except Exception as exc:
        await agent._events.emit_llm_response(
            run_id=run_id,
            turn=1,
            provider=config.provider,
            model=config.model_id,
            latency_ms=int((time.monotonic() - llm_start) * 1000),
            success=False,
            error=str(exc),
        )
        raise

    response = normalize_zero_usage_response(response)

    await agent._events.emit_llm_response(
        run_id=run_id,
        turn=1,
        provider=config.provider,
        model=response.model or config.model_id,
        total_tokens=response.usage.total_tokens if response.usage else 0,
        cached_tokens=response.usage.cached_tokens if response.usage else None,
        latency_ms=int((time.monotonic() - llm_start) * 1000),
        finish_reason=response.finish_reason or "",
        success=True,
    )

    answer = (response.content or "").strip()

    tokens_used = 0
    cost_usd = 0.0
    if response.usage:
        tokens_used = response.usage.total_tokens
        resp_model_id = response.model or config.model_id
        cost_usd = response.usage.cost_for_model(resp_model_id)
        if agent.budget_tracker:
            agent.budget_tracker.add_usage(response.usage, model_id=resp_model_id)

    state = AgentState(
        run_id=run_id,
        goal=goal,
        status=ExecutionStatus.COMPLETED,
        current_step=1,
        working_memory={"answer": answer},
        tokens_used=tokens_used,
        cost_usd=cost_usd,
    )
    agent._state = state

    await agent._events.emit_turn_end(
        run_id=run_id,
        turn=1,
        turn_tokens=tokens_used,
        turn_cost_usd=cost_usd,
        tool_calls_made=0,
        completed=True,
        failed=False,
    )

    if agent.budget_tracker:
        if hasattr(agent.budget_tracker, "check_cost_budget"):
            agent.budget_tracker.check_cost_budget()
        elif (
            agent.budget_tracker.max_cost_usd is not None
            and agent.budget_tracker.cost_usd > agent.budget_tracker.max_cost_usd
        ):
            raise BudgetExceededError(
                f"Cost budget exceeded: spent ${agent.budget_tracker.cost_usd:.5f} "
                f"/ limit ${agent.budget_tracker.max_cost_usd:.5f}.",
                budget_type="cost",
            )

    yield agent._events.emit_step_complete(run_id=run_id, content=answer)
    yield agent._events.emit_run_complete(run_id=run_id, state=state)
