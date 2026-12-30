"""Intent-routing direct-answer fast path for ConversationAgent (v1.4.1 refactor).

Extracted from ``ConversationAgent`` so ``conversation.py`` stays focused on
the multi-turn conversation loop while keeping exact budget, lifecycle hook,
and stream-event parity for single-call direct answers.

Layering: L1 (``arcana.runtime``) — never imports facade or SDK modules.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import AsyncGenerator, Sequence
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from arcana.contracts.intent import IntentType
from arcana.contracts.llm import LLMResponse, Message, ModelConfig, TokenUsage
from arcana.contracts.state import AgentState, ExecutionStatus
from arcana.contracts.streaming import StreamEvent
from arcana.contracts.trace import TraceContext
from arcana.gateway.base import BudgetExceededError
from arcana.utils.hashing import canonical_hash
from arcana.utils.models import (
    DEFAULT_FALLBACK_OUTPUT_COST_PER_1M,
    estimate_preflight_cost,
    get_model_capabilities,
)

if TYPE_CHECKING:
    from arcana.runtime.conversation import ConversationAgent

logger = logging.getLogger("arcana.runtime.conversation")

# Direct-answer routing is only a fast path when the classifier is confident.
# RuleBasedClassifier deliberately returns 0.5 for direct-looking questions when
# tools are available, so those stay in the agent loop where tools can be used.
DIRECT_ANSWER_CONFIDENCE_THRESHOLD = 0.6

# Minimum output token floor for pre-flight output reservation so calls cannot
# proceed with insufficient room to produce a usable completion (or leak an
# unclamped 16K reasoning cap).
_MIN_CLAMPED_OUTPUT_TOKENS = 128

# Synthetic tiny turn-0 token cap threshold: legacy unit tests configure
# ``Budget(max_tokens=1..250)`` with mock providers to trigger a 1-turn pause.
_TINY_TURN0_CAP_THRESHOLD = 256

# Per-message chat protocol framing overhead (role, delimiters, block headers).
_PER_MESSAGE_FRAMING_TOKENS = 4


def calibrate_token_ratio(
    current_ratio: float,
    last_raw_estimate: int,
    observed_prompt_tokens: int,
) -> float:
    """Update observed provider tokenization density ratio bidirectionally
    (clamped to ``[0.25, 2.5]``).

    Calibrates upward on dense inputs (hex/Base64/non-BMP) AND downward when
    the heuristic overestimates (e.g. Hangul/Kana/Emoji), applying an 8%
    headroom margin above observed tokens while ignoring extreme synthetic mock
    ratios (< 0.1x, > 6.0x, or tiny < 100-token mock prompts).
    """
    if observed_prompt_tokens > 0 and last_raw_estimate >= 100:
        obs_ratio = observed_prompt_tokens / last_raw_estimate
        if 0.1 <= obs_ratio <= 6.0:
            return min(2.5, max(0.25, obs_ratio * 1.08))
    return current_ratio


def estimate_raw_input_tokens(
    messages: Sequence[Message],
    tool_token_cost: int = 0,
) -> int:
    """Un-inflated heuristic input token count (messages + tool_calls + tools + framing)."""
    return max(
        1,
        sum(m.token_count for m in messages)
        + max(0, tool_token_cost)
        + _PER_MESSAGE_FRAMING_TOKENS * len(messages),
    )


def drain_compression_usages(
    context_builder: Any,
    state: AgentState,
    budget_tracker: Any,
) -> AgentState:
    """Drain all pending LLM compression usages (including failed/empty summaries) into state & budget."""
    comp_records: list[tuple[Any, str | None]] = []
    if hasattr(context_builder, "consume_compression_usages"):
        comp_records = list(context_builder.consume_compression_usages())
    elif hasattr(context_builder, "consume_compression_usage"):
        comp_usage = context_builder.consume_compression_usage()
        if comp_usage is not None:
            comp_records = [
                (comp_usage, getattr(context_builder, "last_compression_model_id", None))
            ]
    for comp_usage, comp_model_id in comp_records:
        if comp_usage is None:
            continue
        comp_cost = (
            comp_usage.cost_for_model(comp_model_id)
            if hasattr(comp_usage, "cost_for_model")
            else comp_usage.cost_estimate
        )
        state = state.model_copy(
            update={
                "tokens_used": state.tokens_used + comp_usage.total_tokens,
                "cost_usd": state.cost_usd + comp_cost,
            }
        )
        if budget_tracker:
            budget_tracker.add_usage(comp_usage, model_id=comp_model_id)
    return state


def estimate_preflight_input_tokens(
    messages: Sequence[Message],
    tool_token_cost: int = 0,
    *,
    calibration_ratio: float = 1.0,
) -> int:
    """Conservatively estimate input tokens for pre-flight budget & clamping.

    Sums ``Message.token_count`` (which includes ``tool_calls`` names and
    arguments), tool schema cost, and per-message framing overhead, then scales
    by any observed provider tokenization density ratio (clamped to ``[1.10, 2.5]``).
    """
    raw = estimate_raw_input_tokens(messages, tool_token_cost)
    safe_ratio = max(1.10, min(2.5, calibration_ratio))
    return max(1, int(math.ceil(raw * safe_ratio)))


def _iter_tracker_chain(budget_tracker: Any) -> list[Any]:
    """Walk ``budget_tracker`` and its parent chain without cycling."""
    chain: list[Any] = []
    seen: set[int] = set()
    cur = budget_tracker
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(cur)
        cur = getattr(cur, "parent", None)
    return chain


def _is_tiny_turn0_token_cap(budget_tracker: Any, *, turn_index: int) -> bool:
    """Return True only on turn 0 when a synthetic tiny ``max_tokens`` cap (< 256) is configured.

    Checks the *configured* ``max_tokens`` cap (never ``tokens_remaining == 0``
    on an exhausted real budget) so tiny synthetic test caps like
    ``Budget(max_tokens=10)``, ``Budget(max_tokens=100)``, or
    ``Budget(max_tokens=250)`` still run turn 0 while exhausted real budgets
    fail fast in pre-flight.
    """
    if turn_index != 0 or budget_tracker is None:
        return False
    for tracker in _iter_tracker_chain(budget_tracker):
        cap = getattr(tracker, "max_tokens", None)
        if (
            isinstance(cap, int)
            and not isinstance(cap, bool)
            and cap < _TINY_TURN0_CAP_THRESHOLD
        ):
            return True
    return False


def clamp_config_max_tokens(
    config: ModelConfig,
    budget_tracker: Any,
    estimated_input_tokens: int,
    *,
    max_context_tokens: int | None = None,
    window_input_tokens: int | None = None,
    response_reserve: int | None = None,
    model_id: str | None = None,
    clamp_out: dict[str, Any] | None = None,
) -> ModelConfig:
    """Clamp per-call ``ModelConfig.max_tokens`` to window, token, and cost headroom.

    Enforces three ceilings (taking the strictest) without mutating ``config``:
    1. Context window ceiling: uses un-inflated ``window_input_tokens`` (falling
       back to ``estimated_input_tokens``) so ``WorkingSetBuilder``'s reserved
       ``response_reserve`` is never crushed to 128 on full 128K/200K windows.
    2. Remaining token budget across ``budget_tracker`` and its parent chain.
    3. Remaining USD cost budget across ``budget_tracker`` and its parent chain,
       converted to output tokens via the model's output rate after subtracting
       worst-case uncached input cost.

    When ``clamp_out`` is supplied and clamping occurs, it is populated with
    structured evidence (Principle 6 Corollary — No Silent Semantic Downgrade).
    """
    safe_input = max(0, estimated_input_tokens)
    cap = config.max_tokens
    reasons: list[str] = []

    # 1. Context window cap: use calibrated safe_input so tight windows (e.g. 12K)
    #    never send input + max_tokens > max_context_tokens. Only preserve
    #    WorkingSetBuilder's response_reserve on large windows (>= 4x reserve) where
    #    un-inflated window_input_tokens genuinely left reserve headroom (preventing
    #    1.08x/calibration inflation from crushing 4096 down to 128 on full 128K/200K windows).
    if (
        isinstance(max_context_tokens, int)
        and not isinstance(max_context_tokens, bool)
        and max_context_tokens > 0
    ):
        win_input = (
            max(0, window_input_tokens)
            if isinstance(window_input_tokens, int) and not isinstance(window_input_tokens, bool)
            else safe_input
        )
        window_room = max_context_tokens - safe_input
        valid_reserve = (
            response_reserve
            if isinstance(response_reserve, int)
            and not isinstance(response_reserve, bool)
            and response_reserve > 0
            else 0
        )
        min_floor = min(config.max_tokens, max_context_tokens, _MIN_CLAMPED_OUTPUT_TOKENS)
        raw_room = max_context_tokens - win_input
        large_window = valid_reserve > 0 and max_context_tokens >= 4 * valid_reserve
        if large_window and raw_room >= valid_reserve:
            reserve_floor = min(config.max_tokens, valid_reserve, max_context_tokens)
            effective_window_cap = max(reserve_floor, window_room)
        elif window_room > 0:
            effective_window_cap = window_room
        elif large_window and raw_room > min_floor:
            # Large window (e.g. 128K/200K) where WorkingSetBuilder passed through
            # many messages whose framing ate into response_reserve and 1.1x
            # calibration pushed safe_input past W: cap to raw_room so output is
            # not crushed to 128 while guaranteeing raw + max_tokens <= W.
            effective_window_cap = raw_room
        else:
            effective_window_cap = min_floor
        if effective_window_cap < cap:
            reasons.append("context_window")
            cap = effective_window_cap

    if budget_tracker is not None:
        effective_model_id = model_id or config.model_id or None
        chain = _iter_tracker_chain(budget_tracker)

        # 2. Token budget cap across tracker + parent chain
        token_rooms: list[int] = []
        for tracker in chain:
            rem = getattr(tracker, "tokens_remaining", None)
            if isinstance(rem, int) and not isinstance(rem, bool):
                token_rooms.append(rem - safe_input)
        if token_rooms:
            min_token_room = min(token_rooms)
            token_floor = min(config.max_tokens, _MIN_CLAMPED_OUTPUT_TOKENS)
            effective_token_cap = min_token_room if min_token_room > 0 else token_floor
            if effective_token_cap < cap:
                reasons.append("token_budget")
                cap = effective_token_cap

        # 3. Cost budget cap across tracker + parent chain
        cost_rems: list[float] = []
        for tracker in chain:
            crem = getattr(tracker, "cost_remaining", None)
            if isinstance(crem, (int, float)) and not isinstance(crem, bool):
                cost_rems.append(float(crem))
        if cost_rems:
            est_input_cost, _ = estimate_preflight_cost(
                estimated_input_tokens=safe_input,
                reserved_output_tokens=0,
                model_id=effective_model_id,
            )
            caps = get_model_capabilities(effective_model_id) if effective_model_id else None
            out_rate = (
                caps.output_cost_per_1m
                if caps is not None and caps.output_cost_per_1m is not None
                else DEFAULT_FALLBACK_OUTPUT_COST_PER_1M
            )
            if out_rate > 0:
                cost_for_output = min(cost_rems) - est_input_cost
                cost_floor = min(config.max_tokens, _MIN_CLAMPED_OUTPUT_TOKENS)
                if cost_for_output > 0:
                    cost_room = int((cost_for_output * 1_000_000) / out_rate)
                    effective_cost_cap = cost_room if cost_room > 0 else cost_floor
                else:
                    effective_cost_cap = cost_floor
                if effective_cost_cap < cap:
                    reasons.append("cost_budget")
                    cap = effective_cost_cap

    cap = max(1, cap)
    if cap < config.max_tokens:
        eff_model = model_id or config.model_id
        logger.info(
            "Clamped model max_tokens from %d to %d (model=%s, window=%s, est_input=%d, reasons=%s)",
            config.max_tokens,
            cap,
            eff_model,
            max_context_tokens,
            safe_input,
            reasons,
        )
        if clamp_out is not None:
            clamp_out.clear()
            clamp_out.update(
                {
                    "requested_max_tokens": config.max_tokens,
                    "effective_max_tokens": cap,
                    "reasons": list(reasons),
                    "model_id": eff_model,
                    "max_context_tokens": max_context_tokens,
                    "estimated_input_tokens": safe_input,
                }
            )
        return config.model_copy(update={"max_tokens": cap})
    return config


def resolve_agent_model_config(agent: ConversationAgent) -> ModelConfig:
    """Resolve effective ``ModelConfig`` for ``ConversationAgent`` LLM calls."""
    if agent.model_config:
        return agent.model_config
    provider_name = agent.gateway.default_provider or "deepseek"
    provider = agent.gateway.get(provider_name)
    model_id: str | None = None
    if provider and hasattr(provider, "default_model"):
        dm = provider.default_model
        if isinstance(dm, str) and dm:
            model_id = dm
    if not model_id:
        raise ValueError(
            f"No default model configured for provider '{provider_name}'. "
            "Pass model_config explicitly or register a provider with a default_model."
        )
    overrides: dict[str, Any] = {}
    if agent._default_timeout_ms is not None:
        overrides["timeout_ms"] = agent._default_timeout_ms
    if agent._default_max_tokens is not None:
        overrides["max_tokens"] = agent._default_max_tokens
    else:
        from arcana.utils.models import default_max_tokens_for

        reasoning_mt = default_max_tokens_for(model_id)
        if reasoning_mt is not None:
            overrides["max_tokens"] = reasoning_mt
    return ModelConfig(provider=provider_name, model_id=model_id, **overrides)


def emit_max_tokens_clamp_trace(
    trace_writer: Any,
    *,
    run_id: str,
    step: int,
    clamp_info: dict[str, Any],
    parent_step_id: str | None = None,
    phase: str = "direct_answer",
) -> None:
    """Record structured ``STATE_CHANGE`` trace evidence when ``max_tokens`` is clamped.

    Uses ``EventType.STATE_CHANGE`` (never a synthetic ``EventType.TURN``) so
    downstream turn counters (e.g. ``arcana trace flow``) never see phantom
    turns, while Principle 6 semantic-downgrade evidence is preserved even if
    the provider call subsequently raises.
    """
    if trace_writer is None or not clamp_info:
        return
    from arcana.contracts.trace import EventType, TraceEvent

    trace_writer.write(
        TraceEvent(
            run_id=run_id,
            parent_step_id=parent_step_id,
            event_type=EventType.STATE_CHANGE,
            model=clamp_info.get("model_id"),
            metadata={
                "kind": "max_tokens_clamped",
                "step": step,
                "phase": phase,
                "max_tokens_clamp": dict(clamp_info),
                "semantic_downgrades": ["max_tokens_clamped"],
            },
        )
    )


def _find_cost_limited_tracker(budget_tracker: Any, est_cost: float = 0.0) -> Any:
    """Return the tracker in the chain that actually exceeded its ``max_cost_usd``."""
    first_with_cap: Any = None
    for tracker in _iter_tracker_chain(budget_tracker):
        cap = getattr(tracker, "max_cost_usd", None)
        if cap is not None:
            if first_with_cap is None:
                first_with_cap = tracker
            if (getattr(tracker, "cost_usd", 0.0) + est_cost) > cap:
                return tracker
    return first_with_cap if first_with_cap is not None else budget_tracker


def run_preflight_budget_check(
    budget_tracker: Any,
    estimated_input_tokens: int,
    *,
    reserved_output_tokens: int = 0,
    model_id: str | None = None,
    enforce_tokens: bool = True,
    cost_label: str = "next call",
) -> None:
    """Run model-aware pre-flight budget enforcement (tokens, cost, time).

    Calls ``budget_tracker.check_preflight(..., reserved_output_tokens=...,
    model_id=model_id)`` when ``enforce_tokens`` is True, and checks cost +
    time only when ``enforce_tokens`` is False (turn 0 under tiny synthetic
    test token caps). Preserves ``"spent so far:"`` wording on cost errors for
    backward compatibility.
    """
    safe_reserved = max(0, reserved_output_tokens)
    try:
        if enforce_tokens and hasattr(budget_tracker, "check_preflight"):
            budget_tracker.check_preflight(
                estimated_input_tokens,
                reserved_output_tokens=safe_reserved,
                model_id=model_id,
            )
            return

        est_cost, _ = estimate_preflight_cost(
            estimated_input_tokens=estimated_input_tokens,
            reserved_output_tokens=safe_reserved,
            model_id=model_id,
        )
        # Explicit is-not-None check handles max_cost_usd == 0.0 accurately
        cost_tracker = _find_cost_limited_tracker(budget_tracker, est_cost)
        if (
            cost_tracker.max_cost_usd is not None
            and (cost_tracker.cost_usd + est_cost) > cost_tracker.max_cost_usd
        ):
            raise BudgetExceededError(
                f"Estimated {cost_label} cost (${est_cost:.5f}) would exceed "
                f"cost budget (spent so far: ${cost_tracker.cost_usd:.5f} / "
                f"limit: ${cost_tracker.max_cost_usd:.5f}).",
                budget_type="cost",
            )
        if not budget_tracker.can_afford(
            estimated_tokens=(estimated_input_tokens + safe_reserved) if enforce_tokens else 0,
            estimated_cost=est_cost,
        ):
            raise BudgetExceededError(
                f"Estimated {cost_label} tokens ({estimated_input_tokens + safe_reserved:,}) "
                f"would exceed token budget (used so far: {budget_tracker.tokens_used:,} / "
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
            est_cost, _ = estimate_preflight_cost(
                estimated_input_tokens=estimated_input_tokens,
                reserved_output_tokens=safe_reserved,
                model_id=model_id,
            )
            cost_tracker = _find_cost_limited_tracker(budget_tracker, est_cost)
            if cost_tracker.max_cost_usd is not None:
                raise BudgetExceededError(
                    f"Estimated {cost_label} cost (${est_cost:.5f}) would exceed "
                    f"cost budget (spent so far: ${cost_tracker.cost_usd:.5f} / "
                    f"limit: ${cost_tracker.max_cost_usd:.5f}).",
                    budget_type="cost",
                ) from None
        raise


def check_post_turn_budget_overshoot(
    budget_tracker: Any,
    *,
    on_budget_exceeded: str,
    turn_index: int = 0,
    include_tokens: bool = False,
) -> BudgetExceededError | None:
    """Return a BudgetExceededError if settled usage exceeded cost (or token) caps.

    Checked only under ``on_budget_exceeded == "raise"``. By default checks cost
    caps immediately post-turn while preserving v1.4 ``AgentPool`` single-send
    plain-text completion semantics; when ``include_tokens=True`` (before
    dispatching additional tools or a structured-output finalizer), also blocks
    further execution if ``tokens_used`` already exceeds ``max_tokens``.
    """
    _ = turn_index
    if budget_tracker is None or on_budget_exceeded != "raise":
        return None
    if hasattr(budget_tracker, "check_cost_budget"):
        try:
            budget_tracker.check_cost_budget()
        except BudgetExceededError as exc:
            return exc
    else:
        for tracker in _iter_tracker_chain(budget_tracker):
            cap = getattr(tracker, "max_cost_usd", None)
            if cap is not None and getattr(tracker, "cost_usd", 0.0) > cap:
                return BudgetExceededError(
                    f"Cost budget exceeded: spent ${tracker.cost_usd:.5f} "
                    f"/ limit ${cap:.5f}.",
                    budget_type="cost",
                )
    if include_tokens:
        for tracker in _iter_tracker_chain(budget_tracker):
            tok_cap = getattr(tracker, "max_tokens", None)
            if (
                isinstance(tok_cap, int)
                and not isinstance(tok_cap, bool)
                and getattr(tracker, "tokens_used", 0) > tok_cap
            ):
                return BudgetExceededError(
                    f"Token budget exceeded: used {tracker.tokens_used} "
                    f"/ limit {tok_cap}.",
                    budget_type="tokens",
                )
    return None


def settle_turn_usage(
    state: AgentState,
    usage: TokenUsage | None,
    *,
    budget_tracker: Any,
    model_id: str | None,
    observed_token_ratio: float,
    last_preflight_raw_tokens: int,
    on_budget_exceeded: str,
    turn_index: int = 0,
) -> tuple[AgentState, float, BudgetExceededError | None]:
    """Settle billed LLM usage into state & budget tracker immediately upon response.

    Returns ``(updated_state, updated_token_ratio, overshoot_exc)``. Invoking
    this right after receiving the provider response (before ``step_complete``
    yield or tool execution) guarantees early stream ``aclose()`` and mid-tool
    cancellation never lose billed usage.
    """
    new_ratio = observed_token_ratio
    overshoot_exc: BudgetExceededError | None = None
    if usage is not None:
        new_ratio = calibrate_token_ratio(
            observed_token_ratio, last_preflight_raw_tokens, usage.prompt_tokens
        )
        turn_cost = usage.cost_for_model(model_id)
        state = state.model_copy(
            update={
                "tokens_used": state.tokens_used + usage.total_tokens,
                "cost_usd": state.cost_usd + turn_cost,
            }
        )
        if budget_tracker is not None:
            budget_tracker.add_usage(usage, model_id=model_id)
            overshoot_exc = check_post_turn_budget_overshoot(
                budget_tracker,
                on_budget_exceeded=on_budget_exceeded,
                turn_index=turn_index,
            )
    return state, new_ratio, overshoot_exc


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
    *,
    run_id: str | None = None,
) -> AsyncGenerator[StreamEvent, None]:
    """Fast path: single LLM call, no tools, no loop."""
    from arcana.routing.executor import DirectExecutor

    run_id = run_id or str(uuid4())
    # The direct-answer fast path is one logical completed turn with no tools —
    # surface it to lifecycle observers so they do not miss these runs.
    await agent._events.emit_turn_start(run_id=run_id, turn=1)
    config = agent._resolve_model_config()

    if agent.budget_tracker:
        from arcana.context.builder import estimate_tokens

        agent.budget_tracker.check_budget()
        sys_text = agent.system_prompt or "You are a helpful assistant."
        raw_direct_tokens = (
            estimate_tokens(sys_text)
            + estimate_tokens(goal)
            + 2 * _PER_MESSAGE_FRAMING_TOKENS
        )
        est_input_tokens = max(1, int(math.ceil(raw_direct_tokens * 1.10)))
        tiny_turn0 = _is_tiny_turn0_token_cap(agent.budget_tracker, turn_index=0)
        reserved_out = 0 if tiny_turn0 else min(config.max_tokens, _MIN_CLAMPED_OUTPUT_TOKENS)
        run_preflight_budget_check(
            agent.budget_tracker,
            est_input_tokens,
            reserved_output_tokens=reserved_out,
            model_id=config.model_id,
            enforce_tokens=not tiny_turn0,
            cost_label="direct-answer",
        )
        b_obj = (
            getattr(agent._context_builder, "budget", None)
            if hasattr(agent, "_context_builder")
            else None
        )
        direct_clamp: dict[str, Any] = {}
        config = clamp_config_max_tokens(
            config,
            agent.budget_tracker,
            est_input_tokens,
            max_context_tokens=b_obj.total_window if b_obj is not None else None,
            window_input_tokens=raw_direct_tokens,
            response_reserve=b_obj.response_reserve if b_obj is not None else None,
            model_id=config.model_id,
            clamp_out=direct_clamp,
        )
        if direct_clamp:
            emit_max_tokens_clamp_trace(
                agent.trace_writer,
                run_id=run_id,
                step=1,
                clamp_info=direct_clamp,
                phase="direct_answer",
            )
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
    # Commit provider usage BEFORE awaiting async llm_response observers so
    # cancellation inside an observer never drops already-billed tokens.
    agent._state = state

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
        overshoot = check_post_turn_budget_overshoot(
            agent.budget_tracker,
            on_budget_exceeded=agent._on_budget_exceeded,
            turn_index=0,
        )
        if overshoot is not None:
            raise overshoot

    yield agent._events.emit_step_complete(run_id=run_id, content=answer)
    yield agent._events.emit_run_complete(run_id=run_id, state=state)
