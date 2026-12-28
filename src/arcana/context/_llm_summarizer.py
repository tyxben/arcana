"""Gateway-backed LLM summarization, prefix-cache compaction, and async orchestration.

Internal module extracted from :mod:`arcana.context.compression`.
Handles:
- Summarization prompt construction (same-prefix KV-cache mode & standalone mode)
- Compression model resolution and pre-flight token/cost budget gating
- Async LLM summarization invocation with lifecycle events and usage callbacks
- Citation validation, summary header formatting, and fallback to keyword compression
"""

from __future__ import annotations

import logging
import math as _math
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from arcana.context._compaction_ops import (
    CompactionOp,
    _validate_summary_turn_refs,
    build_message_decisions,
    msg_role,
)
from arcana.context._truncation import align_tail_start
from arcana.contracts.context import ContextDecision, ContextStrategy, TokenBudget
from arcana.contracts.lifecycle import LLMRequestEvent, LLMResponseEvent
from arcana.contracts.llm import LLMRequest, Message, MessageRole, ModelConfig
from arcana.utils.hashing import canonical_hash
from arcana.utils.models import estimate_preflight_cost
from arcana.utils.tokens import _content_text, estimate_tokens

if TYPE_CHECKING:
    from arcana.gateway.registry import ModelGatewayRegistry

logger = logging.getLogger("arcana.context.compression")

# Minimum token count in the middle section to justify an LLM compression call.
# Below this threshold, keyword-based compression is sufficient.
_LLM_COMPRESSION_THRESHOLD = 2000

_LEADING_THINK_RE = re.compile(
    r"^\s*<think\b[^>]*>.*?</think>\s*",
    re.DOTALL | re.IGNORECASE,
)


def _strip_leading_think(text: str) -> str:
    """Remove leading ``<think>...</think>`` reasoning blocks if present."""
    return _LEADING_THINK_RE.sub("", text).strip()


def build_llm_compression_request(
    messages: list[Message],
    *,
    budget_tokens: int,
    goal: str | None,
    strategy: ContextStrategy,
    valid_turns: set[int],
    prefix_messages: list[Message] | None = None,
) -> tuple[LLMRequest, int]:
    """Construct the LLM summarization request (same-prefix or standalone).

    When ``strategy.prefix_cache_compaction`` is enabled and ``prefix_messages``
    has no tool-call/tool-result blocks (which providers like Anthropic reject
    when ``tools`` are omitted), replays the warm conversation prefix
    byte-for-byte with a trailing compaction prompt. Otherwise builds the
    provider-universal standalone 2-message summarizer request.

    Returns ``(request, max_summary_tokens)``.
    """
    target_summary_tokens = min(budget_tokens, 500)
    # Give reasoning models (Kimi, MiniMax, Claude thinking, etc.) enough
    # output token headroom to complete internal reasoning and still emit a
    # concise summary; ``format_llm_summary`` enforces ``budget_tokens`` on
    # the visible summary text afterwards.
    api_max_summary_tokens = max(target_summary_tokens, 2048)

    goal_instruction = ""
    if goal:
        goal_instruction = (
            f"\nThe user's current goal is: {goal}\n"
            "Preserve details relevant to this goal."
        )

    cite_instruction = (
        " Cite the source turn after each bullet in parentheses (e.g. '(t3)'), "
        f"using only turn numbers from {sorted(valid_turns)}."
        if valid_turns
        else ""
    )

    # Anthropic rejects requests containing tool_use / tool_result blocks
    # when `tools` is omitted. Only use same-prefix compaction when the
    # prefix contains no tool blocks; otherwise use standalone text summary.
    prefix_has_tool_blocks = bool(prefix_messages) and any(
        bool(m.tool_calls) or msg_role(m) == "tool"
        for m in (prefix_messages or ())
    )
    if (
        strategy.prefix_cache_compaction
        and prefix_messages
        and not prefix_has_tool_blocks
    ):
        # Same-prefix compaction: preserve exact warm prefix bytes and
        # append a single trailing user instruction.
        compaction_messages: list[Message] = list(prefix_messages)
        if msg_role(compaction_messages[-1]) == "user":
            compaction_messages.append(
                Message(
                    role=MessageRole.ASSISTANT,
                    content="Ready to summarize the conversation above.",
                )
            )
        tail_prompt = (
            "Summarize the conversation above concisely for context compaction. "
            "Keep key facts, decisions, tool results, file paths, identifiers, and errors. "
            "Drop filler and repetition."
            f"{cite_instruction} "
            f"Use at most {target_summary_tokens * 4} characters."
            f"{goal_instruction}"
        )
        compaction_messages.append(
            Message(role=MessageRole.USER, content=tail_prompt)
        )
        return LLMRequest(messages=compaction_messages), api_max_summary_tokens

    conversation_lines: list[str] = []
    for msg in messages:
        role = msg_role(msg)
        content = _content_text(msg.content)
        if len(content) > 1000:
            content = content[:1000] + "..."
        if msg._turn is not None:
            conversation_lines.append(f"[t{msg._turn} {role}] {content}")
        else:
            conversation_lines.append(f"[{role}] {content}")
    conversation_text = "\n".join(conversation_lines)

    prompt = (
        "Summarize the following conversation excerpt concisely. "
        "Keep key facts, decisions, tool results, and errors. "
        "Drop filler and repetition."
        f"{cite_instruction} "
        f"Use at most {target_summary_tokens * 4} characters."
        f"{goal_instruction}\n\n"
        f"---\n{conversation_text}\n---"
    )
    request = LLMRequest(
        messages=[
            Message(
                role=MessageRole.SYSTEM,
                content="You are a conversation summarizer. Be concise.",
            ),
            Message(role=MessageRole.USER, content=prompt),
        ],
    )
    return request, api_max_summary_tokens


def resolve_compression_model_config(
    gateway: ModelGatewayRegistry,
    compression_model: ModelConfig | None,
    *,
    max_summary_tokens: int,
) -> ModelConfig:
    """Resolve the ``ModelConfig`` used for LLM compression calls."""
    if compression_model is not None:
        return compression_model

    provider_name = gateway.default_provider
    if provider_name is None:
        providers = gateway.list_providers()
        if not providers:
            raise RuntimeError("No providers registered in gateway")
        provider_name = providers[0]
    config = ModelConfig(
        provider=provider_name,
        model_id="",  # Will be resolved by provider's default_model
        temperature=0.0,
        max_tokens=max_summary_tokens,
    )
    provider = gateway.get(provider_name)
    if provider and hasattr(provider, "default_model"):
        dm = provider.default_model
        if isinstance(dm, str) and dm:
            config = config.model_copy(update={"model_id": dm})
    return config


def format_llm_summary(
    raw_summary: str,
    *,
    budget_tokens: int,
    valid_turns: set[int],
    recall_enabled: bool,
) -> tuple[str, list[str]]:
    """Validate citations, enforce token budget, and prepend the arcana summary header."""
    summary, invalid_refs = _validate_summary_turn_refs(raw_summary, valid_turns)
    if invalid_refs:
        logger.warning(
            "LLM summary cited nonexistent turns %s (valid turns: %s); stripped",
            invalid_refs,
            sorted(valid_turns),
        )

    # Truncate if it somehow exceeds budget
    while estimate_tokens(summary) > budget_tokens and len(summary) > 10:
        summary = summary[: int(len(summary) * 0.8)]

    if valid_turns:
        t_min, t_max = min(valid_turns), max(valid_turns)
        turns_part = (
            f" turns={t_min}-{t_max}" if t_min != t_max else f" turns={t_min}"
        )
    else:
        turns_part = ""

    if recall_enabled:
        header = (
            f"[arcana:summary{turns_part} · source turns cited; "
            "recall(turn=N) retrieves verbatim]"
        )
    else:
        header = f"[arcana:summary{turns_part} · source turns cited]"

    return f"{header}\n{summary}", invalid_refs


class _CompressionBudgetSkipped(Exception):
    """Internal sentinel raised when remaining budget cannot afford LLM compression."""


async def _compress_with_llm_with_model(
    messages: list[Message],
    budget_tokens: int,
    *,
    gateway: ModelGatewayRegistry,
    compression_model: ModelConfig | None,
    goal: str | None,
    strategy: ContextStrategy,
    recall_enabled: bool,
    turn: int = 0,
    trace_ctx: Any = None,
    prefix_messages: list[Message] | None = None,
    extra_valid_turns: set[int] | None = None,
    emit_lifecycle: Callable[[str, Any], Awaitable[None]] | None = None,
    budget_tracker: Any = None,
    on_usage: Callable[[Any, str | None], None] | None = None,
    token_calibration_ratio: float = 1.0,
) -> tuple[str, Any, list[str], str | None]:
    """Execute an LLM summarization call with optional pre-flight budget gate.

    Returns ``(summary_text, usage, invalid_refs, resolved_model_id)``.
    Raises :class:`_CompressionBudgetSkipped` (without invoking the gateway)
    when ``budget_tracker`` cannot afford the summarization request.

    If ``on_usage`` is supplied, it is invoked **immediately** upon receiving
    a provider response with ``response.usage`` — BEFORE validating summary
    content — so empty/rejected summaries still charge their actual spend.
    """
    # Collect source turns present in the summarized slice PLUS turns
    # already covered by prior committed CompactionOps.
    valid_turns: set[int] = {
        msg._turn for msg in messages if msg._turn is not None
    }
    if extra_valid_turns:
        valid_turns |= extra_valid_turns

    request, max_summary_tokens = build_llm_compression_request(
        messages,
        budget_tokens=budget_tokens,
        goal=goal,
        strategy=strategy,
        valid_turns=valid_turns,
        prefix_messages=prefix_messages,
    )
    config = resolve_compression_model_config(
        gateway,
        compression_model,
        max_summary_tokens=max_summary_tokens,
    )

    if budget_tracker is not None:
        from arcana.gateway.base import BudgetExceededError
        from arcana.utils.models import (
            DEFAULT_FALLBACK_OUTPUT_COST_PER_1M,
            get_model_capabilities,
        )

        # Conservative estimate including system/message framing (+64 base, +8/msg)
        # and at least a 1.35x density cushion (scaled up by any higher observed
        # provider tokenization ratio from the main turn loop) so standalone
        # summarizer prompts cannot overshoot tight remaining token budgets.
        raw_comp_tokens = (
            sum(m.token_count for m in request.messages)
            + 8 * len(request.messages)
            + 64
        )
        raw_ratio = float(token_calibration_ratio)
        eff_comp_ratio = (
            max(0.35, raw_ratio * 1.25)
            if raw_ratio < 1.0
            else max(1.35, min(2.5, raw_ratio))
        )
        est_comp_tokens = int(_math.ceil(raw_comp_tokens * eff_comp_ratio))
        reserved_comp_out = min(config.max_tokens, 256)
        est_comp_cost, _ = estimate_preflight_cost(
            estimated_input_tokens=est_comp_tokens,
            reserved_output_tokens=reserved_comp_out,
            model_id=config.model_id or None,
        )
        check_preflight_fn = getattr(budget_tracker, "check_preflight", None)
        affordable = True
        if callable(check_preflight_fn):
            try:
                check_preflight_fn(
                    est_comp_tokens,
                    reserved_output_tokens=reserved_comp_out,
                    model_id=config.model_id or None,
                )
            except BudgetExceededError:
                affordable = False
        else:
            can_afford_fn = getattr(budget_tracker, "can_afford", None)
            if callable(can_afford_fn):
                affordable = bool(
                    can_afford_fn(
                        estimated_tokens=est_comp_tokens + reserved_comp_out,
                        estimated_cost=est_comp_cost,
                    )
                )
        if not affordable:
            logger.warning(
                "Skipping LLM compression: insufficient remaining budget "
                "(estimated %d+%d tokens / $%.5f for model %s); "
                "falling back to zero-token keyword compression.",
                est_comp_tokens,
                reserved_comp_out,
                est_comp_cost,
                config.model_id or "unknown",
            )
            raise _CompressionBudgetSkipped()

        # Clamp compression output max_tokens to remaining token & cost headroom
        # across the tracker chain so the summary call cannot overshoot caps.
        cap = config.max_tokens
        cur_t: Any = budget_tracker
        seen_t: set[int] = set()
        token_rooms: list[int] = []
        cost_rems: list[float] = []
        while cur_t is not None and id(cur_t) not in seen_t:
            seen_t.add(id(cur_t))
            rem = getattr(cur_t, "tokens_remaining", None)
            if isinstance(rem, int) and not isinstance(rem, bool):
                token_rooms.append(rem - est_comp_tokens)
            crem = getattr(cur_t, "cost_remaining", None)
            if isinstance(crem, (int, float)) and not isinstance(crem, bool):
                cost_rems.append(float(crem))
            cur_t = getattr(cur_t, "parent", None)
        if token_rooms:
            min_tok_room = min(token_rooms)
            if min_tok_room > 0:
                cap = min(cap, min_tok_room)
        if cost_rems:
            in_cost, _ = estimate_preflight_cost(
                estimated_input_tokens=est_comp_tokens,
                reserved_output_tokens=0,
                model_id=config.model_id or None,
            )
            caps = get_model_capabilities(config.model_id) if config.model_id else None
            out_rate = (
                caps.output_cost_per_1m
                if caps is not None and caps.output_cost_per_1m is not None
                else DEFAULT_FALLBACK_OUTPUT_COST_PER_1M
            )
            if out_rate > 0:
                cost_for_out = min(cost_rems) - in_cost
                if cost_for_out > 0:
                    cost_room = int((cost_for_out * 1_000_000) / out_rate)
                    if cost_room > 0:
                        cap = min(cap, cost_room)
        if 1 <= cap < config.max_tokens:
            logger.info(
                "Clamped compression max_tokens from %d to %d (model=%s, est_input=%d)",
                config.max_tokens,
                cap,
                config.model_id,
                est_comp_tokens,
            )
            config = config.model_copy(update={"max_tokens": cap})

    run_id = trace_ctx.run_id if trace_ctx is not None else ""
    if emit_lifecycle is not None:
        await emit_lifecycle(
            "llm_request",
            LLMRequestEvent(
                run_id=run_id,
                turn=turn,
                provider=config.provider,
                model=config.model_id,
                request_digest=canonical_hash(request),
            ),
        )
    llm_start = time.monotonic()
    try:
        response = await gateway.generate(request, config, trace_ctx=trace_ctx)
    except Exception as exc:
        if emit_lifecycle is not None:
            await emit_lifecycle(
                "llm_response",
                LLMResponseEvent(
                    run_id=run_id,
                    turn=turn,
                    provider=config.provider,
                    model=config.model_id,
                    latency_ms=int((time.monotonic() - llm_start) * 1000),
                    success=False,
                    error=str(exc),
                ),
            )
        raise
    resolved_model_id: str | None = response.model or config.model_id or None
    # Account for actual provider usage BEFORE validating summary text so even
    # empty / reasoning-exhausted responses are faithfully charged to budget.
    if response.usage is not None and on_usage is not None:
        on_usage(response.usage, resolved_model_id)
    if emit_lifecycle is not None:
        await emit_lifecycle(
            "llm_response",
            LLMResponseEvent(
                run_id=run_id,
                turn=turn,
                provider=config.provider,
                model=resolved_model_id or "",
                total_tokens=response.usage.total_tokens if response.usage else 0,
                cached_tokens=response.usage.cached_tokens if response.usage else None,
                latency_ms=int((time.monotonic() - llm_start) * 1000),
                finish_reason=response.finish_reason or "",
                success=True,
            ),
        )

    cleaned_summary = _strip_leading_think((response.content or "").strip())
    if not cleaned_summary:
        raise ValueError(
            "LLM summarization returned empty content "
            f"(finish_reason={response.finish_reason!r})"
        )

    formatted_summary, invalid_refs = format_llm_summary(
        cleaned_summary,
        budget_tokens=budget_tokens,
        valid_turns=valid_turns,
        recall_enabled=recall_enabled,
    )
    return formatted_summary, response.usage, invalid_refs, resolved_model_id


async def compress_with_llm(
    messages: list[Message],
    budget_tokens: int,
    *,
    gateway: ModelGatewayRegistry,
    compression_model: ModelConfig | None,
    goal: str | None,
    strategy: ContextStrategy,
    recall_enabled: bool,
    turn: int = 0,
    trace_ctx: Any = None,
    prefix_messages: list[Message] | None = None,
    extra_valid_turns: set[int] | None = None,
    emit_lifecycle: Callable[[str, Any], Awaitable[None]] | None = None,
    budget_tracker: Any = None,
) -> tuple[str, Any, list[str]]:
    """Execute an LLM summarization call and return ``(summary_text, usage, invalid_refs)``."""
    formatted_summary, usage, invalid_refs, _model_id = (
        await _compress_with_llm_with_model(
            messages,
            budget_tokens,
            gateway=gateway,
            compression_model=compression_model,
            goal=goal,
            strategy=strategy,
            recall_enabled=recall_enabled,
            turn=turn,
            trace_ctx=trace_ctx,
            prefix_messages=prefix_messages,
            extra_valid_turns=extra_valid_turns,
            emit_lifecycle=emit_lifecycle,
            budget_tracker=budget_tracker,
        )
    )
    return formatted_summary, usage, invalid_refs


@dataclass
class AsyncCompressionOutcome:
    """Result of :func:`acompress_with_relevance` for the builder to commit."""

    messages: list[Message]
    decision: ContextDecision | None
    committed_op: CompactionOp | None = None
    reset_prune_boundary: bool = False


async def acompress_with_relevance(
    messages: list[Message],
    *,
    budget: int,
    turn: int,
    messages_in: int,
    effective_tool_tokens: int,
    memory_injected: bool,
    strategy: ContextStrategy,
    token_budget: TokenBudget,
    compactions: list[CompactionOp],
    gateway: ModelGatewayRegistry | None,
    compress_with_llm_fn: Callable[..., Awaitable[str]],
    get_invalid_summary_refs_fn: Callable[[], list[str]],
    fallback_fn: Callable[..., list[Message]],
    p0_info: dict[int, int] | None = None,
    trace_ctx: Any = None,
    raw_index_offset: int = 0,
    budget_tracker: Any = None,
) -> AsyncCompressionOutcome:
    """Async compression: uses LLM when available, falls back to keyword-based."""
    p0_info = p0_info or {}
    keep_head = 1
    keep_tail = min(len(messages) - keep_head, strategy.tail_preserve_keep_recent)

    raw_tail_start = len(messages) - keep_tail if keep_tail > 0 else len(messages)
    tail_start_idx = align_tail_start(messages, keep_head, raw_tail_start)

    head = messages[:keep_head]
    tail = messages[tail_start_idx:]
    middle = messages[keep_head:tail_start_idx]

    head_tokens = sum(m.token_count for m in head)
    tail_tokens = sum(m.token_count for m in tail)
    summary_budget = budget - head_tokens - tail_tokens - 100

    middle_tokens = sum(m.token_count for m in middle)

    # Try LLM compression if gateway is available and middle section is large enough
    if (
        gateway is not None
        and middle
        and middle_tokens > _LLM_COMPRESSION_THRESHOLD
        and summary_budget > 0
    ):
        try:
            # Preserve turn numbers already covered by prior committed
            # CompactionOps so a 2nd/3rd consolidated compaction does NOT
            # strip valid turn citations carried forward from epoch 1.
            prior_turns_covered: set[int] = set()
            for prev_op in compactions:
                prior_turns_covered.update(prev_op.turns_covered)

            llm_kwargs: dict[str, Any] = {
                "turn": turn,
                "trace_ctx": trace_ctx,
                "prefix_messages": head + middle,
                "extra_valid_turns": prior_turns_covered,
            }
            if budget_tracker is not None:
                llm_kwargs["budget_tracker"] = budget_tracker

            summary_text = await compress_with_llm_fn(
                middle,
                summary_budget,
                **llm_kwargs,
            )
            summary_msg = Message(role=MessageRole.USER, content=summary_text)
            result = head + [summary_msg] + tail

            # Commit a stable CompactionOp projection over the raw append-only
            # message indices so subsequent turns reuse this exact summary
            # prefix (95%+ KV prefix cache hit, zero redundant LLM summaries).
            committed_op: CompactionOp | None = None
            reset_prune_boundary = False
            raw_end_index = tail_start_idx + raw_index_offset
            if raw_end_index > keep_head:
                turns_covered = sorted(
                    prior_turns_covered
                    | {m._turn for m in middle if m._turn is not None}
                )
                committed_op = CompactionOp(
                    start_index=keep_head,
                    end_index=raw_end_index,
                    summary_content=summary_text,
                    summary_role="user",
                    turns_covered=turns_covered,
                    created_at_turn=turn,
                )
                reset_prune_boundary = True

            used_tokens = sum(m.token_count for m in result)
            compressed_tokens = estimate_tokens(summary_text)
            ratio = middle_tokens / max(compressed_tokens, 1)

            compressed_descs: list[str] = []
            for msg in middle:
                role = msg.role if isinstance(msg.role, str) else msg.role.value
                content = _content_text(msg.content)
                trunc = content[:80] + "..." if len(content) > 80 else content
                compressed_descs.append(f"{role}:{trunc}")

            # Per-index: head kept, middle all summarized, tail kept
            per_index_llm: dict[int, dict[str, Any]] = {}
            for i in range(keep_head):
                per_index_llm[i] = {"outcome": "kept", "reason": "tail_preserve_head"}
            for i in range(keep_head, keep_head + len(middle)):
                per_index_llm[i] = {
                    "outcome": "summarized",
                    "reason": "llm_summarized_into_single",
                    "token_count_after": 0,
                }
            for i in range(tail_start_idx, len(messages)):
                per_index_llm[i] = {"outcome": "kept", "reason": "tail_preserve_tail"}

            invalid_refs = get_invalid_summary_refs_fn()
            invalid_note = (
                f"; stripped invalid turn refs: {', '.join(invalid_refs)}"
                if invalid_refs
                else ""
            )
            decision = ContextDecision(
                turn=turn,
                strategy="llm_summarize",
                budget_total=budget,
                budget_used=used_tokens,
                budget_tools=effective_tool_tokens,
                budget_reserve=token_budget.response_reserve,
                messages_in=messages_in,
                messages_out=len(result),
                compressed_count=len(middle),
                memory_injected=memory_injected,
                history_compressed=True,
                compressed_messages=compressed_descs,
                decisions=build_message_decisions(
                    messages,
                    per_index=per_index_llm,
                    phase0_info=p0_info,
                ),
                explanation=(
                    f"{len(middle)} messages LLM-compressed ({ratio:.1f}x), "
                    f"budget {used_tokens}/{budget} tokens "
                    f"({used_tokens * 100 // budget}% full){invalid_note}"
                    if budget > 0
                    else f"{len(middle)} messages LLM-compressed ({ratio:.1f}x), "
                    f"budget exhausted{invalid_note}"
                ),
            )
            return AsyncCompressionOutcome(
                messages=result,
                decision=decision,
                committed_op=committed_op,
                reset_prune_boundary=reset_prune_boundary,
            )
        except _CompressionBudgetSkipped:
            # Warning already logged; fall back cleanly to zero-token keyword compression.
            pass
        except Exception:
            logger.warning(
                "LLM compression failed, falling back to keyword-based compression",
                exc_info=True,
            )

    # Fall back to sync keyword-based compression
    fallback_messages = fallback_fn(
        messages,
        budget=budget,
        turn=turn,
        messages_in=messages_in,
        effective_tool_tokens=effective_tool_tokens,
        memory_injected=memory_injected,
        p0_info=p0_info,
    )
    return AsyncCompressionOutcome(messages=fallback_messages, decision=None)
