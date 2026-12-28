"""Relevance scoring, L0-L3 fidelity grading, Phase 0 tool pruning, and truncation.

Internal module extracted from :mod:`arcana.context.compression`.
Contains pure/stateless helpers for:
- Keyword extraction and relevance scoring against the active goal
- Phase 0 cache-friendly tool-result pruning with provenance markers
- Atomic ``assistant(tool_calls)`` + ``tool`` grouping and tail alignment
- L0-L3 fidelity degradation and relevance-aware tail-preserve compression
- Aggressive turn-pair truncation fallback
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from arcana.context._compaction_ops import build_message_decisions, msg_role
from arcana.contracts.context import ContextDecision, ContextStrategy, TokenBudget
from arcana.contracts.llm import Message, MessageRole
from arcana.utils.tokens import _content_text


def _extract_keywords(text: str) -> set[str]:
    """Extract simple keywords from text for relevance matching."""
    words = re.findall(r"[a-zA-Z_]\w{2,}", text.lower())
    return set(words)


extract_keywords = _extract_keywords


# ------------------------------------------------------------------
# Phase 0: Zero-cost tool result pruning
# ------------------------------------------------------------------


def prune_stale_tool_results(
    messages: list[Message],
    *,
    strategy: ContextStrategy,
    budget: TokenBudget,
    committed_prune_boundary: int,
    recall_enabled: bool,
    current_turn: int,
) -> tuple[list[Message], int, int, dict[int, int], int]:
    """Zero-cost pruning: replace old tool results with summary placeholders.

    Rules:
    - Only prune messages with role "tool"
    - Only prune if the message is in the "stale" region (before the recent tail)
    - The recent tail is defined as the last ``staleness_turns * 3`` messages
      (each turn typically has ~3 messages: user/assistant/tool)
    - Do NOT prune failed tool messages (``_tool_success is False``)
    - Replace pruned messages with a shorter addressable placeholder preserving
      the first N chars (configurable via ``tool_result_prune_max_chars``).

    Returns:
        ``(pruned_messages, count_pruned, tokens_saved, pruning_info, new_boundary)``
        where ``pruning_info`` maps pruned message index -> original token count
        and ``new_boundary`` is the updated discrete prune watermark.
    """
    _ = current_turn  # Kept for signature clarity and future turn-aware policies
    if strategy.mode == "off":
        return messages, 0, 0, {}, committed_prune_boundary

    staleness_turns = strategy.tool_result_staleness_turns
    max_chars = strategy.tool_result_prune_max_chars

    # Recent tail boundary: messages within this index range are "recent"
    recent_count = staleness_turns * 3
    stale_boundary = len(messages) - recent_count

    if stale_boundary <= 0:
        # All messages are recent — nothing to prune
        return messages, 0, 0, {}, committed_prune_boundary

    # Cache-friendly KV prefix preservation (DSH-inspired):
    # Below tool_result_prune_min_utilization, avoid mutating old messages
    # at all so provider prefix caches stay 100% hot. Above the floor,
    # advance the prune watermark in discrete epochs (batch_stride) instead
    # of shifting by ~3 messages every turn.
    new_boundary = committed_prune_boundary
    min_util = strategy.tool_result_prune_min_utilization
    if min_util > 0.0 and strategy.mode != "always_compress":
        raw_total = sum(m.token_count for m in messages)
        raw_util = raw_total / max(budget.total_window, 1)
        if new_boundary == 0 and raw_util < min_util:
            return messages, 0, 0, {}, new_boundary
        batch_stride = max(recent_count, 1)
        if new_boundary == 0:
            new_boundary = stale_boundary
        elif stale_boundary < new_boundary:
            new_boundary = stale_boundary
        elif (
            stale_boundary - new_boundary >= batch_stride
            or raw_util >= strategy.passthrough_threshold
        ):
            new_boundary = stale_boundary
        effective_boundary = min(new_boundary, stale_boundary)
    else:
        effective_boundary = stale_boundary

    result: list[Message] = []
    count_pruned = 0
    tokens_saved = 0
    pruning_info: dict[int, int] = {}

    # Map tool_call_id -> tool name from assistant messages so pruned tool
    # headers include `tool=<name>` even when msg.name is unset.
    tool_name_by_call_id: dict[str, str] = {}
    for m in messages:
        if m.tool_calls:
            for tc in m.tool_calls:
                if tc.id and tc.name:
                    tool_name_by_call_id[tc.id] = tc.name

    for i, msg in enumerate(messages):
        # Only prune messages in the committed stale region
        if i >= effective_boundary:
            result.append(msg)
            continue

        role = msg_role(msg)
        if role != "tool":
            result.append(msg)
            continue

        content = _content_text(msg.content)

        # Already spilled on arrival or previously pruned — keep byte-stable!
        if content.startswith("[arcana:spilled") or content.startswith("[arcana:tool-pruned"):
            result.append(msg)
            continue

        # Never prune failed tool results (structured signal from
        # ToolResult.success, G3 — replaces brittle substring matching).
        if msg._tool_success is False:
            result.append(msg)
            continue

        # Prune: replace with unified addressable arcana: placeholder (M1).
        # Only advertise `recall(...)` when `recall_enabled` is True.
        original_tokens = msg.token_count
        preview = content[:max_chars]
        ref_part = f" ref=t{msg._turn}" if msg._turn is not None else ""
        tool_name = msg.name or (
            tool_name_by_call_id.get(msg.tool_call_id)
            if msg.tool_call_id
            else None
        )
        tool_part = f" tool={tool_name}" if tool_name else ""
        recall_part = (
            f' · recall(turn={msg._turn}, include="tool_calls")'
            if (recall_enabled and msg._turn is not None)
            else ""
        )
        pruned_content = (
            f"[arcana:tool-pruned{ref_part}{tool_part} "
            f"was≈{original_tokens}tok{recall_part}]\n{preview}"
        )
        pruned_msg = Message(
            role=msg.role,
            content=pruned_content,
            name=msg.name,
            tool_call_id=msg.tool_call_id,
        )
        pruned_msg._tool_success = msg._tool_success
        pruned_msg._turn = msg._turn
        pruned_msg._origin_index = msg._origin_index
        pruned_tokens = pruned_msg.token_count
        saved = max(0, original_tokens - pruned_tokens)

        count_pruned += 1
        tokens_saved += saved
        pruning_info[i] = original_tokens
        result.append(pruned_msg)

    return result, count_pruned, tokens_saved, pruning_info, new_boundary


# ------------------------------------------------------------------
# Aggressive truncation
# ------------------------------------------------------------------


def aggressive_truncate_per_index(
    input_messages: list[Message],
    kept_messages: list[Message],
) -> dict[int, dict[str, Any]]:
    """Compute per-index decisions for ``aggressive_truncate``.

    Output indices are against ``input_messages``. Kept messages (identity-wise)
    get ``reason=aggressive_truncate_kept``; the rest are dropped.
    """
    kept_ids = {id(m) for m in kept_messages}
    per_index: dict[int, dict[str, Any]] = {}
    for i, msg in enumerate(input_messages):
        if id(msg) in kept_ids:
            per_index[i] = {
                "outcome": "kept",
                "reason": "aggressive_truncate_kept",
                "token_count_after": msg.token_count,
            }
        else:
            per_index[i] = {
                "outcome": "dropped",
                "reason": "aggressive_truncate_drop",
                "token_count_after": 0,
            }
    return per_index


def aggressive_truncate(
    messages: list[Message],
    *,
    keep_turns: int,
) -> list[Message]:
    """Keep system message + last N user/assistant turn pairs only."""
    if not messages:
        return messages

    # Always keep system message (first)
    head = messages[:1]
    rest = messages[1:]

    # Collect recent turn pairs from the end.
    # A "turn" is a user message + assistant response (possibly with tool messages).
    kept: list[Message] = []
    turns_seen = 0
    for msg in reversed(rest):
        role = msg.role if isinstance(msg.role, str) else msg.role.value
        kept.append(msg)
        if role == "user":
            turns_seen += 1
            if turns_seen >= keep_turns:
                break

    kept.reverse()
    # Never leave an orphaned leading tool message without its preceding
    # assistant tool_calls message.
    while kept and (
        kept[0].role.value if hasattr(kept[0].role, "value") else str(kept[0].role)
    ) == "tool":
        kept.pop(0)
    return head + kept


# ------------------------------------------------------------------
# Atomic tool-call grouping, fidelity degradation & relevance scoring
# ------------------------------------------------------------------


def align_tail_start(
    messages: list[Message],
    keep_head: int,
    tail_start_idx: int,
) -> int:
    """Ensure the middle/tail split never bisects an assistant(tool_calls)+tool group."""
    idx = max(keep_head, min(tail_start_idx, len(messages)))
    # If tail begins on a tool result, pull the entire preceding tool-call
    # group (including its owning assistant message) into tail.
    while idx > keep_head and idx < len(messages) and msg_role(messages[idx]) == "tool":
        idx -= 1
    return idx


def group_atomic_units(messages: list[Message]) -> list[list[int]]:
    """Group message indices so assistant(tool_calls) + its tool results stay atomic."""
    groups: list[list[int]] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        if msg_role(msg) == "assistant" and msg.tool_calls:
            group = [i]
            j = i + 1
            while j < n and msg_role(messages[j]) == "tool":
                group.append(j)
                j += 1
            groups.append(group)
            i = j
        else:
            groups.append([i])
            i += 1
    return groups


def apply_fidelity(
    msg: Message,
    level: int,
    *,
    recall_enabled: bool = False,
) -> Message:
    """Build a compressed copy of ``msg`` at fidelity level L0..L3.

    L0/L1/L2 preserve ``role``, ``tool_calls``, ``tool_call_id``, and ``name``
    so OpenAI/DeepSeek/Anthropic wire pairing stays valid. L3 converts the
    message (always together with its entire atomic tool group) into a plain
    user summary tag without tool metadata.

    All compression headers use the unified ``[arcana:compressed ...]`` format
    (M1) and ONLY mention ``recall(...)`` when ``recall_enabled=True``.
    """
    if level == 0:
        new_msg = msg.model_copy()
        new_msg._fidelity = 0
        new_msg._tool_success = msg._tool_success
        new_msg._turn = msg._turn
        new_msg._origin_index = msg._origin_index
        return new_msg

    content = _content_text(msg.content)
    role_str = msg_role(msg)
    was_tok = msg.token_count
    ref_part = f" ref=t{msg._turn}" if msg._turn is not None else ""
    recall_part = (
        f" · recall(turn={msg._turn})"
        if (recall_enabled and msg._turn is not None)
        else ""
    )

    if level == 1:
        if msg.content is None and msg.tool_calls:
            new_content: str | None = None
        else:
            new_content = content[:300] + "..." if len(content) > 300 else content
        new_msg = msg.model_copy(update={"content": new_content})
        new_msg._cached_tokens = None
        new_msg._fidelity = 1
        new_msg._tool_success = msg._tool_success
        new_msg._turn = msg._turn
        new_msg._origin_index = msg._origin_index
        return new_msg

    if level == 2:
        if msg.content is None and msg.tool_calls:
            new_content = None
        else:
            trunc = content[:80] + "..." if len(content) > 80 else content
            new_content = (
                f"[arcana:compressed{ref_part} level=L2 "
                f"was≈{was_tok}tok{recall_part}] {trunc}"
            )
        new_msg = msg.model_copy(update={"content": new_content})
        new_msg._cached_tokens = None
        new_msg._fidelity = 2
        new_msg._tool_success = msg._tool_success
        new_msg._turn = msg._turn
        new_msg._origin_index = msg._origin_index
        return new_msg

    # L3: tag only (caller guarantees entire tool group moves to L3 atomically)
    new_msg = Message(
        role=MessageRole.USER,
        content=(
            f"[arcana:compressed{ref_part} level=L3 role={role_str} "
            f"was≈{was_tok}tok{recall_part}]"
        ),
    )
    new_msg._fidelity = 3
    new_msg._turn = msg._turn
    new_msg._origin_index = msg._origin_index
    return new_msg


def relevance_score(msg: Message, goal_keywords: set[str]) -> float:
    """Score a message's relevance to the current goal.

    Higher score = more detail preserved during compression.
    """
    content = _content_text(msg.content).lower()
    role = msg.role if isinstance(msg.role, str) else msg.role.value
    score = 0.0

    # Role-based base score
    if role == "tool":
        score += 0.5  # Tool results often contain key data
    elif role == "assistant":
        score += 0.3
    elif role == "user":
        score += 0.2

    # Keyword overlap with goal
    if goal_keywords:
        msg_keywords = _extract_keywords(content)
        overlap = len(goal_keywords & msg_keywords)
        score += min(overlap * 0.1, 0.4)

    # Error/diagnosis content is always important
    if "error" in content or "failed" in content or "recovery" in content:
        score += 0.3

    return min(score, 1.0)


# ------------------------------------------------------------------
# L0-L3 relevance-aware compression
# ------------------------------------------------------------------


def compress_with_relevance(
    messages: list[Message],
    *,
    budget: int,
    turn: int,
    messages_in: int,
    effective_tool_tokens: int,
    memory_injected: bool,
    strategy: ContextStrategy,
    token_budget: TokenBudget,
    recall_enabled: bool,
    goal_keywords: set[str],
    p0_info: dict[int, int] | None = None,
    relevance_score_fn: Callable[[Message], float] | None = None,
    apply_fidelity_fn: Callable[..., Message] | None = None,
) -> tuple[list[Message], ContextDecision]:
    """Compress messages using relevance-aware L0-L3 fidelity degradation.

    Tool-call groups (assistant with ``tool_calls`` + matching ``tool`` results)
    are treated atomically so wire-level tool pairing is never broken.
    """
    p0_info = p0_info or {}
    score_fn = relevance_score_fn or (lambda m: relevance_score(m, goal_keywords))
    fidelity_fn = apply_fidelity_fn or apply_fidelity

    keep_head = 1  # system prompt
    keep_tail = min(len(messages) - keep_head, strategy.tail_preserve_keep_recent)

    raw_tail_start = len(messages) - keep_tail if keep_tail > 0 else len(messages)
    tail_start_idx = align_tail_start(messages, keep_head, raw_tail_start)

    head = messages[:keep_head]
    tail = messages[tail_start_idx:]
    middle = messages[keep_head:tail_start_idx]
    # Original absolute index in `messages` for each middle position
    middle_orig_indices = list(range(keep_head, keep_head + len(middle)))

    head_tokens = sum(m.token_count for m in head)
    tail_tokens = sum(m.token_count for m in tail)
    summary_budget = budget - head_tokens - tail_tokens - 100  # margin

    compressed_descs: list[str] = []
    for msg in middle:
        role = msg_role(msg)
        content = _content_text(msg.content)
        trunc = content[:80] + "..." if len(content) > 80 else content
        compressed_descs.append(f"{role}:{trunc}")

    if summary_budget <= 0 or not middle:
        # No room for summaries — drop middle entirely
        per_index: dict[int, dict[str, Any]] = {}
        for i in range(keep_head):
            per_index[i] = {"outcome": "kept", "reason": "tail_preserve_head"}
        for orig_idx in middle_orig_indices:
            per_index[orig_idx] = {
                "outcome": "dropped",
                "reason": "tail_preserve_no_budget_for_middle",
                "token_count_after": 0,
            }
        for i in range(tail_start_idx, len(messages)):
            per_index[i] = {"outcome": "kept", "reason": "tail_preserve_tail"}
        decision = ContextDecision(
            turn=turn,
            strategy="tail_preserve",
            budget_total=budget,
            budget_used=head_tokens + tail_tokens,
            budget_tools=effective_tool_tokens,
            budget_reserve=token_budget.response_reserve,
            messages_in=messages_in,
            messages_out=len(head) + len(tail),
            compressed_count=len(middle),
            memory_injected=memory_injected,
            history_compressed=True,
            compressed_messages=compressed_descs,
            decisions=build_message_decisions(
                messages,
                per_index=per_index,
                phase0_info=p0_info,
            ),
            explanation=f"No budget for summary, {len(middle)} messages dropped",
        )
        return head + tail, decision

    # Score middle messages and group assistant(tool_calls)+tool atomically
    per_msg_scores = [score_fn(msg) for msg in middle]
    raw_groups = group_atomic_units(middle)

    active_groups: list[dict[str, Any]] = []
    fidelity_counts: dict[str, int] = {"L0": 0, "L1": 0, "L2": 0, "L3": 0}

    for g_indices in raw_groups:
        group_score = max(per_msg_scores[idx] for idx in g_indices)
        if group_score >= 0.7:
            init_level = 0
        elif group_score >= 0.4:
            init_level = 1
        elif group_score >= 0.2:
            init_level = 2
        else:
            init_level = 3

        g_orig_indices = [middle_orig_indices[idx] for idx in g_indices]
        g_orig_msgs = [middle[idx] for idx in g_indices]
        g_msg_scores = [per_msg_scores[idx] for idx in g_indices]
        g_fidelity_msgs = [
            fidelity_fn(m, init_level, recall_enabled=recall_enabled)
            for m in g_orig_msgs
        ]
        fidelity_counts[f"L{init_level}"] += len(g_fidelity_msgs)
        active_groups.append(
            {
                "score": group_score,
                "level": init_level,
                "orig_indices": g_orig_indices,
                "orig_msgs": g_orig_msgs,
                "msg_scores": g_msg_scores,
                "fidelity_msgs": g_fidelity_msgs,
            }
        )

    # Track which middle messages got dropped entirely during budget enforcement.
    dropped_orig_indices: set[int] = set()

    def _flatten_middle() -> list[Message]:
        out: list[Message] = []
        for grp in active_groups:
            out.extend(grp["fidelity_msgs"])
        return out

    # Budget enforcement: demote or drop lowest-scored atomic group until under budget
    fidelity_msgs = _flatten_middle()
    result = head + fidelity_msgs + tail
    while sum(m.token_count for m in result) > budget and active_groups:
        # Find lowest-scored group that can still be demoted
        min_grp_idx = -1
        min_score = 999.0
        for gi, grp in enumerate(active_groups):
            if grp["score"] < min_score and grp["level"] < 3:
                min_score = grp["score"]
                min_grp_idx = gi

        if min_grp_idx == -1:
            # All groups at L3 — drop the lowest-scored group atomically
            min_grp_idx = 0
            min_score = 999.0
            for gi, grp in enumerate(active_groups):
                if grp["score"] < min_score:
                    min_score = grp["score"]
                    min_grp_idx = gi
            dropped_grp = active_groups.pop(min_grp_idx)
            dropped_orig_indices.update(dropped_grp["orig_indices"])
        else:
            # Demote the entire group to the next fidelity level atomically
            grp = active_groups[min_grp_idx]
            next_level = grp["level"] + 1
            grp["level"] = next_level
            grp["fidelity_msgs"] = [
                fidelity_fn(orig_m, next_level, recall_enabled=recall_enabled)
                for orig_m in grp["orig_msgs"]
            ]

        fidelity_msgs = _flatten_middle()
        result = head + fidelity_msgs + tail

    used_tokens = sum(m.token_count for m in result)
    original_middle_tokens = sum(m.token_count for m in middle)
    compressed_tokens = sum(m.token_count for m in fidelity_msgs)
    ratio = original_middle_tokens / max(compressed_tokens, 1)

    # Build per-index decisions
    per_index = {}
    for i in range(keep_head):
        per_index[i] = {"outcome": "kept", "reason": "tail_preserve_head"}
    for grp in active_groups:
        level = grp["level"]
        for orig_idx, fmsg, mscore in zip(
            grp["orig_indices"], grp["fidelity_msgs"], grp["msg_scores"], strict=True
        ):
            per_index[orig_idx] = {
                "outcome": "compressed",
                "reason": "tail_preserve_middle_compressed",
                "fidelity": f"L{level}",
                "relevance_score": mscore,
                "token_count_after": fmsg.token_count,
            }
    for orig_idx in dropped_orig_indices:
        per_index[orig_idx] = {
            "outcome": "dropped",
            "reason": "tail_preserve_middle_dropped",
            "token_count_after": 0,
        }
    for i in range(tail_start_idx, len(messages)):
        per_index[i] = {"outcome": "kept", "reason": "tail_preserve_tail"}

    decision = ContextDecision(
        turn=turn,
        strategy="tail_preserve",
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
            per_index=per_index,
            phase0_info=p0_info,
        ),
        explanation=(
            f"{len(middle)} messages fidelity-compressed ({ratio:.1f}x), "
            f"budget {used_tokens}/{budget} tokens ({used_tokens * 100 // budget}% full)"
            if budget > 0
            else f"{len(middle)} messages fidelity-compressed ({ratio:.1f}x), budget exhausted"
        ),
    )
    return result, decision
