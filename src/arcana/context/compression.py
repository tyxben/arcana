"""Context compression, pruning, compaction projections, and LLM summarization.

Internal module extracted from :mod:`arcana.context.builder` (v1.4.1).
Contains pure/stateless helpers for:
- Phase 0 cache-friendly tool-result pruning & staleness markers
- ``CompactionOp`` projection application, checkpoint serialization, and
  source-turn citation validation
- L0-L3 relevance-aware fidelity compression, atomic tool-call grouping, and
  aggressive truncation
- Gateway-backed LLM summarization (both same-prefix and standalone modes)
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from arcana.contracts.context import (
    ContextDecision,
    ContextReport,
    ContextStrategy,
    MessageDecision,
    TokenBudget,
)
from arcana.contracts.lifecycle import LLMRequestEvent, LLMResponseEvent
from arcana.contracts.llm import LLMRequest, Message, MessageRole, ModelConfig
from arcana.utils.hashing import canonical_hash
from arcana.utils.models import estimate_preflight_cost
from arcana.utils.tokens import _content_text, estimate_tokens

if TYPE_CHECKING:
    from arcana.gateway.registry import ModelGatewayRegistry

logger = logging.getLogger(__name__)

# Minimum token count in the middle section to justify an LLM compression call.
# Below this threshold, keyword-based compression is sufficient.
_LLM_COMPRESSION_THRESHOLD = 2000

_TURN_CITE_GROUP_RE = re.compile(
    r"([\(（])(\s*t\d+(?:\s*[,，、]\s*t\d+)*\s*)([\)）])"
)
_TURN_CITE_SINGLE_RE = re.compile(r"t(\d+)")


def _validate_summary_turn_refs(
    summary: str, valid_turns: set[int]
) -> tuple[str, list[str]]:
    """Strip cited turn references ``(tN)`` not present in ``valid_turns``.

    Returns ``(cleaned_summary, invalid_refs)``. When ``valid_turns`` is empty
    (e.g. messages without ``_turn`` metadata), returns ``(summary, [])`` unchanged.
    """
    if not valid_turns:
        return summary, []

    invalid_refs: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        open_p, inner, close_p = match.group(1), match.group(2), match.group(3)
        nums = [int(n) for n in _TURN_CITE_SINGLE_RE.findall(inner)]
        kept = [f"t{n}" for n in nums if n in valid_turns]
        bad = [f"t{n}" for n in nums if n not in valid_turns]
        if not bad:
            return match.group(0)
        invalid_refs.extend(bad)
        if not kept:
            return ""
        return f"{open_p}{', '.join(kept)}{close_p}"

    cleaned = _TURN_CITE_GROUP_RE.sub(_replace, summary)
    if invalid_refs:
        # Collapse any double spaces left behind after stripping a parenthetical
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"[ \t]+(\n|$)", r"\1", cleaned)
    return cleaned, invalid_refs


# Canonical alias for callers importing from compression.py
validate_summary_turn_refs = _validate_summary_turn_refs


@dataclass
class CompactionOp:
    """Committed append-only projection replacing ``messages[start_index:end_index]``.

    Inspired by DeepSeek Harness ``surfaceOp: { op: 'replace', startSeq, endSeq }``:
    raw conversation history remains append-only (preserving verbatim ``recall``,
    ``resume``, and trace replay), while subsequent turns project the exact same
    summary message in front of newer turns so provider KV prefix caches stay warm
    and LLM summarization is not re-executed on every turn.
    """

    start_index: int
    end_index: int
    summary_content: str
    summary_role: str = "user"
    turns_covered: list[int] = field(default_factory=list)
    created_at_turn: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_index": self.start_index,
            "end_index": self.end_index,
            "summary_content": self.summary_content,
            "summary_role": self.summary_role,
            "turns_covered": list(self.turns_covered),
            "created_at_turn": self.created_at_turn,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CompactionOp:
        return cls(
            start_index=int(data["start_index"]),
            end_index=int(data["end_index"]),
            summary_content=str(data["summary_content"]),
            summary_role=str(data.get("summary_role", "user")),
            turns_covered=[
                int(t) for t in data.get("turns_covered", []) if isinstance(t, int)
            ],
            created_at_turn=int(data.get("created_at_turn", 0)),
        )


def _extract_keywords(text: str) -> set[str]:
    """Extract simple keywords from text for relevance matching."""
    words = re.findall(r"[a-zA-Z_]\w{2,}", text.lower())
    return set(words)


extract_keywords = _extract_keywords


def msg_role(msg: Message) -> str:
    """Return the normalized string role for a ``Message``."""
    return msg.role.value if isinstance(msg.role, MessageRole) else str(msg.role)


# ------------------------------------------------------------------
# CompactionOp serialization & projection
# ------------------------------------------------------------------


def serialize_compactions(
    compactions: list[CompactionOp],
    committed_prune_boundary: int,
) -> dict[str, Any]:
    """Serialize committed compaction projections and prune watermark for checkpoints."""
    return {
        "ops": [op.to_dict() for op in compactions],
        "committed_prune_boundary": committed_prune_boundary,
    }


def deserialize_compactions(
    data: dict[str, Any] | None,
) -> tuple[list[CompactionOp] | None, int | None]:
    """Parse checkpoint compaction data without mutating caller state.

    Returns ``(restored_ops, restored_boundary)`` where ``None`` indicates the
    corresponding field was absent or invalid and should not overwrite state.
    """
    if not isinstance(data, dict):
        return None, None

    restored_ops: list[CompactionOp] | None = None
    raw_ops = data.get("ops")
    if isinstance(raw_ops, list):
        restored: list[CompactionOp] = []
        for item in raw_ops:
            if isinstance(item, dict) and "start_index" in item and "end_index" in item:
                try:
                    restored.append(CompactionOp.from_dict(item))
                except (TypeError, ValueError):
                    continue
        restored_ops = restored

    restored_boundary: int | None = None
    boundary = data.get("committed_prune_boundary")
    if isinstance(boundary, int) and not isinstance(boundary, bool) and boundary >= 0:
        restored_boundary = boundary

    return restored_ops, restored_boundary


def apply_committed_compactions(
    compactions: list[CompactionOp],
    messages: list[Message],
) -> tuple[list[Message], int, int, bool]:
    """Project ``messages`` through committed ``CompactionOp``s without mutating raw history.

    Returns ``(projected_messages, raw_index_offset, shadowed_count, invalidated)``.
    When ``invalidated`` is True, the stored compactions no longer fit ``messages``
    and the caller should reset its compaction state and prune watermark.
    """
    if not compactions:
        return messages, 0, 0, False

    op = compactions[-1]
    if op.start_index < 0 or op.end_index <= op.start_index or op.end_index > len(messages):
        return messages, 0, 0, True

    role = (
        MessageRole(op.summary_role)
        if op.summary_role in MessageRole.__members__.values()
        else MessageRole.USER
    )
    summary_msg = Message(role=role, content=op.summary_content)
    projected = [*messages[: op.start_index], summary_msg, *messages[op.end_index :]]
    shadowed_count = op.end_index - op.start_index
    raw_index_offset = op.end_index - (op.start_index + 1)
    return projected, raw_index_offset, shadowed_count, False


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
# Per-message decision evidence & strategy resolution
# ------------------------------------------------------------------


def build_message_decisions(
    messages: list[Message],
    *,
    per_index: dict[int, dict[str, Any]] | None = None,
    phase0_info: dict[int, int] | None = None,
    default_outcome: str = "kept",
    default_reason: str = "passthrough",
) -> list[MessageDecision]:
    """Build one ``MessageDecision`` per message in the strategy input list.

    ``per_index`` maps message index -> dict with keys:
      ``outcome``, ``reason``, ``fidelity`` (opt), ``relevance_score`` (opt),
      ``token_count_after`` (opt).

    ``phase0_info`` maps indices pruned by Phase 0 -> original token count.
    These indices are merged into the final decisions so Phase 0 pruning
    is visible even when the strategy keeps the (pruned) message.
    """
    per_index = per_index or {}
    phase0_info = phase0_info or {}
    out: list[MessageDecision] = []
    for i, msg in enumerate(messages):
        role = msg.role if isinstance(msg.role, str) else msg.role.value
        msg_ref = f"t{msg._turn}" if msg._turn is not None else None
        # token_count_before: original pre-pruning value if Phase 0 pruned it
        before = phase0_info.get(i, msg.token_count)
        entry = per_index.get(i)
        if entry is None:
            if i in phase0_info:
                # Strategy left it alone — attribute to Phase 0 pruning
                out.append(
                    MessageDecision(
                        index=i,
                        role=role,
                        outcome="compressed",
                        reason="stale_tool_result",
                        ref=msg_ref,
                        token_count_before=before,
                        token_count_after=msg.token_count,
                    )
                )
            else:
                # Default — typically "kept / passthrough"
                after = msg.token_count if default_outcome == "kept" else 0
                out.append(
                    MessageDecision(
                        index=i,
                        role=role,
                        outcome=default_outcome,  # type: ignore[arg-type]
                        reason=default_reason,
                        ref=msg_ref,
                        token_count_before=msg.token_count,
                        token_count_after=after,
                    )
                )
        else:
            outcome = entry.get("outcome", default_outcome)
            reason = entry.get("reason", default_reason)
            if i in phase0_info:
                reason = f"stale_tool_result+{reason}" if reason else "stale_tool_result"
            raw_after = entry.get("token_count_after")
            after_int: int
            if raw_after is None:
                after_int = 0 if outcome == "dropped" else msg.token_count
            else:
                after_int = int(raw_after)
            out.append(
                MessageDecision(
                    index=i,
                    role=role,
                    outcome=outcome,
                    fidelity=entry.get("fidelity"),
                    relevance_score=entry.get("relevance_score"),
                    token_count_before=before,
                    token_count_after=after_int,
                    reason=reason,
                    ref=msg_ref,
                )
            )
    return out


def resolve_strategy_name(strategy: ContextStrategy, utilization: float) -> str:
    """Resolve the compression strategy name based on mode and utilization."""
    mode = strategy.mode
    if mode == "off":
        return "passthrough"
    if mode == "always_compress":
        return "tail_preserve"
    # adaptive mode (default)
    if utilization < strategy.passthrough_threshold:
        return "passthrough"
    if utilization < strategy.tail_preserve_threshold:
        return "tail_preserve"
    if utilization < strategy.llm_summarize_threshold:
        return "llm_summarize"
    return "aggressive_truncate"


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
# Hard context window ceiling enforcement
# ------------------------------------------------------------------

# Minimum preserved original content length (chars) when window-truncating a message.
_WINDOW_TRUNCATE_MIN_CHARS = 120
# Approximate token overhead of the truncation marker itself:
# "\n... [arcana:window-truncated N chars to fit context limit] ...\n"
_WINDOW_TRUNCATE_MARKER_TOKENS = 18


def _clone_message_with_content(msg: Message, new_content: Any) -> Message:
    """Return a copy of ``msg`` with ``new_content`` and reset token cache."""
    copy = msg.model_copy(update={"content": new_content})
    copy._cached_tokens = None
    copy._fidelity = msg._fidelity
    copy._tool_success = msg._tool_success
    copy._turn = msg._turn
    copy._origin_index = msg._origin_index
    copy._verbatim_content = msg._verbatim_content
    for extra_attr in ("_pinned", "_pin_id", "_pin_label"):
        if hasattr(msg, extra_attr):
            setattr(copy, extra_attr, getattr(msg, extra_attr))
    return copy


def _truncate_text_head_tail(text: str, target_chars: int) -> str:
    """Truncate ``text`` keeping head + tail + arcana window-truncated marker."""
    keep_total = max(_WINDOW_TRUNCATE_MIN_CHARS, target_chars)
    if len(text) <= keep_total:
        return text
    keep_head = (keep_total * 2) // 3
    keep_tail = keep_total - keep_head
    omitted = len(text) - keep_total
    marker = f"\n... [arcana:window-truncated {omitted} chars to fit context limit] ...\n"
    candidate = (
        f"{text[:keep_head]}{marker}{text[-keep_tail:]}"
        if keep_tail > 0
        else f"{text[:keep_head]}{marker}"
    )
    if len(candidate) >= len(text):
        return text
    return candidate


def _message_text_len(msg: Message) -> int:
    """Return total character count of shrinkable text in ``msg``."""
    if msg.content is None:
        return 0
    if isinstance(msg.content, str):
        return len(msg.content)
    return sum(
        len(blk.text)
        for blk in msg.content
        if getattr(blk, "type", None) == "text" and isinstance(blk.text, str)
    )


def _is_message_shrinkable(orig_msg: Message) -> bool:
    """Return True if truncating ``orig_msg`` to the floor can actually reduce tokens."""
    if orig_msg.content is None:
        return False
    if isinstance(orig_msg.content, str):
        text = orig_msg.content
        if len(text) <= _WINDOW_TRUNCATE_MIN_CHARS:
            return False
        floored = _truncate_text_head_tail(text, _WINDOW_TRUNCATE_MIN_CHARS)
        return floored != text and estimate_tokens(floored) < orig_msg.token_count
    # Multimodal list[ContentBlock]: check whether any text block can shrink.
    return any(
        getattr(blk, "type", None) == "text"
        and isinstance(blk.text, str)
        and len(blk.text) > _WINDOW_TRUNCATE_MIN_CHARS
        and _truncate_text_head_tail(blk.text, _WINDOW_TRUNCATE_MIN_CHARS) != blk.text
        for blk in orig_msg.content
    )


def _shrink_message_to_chars(orig_msg: Message, target_chars: int) -> Message:
    """Return a copy of ``orig_msg`` truncated from original text to ``target_chars``."""
    if orig_msg.content is None:
        return orig_msg

    if isinstance(orig_msg.content, str):
        new_text = _truncate_text_head_tail(orig_msg.content, target_chars)
        if new_text == orig_msg.content:
            return orig_msg
        return _clone_message_with_content(orig_msg, new_text)

    blocks = orig_msg.content
    text_indices = [
        idx
        for idx, blk in enumerate(blocks)
        if getattr(blk, "type", None) == "text"
        and isinstance(blk.text, str)
        and len(blk.text) > _WINDOW_TRUNCATE_MIN_CHARS
    ]
    if not text_indices:
        return orig_msg

    total_text_chars = sum(len(blocks[idx].text or "") for idx in text_indices)
    new_blocks = list(blocks)
    changed = False
    for idx in text_indices:
        blk = blocks[idx]
        blk_text = blk.text or ""
        share = max(
            _WINDOW_TRUNCATE_MIN_CHARS,
            int(target_chars * (len(blk_text) / max(total_text_chars, 1))),
        )
        truncated = _truncate_text_head_tail(blk_text, share)
        if truncated != blk_text:
            new_blocks[idx] = blk.model_copy(update={"text": truncated})
            changed = True
    if not changed:
        return orig_msg
    return _clone_message_with_content(orig_msg, new_blocks)


def _shrink_indices_to_budget(
    result: list[Message],
    originals: list[Message],
    indices: list[int],
    *,
    target_tokens: int,
) -> None:
    """Proportionally shrink the largest messages in ``indices`` to fit ``target_tokens``.

    Always derives truncated text from ``originals[i]`` so multi-pass refinement
    never nests truncation markers and never mutates caller-owned ``Message``s.
    """
    if not indices:
        return

    current_char_limits: dict[int, int] = {i: _message_text_len(originals[i]) for i in indices}

    for _pass in range(6):
        cur_sum = sum(result[i].token_count for i in indices)
        if cur_sum <= target_tokens:
            return

        shrinkable: list[int] = []
        fixed_tokens = 0
        for i in indices:
            if _is_message_shrinkable(originals[i]) and current_char_limits[i] > _WINDOW_TRUNCATE_MIN_CHARS:
                shrinkable.append(i)
            else:
                fixed_tokens += result[i].token_count

        if not shrinkable:
            return

        remaining_budget = max(0, target_tokens - fixed_tokens)

        # Classic water-filling: keep smaller messages intact when only oversized
        # messages need to shrink to fit ``remaining_budget``.
        shrinkable.sort(key=lambda idx: (result[idx].token_count, idx))
        sum_smaller = 0
        split_at = 0
        for k, idx in enumerate(shrinkable):
            remaining_count = len(shrinkable) - k
            if sum_smaller + remaining_count * result[idx].token_count <= remaining_budget:
                sum_smaller += result[idx].token_count
                split_at = k + 1
            else:
                break

        oversized = shrinkable[split_at:]
        if not oversized:
            return

        oversized_budget = max(0, remaining_budget - sum_smaller)
        oversized_total = sum(result[i].token_count for i in oversized)
        prev_sum = cur_sum

        for i in oversized:
            cur_tok = max(result[i].token_count, 1)
            desired_tok = int(oversized_budget * (cur_tok / max(oversized_total, 1)))
            if desired_tok >= cur_tok:
                continue

            if _pass == 0:
                orig_text_len = _message_text_len(originals[i])
                orig_tok = max(originals[i].token_count, 1)
                chars_per_tok = orig_text_len / orig_tok
                usable_tok = max(1, desired_tok - _WINDOW_TRUNCATE_MARKER_TOKENS)
                next_chars = max(_WINDOW_TRUNCATE_MIN_CHARS, int(usable_tok * chars_per_tok))
            else:
                # Refinement pass: scale previous char target strictly downward
                # to account for CJK/ASCII density differences between omitted
                # middle and preserved head+tail.
                prev_chars = current_char_limits[i]
                ratio = max(0.0, desired_tok / cur_tok)
                next_chars = max(
                    _WINDOW_TRUNCATE_MIN_CHARS,
                    min(prev_chars - 1, int(prev_chars * ratio)),
                )

            current_char_limits[i] = next_chars
            result[i] = _shrink_message_to_chars(originals[i], next_chars)

        new_sum = sum(result[i].token_count for i in indices)
        if new_sum >= prev_sum:
            return


def enforce_hard_window_ceiling(
    messages: list[Message],
    *,
    max_tokens: int,
) -> list[Message]:
    """Enforce a hard token ceiling across ``messages`` without breaking invariants.

    Guarantees:
    - Never mutates caller's ``messages`` list or any ``Message`` instance in place.
    - Never drops any message (preserving pinned system messages and atomic
      ``assistant(tool_calls)`` / ``tool(tool_call_id)`` pairing invariants).
    - Never modifies ``role == "system"`` messages unless system messages alone
      exceed ``max_tokens``.
    - Proportionally shrinks the largest non-system message contents (keeping
      head + tail + ``[arcana:window-truncated N chars to fit context limit]``
      down to a minimum floor of 120 chars per message) and resets
      ``_cached_tokens`` on every modified copy.
    """
    if not messages or max_tokens <= 0:
        return list(messages)

    result = list(messages)
    if sum(m.token_count for m in result) <= max_tokens:
        return result

    sys_indices: list[int] = []
    non_sys_indices: list[int] = []
    for i, msg in enumerate(result):
        if msg_role(msg) == "system":
            sys_indices.append(i)
        else:
            non_sys_indices.append(i)

    system_tokens = sum(result[i].token_count for i in sys_indices)

    # Stage 1: Shrink oversized non-system messages while keeping system intact.
    if non_sys_indices:
        non_sys_budget = max(0, max_tokens - system_tokens)
        _shrink_indices_to_budget(
            result,
            messages,
            non_sys_indices,
            target_tokens=non_sys_budget,
        )

    if sum(m.token_count for m in result) <= max_tokens:
        return result

    # Stage 2: Only touch system messages if system messages ALONE exceed max_tokens
    # (never dropping pinned system messages; shrink unpinned system messages first).
    if system_tokens > max_tokens and sys_indices:
        non_sys_tokens = sum(result[i].token_count for i in non_sys_indices)
        sys_budget = max(0, max_tokens - non_sys_tokens)

        unpinned_sys = [i for i in sys_indices if not getattr(result[i], "_pinned", False)]
        pinned_sys = [i for i in sys_indices if getattr(result[i], "_pinned", False)]

        if unpinned_sys:
            pinned_tokens = sum(result[i].token_count for i in pinned_sys)
            _shrink_indices_to_budget(
                result,
                messages,
                unpinned_sys,
                target_tokens=max(0, sys_budget - pinned_tokens),
            )

        if sum(m.token_count for m in result) > max_tokens and pinned_sys:
            unpinned_tokens = sum(result[i].token_count for i in unpinned_sys)
            _shrink_indices_to_budget(
                result,
                messages,
                pinned_sys,
                target_tokens=max(0, sys_budget - unpinned_tokens),
            )

    final_tokens = sum(m.token_count for m in result)
    if final_tokens > max_tokens:
        logger.warning(
            "Hard window ceiling floor reached: remaining %d tokens exceeds target "
            "ceiling %d across %d messages (minimum per-message floor / non-shrinkable "
            "tool_calls preserved).",
            final_tokens,
            max_tokens,
            len(result),
        )

    return result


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


# ------------------------------------------------------------------
# LLM summarization helpers & async relevance compression
# ------------------------------------------------------------------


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
        import math as _math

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


def build_context_report(
    *,
    turn: int,
    strategy_name: str,
    curated: list[Message],
    messages: list[Message],
    tool_token_estimate: int,
    memory_context: str | None,
    memory_injected: bool,
    messages_in: int,
    total_window: int,
) -> ContextReport:
    """Build a :class:`ContextReport` summarizing token usage and fidelity levels."""
    identity_tokens = curated[0].token_count if curated else 0
    history_tokens = sum(m.token_count for m in curated[1:])
    memory_tok = (
        estimate_tokens(memory_context)
        if memory_context and memory_injected
        else 0
    )
    original_total = sum(m.token_count for m in messages)
    curated_total = sum(m.token_count for m in curated)

    # Count fidelity distribution from curated messages
    fidelity_dist: dict[str, int] = {}
    for m in curated:
        level = getattr(m, "_fidelity", None)
        if level is not None:
            key = f"L{level}"
            fidelity_dist[key] = fidelity_dist.get(key, 0) + 1

    return ContextReport(
        turn=turn,
        strategy_used=strategy_name,
        total_tokens=curated_total + tool_token_estimate,
        identity_tokens=identity_tokens,
        task_tokens=0,
        tools_tokens=tool_token_estimate,
        history_tokens=history_tokens,
        memory_tokens=memory_tok,
        compression_applied=(strategy_name != "passthrough"),
        compression_savings=max(0, original_total - curated_total),
        messages_compressed=messages_in - len(curated),
        window_size=total_window,
        utilization=(curated_total + tool_token_estimate) / max(total_window, 1),
        fidelity_distribution=fidelity_dist,
    )


class _CompressionMixin:
    """Internal mixin wiring compression, pruning, and compaction helpers onto WorkingSetBuilder."""

    if TYPE_CHECKING:
        _budget: TokenBudget
        _goal: str | None
        _goal_keywords: set[str]
        _gateway: ModelGatewayRegistry | None
        _compression_model: ModelConfig | None
        _strategy: ContextStrategy
        _recall_enabled: bool
        _last_invalid_summary_refs: list[str]
        _compactions: list[CompactionOp]
        _committed_prune_boundary: int
        _last_compression_usage: Any
        _last_compression_model_id: str | None
        _pending_compression_usages: list[tuple[Any, str | None]]
        last_decision: ContextDecision | None

        async def _emit_lifecycle(self, event: str, payload: Any) -> None: ...
        def _record_compression_usage(self, usage: Any, model_id: str | None) -> None: ...

    def export_compactions(self) -> dict[str, Any]:
        """Serialize committed compaction projections and prune watermark for checkpoints."""
        return serialize_compactions(self._compactions, self._committed_prune_boundary)

    def restore_compactions(self, data: dict[str, Any] | None) -> None:
        """Restore committed compaction projections from a checkpoint snapshot."""
        restored_ops, restored_boundary = deserialize_compactions(data)
        if restored_ops is not None:
            self._compactions = restored_ops
        if restored_boundary is not None:
            self._committed_prune_boundary = restored_boundary

    def _apply_committed_compactions(
        self, messages: list[Message]
    ) -> tuple[list[Message], int, int]:
        """Project ``messages`` through committed ``CompactionOp``s without mutating raw history."""
        projected, raw_index_offset, shadowed_count, invalidated = (
            apply_committed_compactions(self._compactions, messages)
        )
        if invalidated:
            self._compactions.clear()
            self._committed_prune_boundary = 0
        return projected, raw_index_offset, shadowed_count

    def _prune_stale_tool_results(
        self,
        messages: list[Message],
        *,
        current_turn: int,
    ) -> tuple[list[Message], int, int, dict[int, int]]:
        """Zero-cost Phase 0 pruning: replace old tool results with placeholders."""
        result, count_pruned, tokens_saved, pruning_info, new_boundary = (
            prune_stale_tool_results(
                messages,
                strategy=self._strategy,
                budget=self._budget,
                committed_prune_boundary=self._committed_prune_boundary,
                recall_enabled=self._recall_enabled,
                current_turn=current_turn,
            )
        )
        self._committed_prune_boundary = new_boundary
        return result, count_pruned, tokens_saved, pruning_info

    def _make_decisions(
        self,
        messages: list[Message],
        *,
        per_index: dict[int, dict[str, Any]] | None = None,
        phase0_info: dict[int, int] | None = None,
        default_outcome: str = "kept",
        default_reason: str = "passthrough",
    ) -> list[MessageDecision]:
        """Build one MessageDecision per message in the strategy input list."""
        return build_message_decisions(
            messages,
            per_index=per_index,
            phase0_info=phase0_info,
            default_outcome=default_outcome,
            default_reason=default_reason,
        )

    def _resolve_strategy_name(self, utilization: float) -> str:
        """Resolve the compression strategy name based on mode and utilization."""
        return resolve_strategy_name(self._strategy, utilization)

    def _build_context_report(
        self,
        *,
        turn: int,
        strategy_name: str,
        curated: list[Message],
        messages: list[Message],
        tool_token_estimate: int,
        memory_context: str | None,
        memory_injected: bool,
        messages_in: int,
    ) -> ContextReport:
        """Build a ContextReport from the curated messages."""
        return build_context_report(
            turn=turn,
            strategy_name=strategy_name,
            curated=curated,
            messages=messages,
            tool_token_estimate=tool_token_estimate,
            memory_context=memory_context,
            memory_injected=memory_injected,
            messages_in=messages_in,
            total_window=self._budget.total_window,
        )

    def _aggressive_truncate_per_index(
        self,
        input_messages: list[Message],
        kept_messages: list[Message],
    ) -> dict[int, dict[str, Any]]:
        """Compute per-index decisions for aggressive_truncate."""
        return aggressive_truncate_per_index(input_messages, kept_messages)

    def _aggressive_truncate(self, messages: list[Message]) -> list[Message]:
        """Keep system message + last N user/assistant turn pairs only."""
        return aggressive_truncate(
            messages,
            keep_turns=self._strategy.aggressive_keep_turns,
        )

    @staticmethod
    def _msg_role(msg: Message) -> str:
        return msg_role(msg)

    @classmethod
    def _align_tail_start(
        cls,
        messages: list[Message],
        keep_head: int,
        tail_start_idx: int,
    ) -> int:
        """Ensure the middle/tail split never bisects an assistant(tool_calls)+tool group."""
        return align_tail_start(messages, keep_head, tail_start_idx)

    @classmethod
    def _group_atomic_units(cls, messages: list[Message]) -> list[list[int]]:
        """Group message indices so assistant(tool_calls) + its tool results stay atomic."""
        return group_atomic_units(messages)

    @classmethod
    def _apply_fidelity(
        cls,
        msg: Message,
        level: int,
        *,
        recall_enabled: bool = False,
    ) -> Message:
        """Build a compressed copy of ``msg`` at fidelity level L0..L3."""
        return apply_fidelity(msg, level, recall_enabled=recall_enabled)

    def _relevance_score(self, msg: Message) -> float:
        """Score a message's relevance to the current goal."""
        return relevance_score(msg, self._goal_keywords)

    def _compress_with_relevance(
        self,
        messages: list[Message],
        *,
        budget: int,
        turn: int,
        messages_in: int,
        effective_tool_tokens: int,
        memory_injected: bool,
        p0_info: dict[int, int] | None = None,
    ) -> list[Message]:
        """Compress messages using relevance-aware L0-L3 fidelity degradation."""
        result, decision = compress_with_relevance(
            messages,
            budget=budget,
            turn=turn,
            messages_in=messages_in,
            effective_tool_tokens=effective_tool_tokens,
            memory_injected=memory_injected,
            strategy=self._strategy,
            token_budget=self._budget,
            recall_enabled=self._recall_enabled,
            goal_keywords=self._goal_keywords,
            p0_info=p0_info,
            relevance_score_fn=self._relevance_score,
            apply_fidelity_fn=self._apply_fidelity,
        )
        self.last_decision = decision
        return result

    async def _acompress_with_relevance(
        self,
        messages: list[Message],
        *,
        budget: int,
        turn: int,
        messages_in: int,
        effective_tool_tokens: int,
        memory_injected: bool,
        p0_info: dict[int, int] | None = None,
        trace_ctx: Any = None,
        raw_index_offset: int = 0,
        budget_tracker: Any = None,
    ) -> list[Message]:
        """Async compression: uses LLM when available, falls back to keyword-based."""
        outcome = await acompress_with_relevance(
            messages,
            budget=budget,
            turn=turn,
            messages_in=messages_in,
            effective_tool_tokens=effective_tool_tokens,
            memory_injected=memory_injected,
            strategy=self._strategy,
            token_budget=self._budget,
            compactions=self._compactions,
            gateway=self._gateway,
            compress_with_llm_fn=self._compress_with_llm,
            get_invalid_summary_refs_fn=lambda: self._last_invalid_summary_refs,
            fallback_fn=self._compress_with_relevance,
            p0_info=p0_info,
            trace_ctx=trace_ctx,
            raw_index_offset=raw_index_offset,
            budget_tracker=budget_tracker,
        )
        if outcome.committed_op is not None:
            self._compactions = [outcome.committed_op]
        if outcome.reset_prune_boundary:
            self._committed_prune_boundary = 0
        if outcome.decision is not None:
            self.last_decision = outcome.decision
        return outcome.messages

    async def _compress_with_llm(
        self,
        messages: list[Message],
        budget_tokens: int,
        *,
        turn: int = 0,
        trace_ctx: Any = None,
        prefix_messages: list[Message] | None = None,
        extra_valid_turns: set[int] | None = None,
        budget_tracker: Any = None,
    ) -> str:
        """Use a cheap LLM to summarize middle messages semantically."""
        assert self._gateway is not None  # Caller must check
        summary_text, usage, invalid_refs, model_id = (
            await _compress_with_llm_with_model(
                messages,
                budget_tokens,
                gateway=self._gateway,
                compression_model=self._compression_model,
                goal=self._goal,
                strategy=self._strategy,
                recall_enabled=self._recall_enabled,
                turn=turn,
                trace_ctx=trace_ctx,
                prefix_messages=prefix_messages,
                extra_valid_turns=extra_valid_turns,
                emit_lifecycle=self._emit_lifecycle,
                budget_tracker=budget_tracker,
                on_usage=self._record_compression_usage,
                token_calibration_ratio=getattr(self, "_token_calibration_ratio", 1.0),
            )
        )
        # Ensure usage/model are still set even if a custom test stub replaced
        # `_compress_with_llm_with_model` without invoking `on_usage`.
        if usage is not None and not self._pending_compression_usages:
            self._record_compression_usage(usage, model_id)
        self._last_invalid_summary_refs = invalid_refs
        return summary_text
