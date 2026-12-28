"""Compaction projections, checkpoint serialization, citation validation, and reporting.

Internal module extracted from :mod:`arcana.context.compression`.
Contains pure helpers for:
- ``CompactionOp`` append-only projection model and serialization/restoration
- Source-turn citation validation for LLM-generated summaries
- Per-message ``MessageDecision`` evidence construction
- Compression strategy resolution and ``ContextReport`` assembly
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from arcana.contracts.context import (
    ContextReport,
    ContextStrategy,
    MessageDecision,
)
from arcana.contracts.llm import Message, MessageRole
from arcana.utils.tokens import estimate_tokens

_TURN_CITE_GROUP_RE = re.compile(
    r"([\(（])(\s*t\d+(?:\s*[,，、]\s*t\d+)*\s*)([\)）])"
)
_TURN_CITE_SINGLE_RE = re.compile(r"t(\d+)")


def msg_role(msg: Message) -> str:
    """Return the normalized string role for a ``Message``."""
    return msg.role.value if isinstance(msg.role, MessageRole) else str(msg.role)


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
# Per-message decision evidence, strategy resolution & reporting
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
                        token_count_before=before,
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
