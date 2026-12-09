"""Working Set Context Builder -- assembles minimal context for each LLM call."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from arcana.contracts.context import (
    ContextBlock,
    ContextDecision,
    ContextLayer,
    ContextReport,
    ContextStrategy,
    MessageDecision,
    StepContext,
    TokenBudget,
    WorkingSet,
)
from arcana.contracts.llm import Message, MessageRole, ModelConfig
from arcana.contracts.skill import SkillRegistry, SkillSelectionRecord
from arcana.contracts.state import AgentState
from arcana.utils.tokens import _content_text as _content_text
from arcana.utils.tokens import estimate_tokens as estimate_tokens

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


class WorkingSetBuilder:
    """
    Builds the minimal context for each LLM call.

    The builder follows the four-layer model:
    - Identity: fixed system prompt (always included)
    - Task: current goal (always included)
    - Working: step-specific content (dynamic, priority-sorted)
    - External: on-demand tools/memory (pulled into Working when needed)

    Supports two modes:
    - **Policy mode** (V1): tool descriptions, memory, history as context blocks
    - **Conversation mode** (V2): real message history with budget-aware compression

    Every call to build_conversation_context() produces a ContextDecision
    accessible via `last_decision`, explaining why context was composed this way.
    """

    def __init__(
        self,
        identity: str,
        token_budget: TokenBudget | None = None,
        goal: str | None = None,
        gateway: ModelGatewayRegistry | None = None,
        compression_model: ModelConfig | None = None,
        strategy: ContextStrategy | None = None,
        skill_registry: SkillRegistry | None = None,
        explicit_skills: list[str] | None = None,
        max_skills: int = 3,
        recall_enabled: bool = False,
    ) -> None:
        self._identity = identity
        self._budget = token_budget or TokenBudget()
        self._goal = goal
        self._goal_keywords = _extract_keywords(goal) if goal else set()
        self._gateway = gateway
        self._compression_model = compression_model
        self._strategy = strategy or ContextStrategy()
        self._skill_registry = skill_registry
        self._explicit_skills = list(explicit_skills or [])
        self._max_skills = max(0, max_skills)
        self._recall_enabled = recall_enabled
        self._last_skill_selections: list[SkillSelectionRecord] = []
        self._last_invalid_summary_refs: list[str] = []

        # Committed append-only compaction projections (DSH surfaceOp pattern)
        # and discrete Phase 0 prune watermark for KV prefix cache stability.
        self._compactions: list[CompactionOp] = []
        self._committed_prune_boundary: int = 0

        # Usage from the most recent LLM compression call, pending accounting
        # by the agent (folded into reported cost + budget). None when the
        # last build did no LLM compression.
        self._last_compression_usage: Any = None

        # Track whether memory has been injected into system prompt
        self._memory_injected: bool = False

        # Pre-compute identity block
        self._identity_block = ContextBlock(
            layer=ContextLayer.IDENTITY,
            key="identity",
            content=identity,
            token_count=estimate_tokens(identity),
            priority=1.0,
            compressible=False,
        )

        # Last context decision — set after each build_conversation_context()
        self.last_decision: ContextDecision | None = None

        # Last context report — richer than ContextDecision, for v0.3.0 visibility
        self.last_report: ContextReport | None = None

        # v0.7.0 — optional pin state (session-local). When set, active pins
        # are rendered as independent pinned blocks inside the Working
        # layer, excluded from compression, and surfaced in decisions.
        self._pin_state: Any | None = None

        # Optional observer event emitter (the Runtime's event bus), set via
        # set_event_emitter. Used to surface the internal compression LLM
        # call as llm_request/llm_response lifecycle events. Fail-open.
        self._event_emitter: Any = None

    @property
    def budget(self) -> TokenBudget:
        return self._budget

    def consume_compression_usage(self) -> Any:
        """Return and clear usage from the last LLM compression call.

        ``abuild_conversation_context`` records the token usage of any LLM
        summarization it performs. The agent calls this once per turn and
        folds the usage into reported cost + budget, so compression is not a
        silent, un-counted cost. Returns ``None`` when no LLM compression ran.
        """
        usage = self._last_compression_usage
        self._last_compression_usage = None
        return usage

    def set_goal(self, goal: str) -> None:
        """Update goal keywords for relevance scoring."""
        self._goal = goal
        self._goal_keywords = _extract_keywords(goal)
        self._memory_injected = False
        self._compactions.clear()
        self._committed_prune_boundary = 0

    def export_compactions(self) -> dict[str, Any]:
        """Serialize committed compaction projections and prune watermark for checkpoints."""
        return {
            "ops": [op.to_dict() for op in self._compactions],
            "committed_prune_boundary": self._committed_prune_boundary,
        }

    def restore_compactions(self, data: dict[str, Any] | None) -> None:
        """Restore committed compaction projections from a checkpoint snapshot."""
        if not isinstance(data, dict):
            return
        raw_ops = data.get("ops")
        if isinstance(raw_ops, list):
            restored: list[CompactionOp] = []
            for item in raw_ops:
                if isinstance(item, dict) and "start_index" in item and "end_index" in item:
                    try:
                        restored.append(CompactionOp.from_dict(item))
                    except (TypeError, ValueError):
                        continue
            self._compactions = restored
        boundary = data.get("committed_prune_boundary")
        if isinstance(boundary, int) and not isinstance(boundary, bool) and boundary >= 0:
            self._committed_prune_boundary = boundary

    def _apply_committed_compactions(
        self, messages: list[Message]
    ) -> tuple[list[Message], int, int]:
        """Project ``messages`` through committed ``CompactionOp``s without mutating raw history.

        Returns ``(projected_messages, raw_index_offset, shadowed_count)``.
        ``raw_index_offset`` maps an index in ``projected_messages`` past the
        summary slot back to its original index in ``messages``.
        """
        if not self._compactions:
            return messages, 0, 0

        op = self._compactions[-1]
        if op.start_index < 0 or op.end_index <= op.start_index or op.end_index > len(messages):
            self._compactions.clear()
            self._committed_prune_boundary = 0
            return messages, 0, 0

        role = (
            MessageRole(op.summary_role)
            if op.summary_role in MessageRole.__members__.values()
            else MessageRole.USER
        )
        summary_msg = Message(role=role, content=op.summary_content)
        projected = [*messages[: op.start_index], summary_msg, *messages[op.end_index :]]
        shadowed_count = op.end_index - op.start_index
        raw_index_offset = op.end_index - (op.start_index + 1)
        return projected, raw_index_offset, shadowed_count

    def set_pin_state(self, pin_state: Any) -> None:
        """Attach a session-local pin state (v0.7.0).

        When set, the builder renders active pins as independent blocks
        inside the Working layer that are excluded from compression and
        surfaced in ``ContextDecision.decisions`` with ``reason="pinned"``.
        Passing ``None`` disables pin rendering.
        """
        self._pin_state = pin_state

    def set_event_emitter(self, emitter: Any) -> None:
        """Attach the observer event emitter for internal LLM calls.

        The builder's LLM compression call is an LLM call like any other;
        when an emitter is attached it surfaces as ``llm_request`` /
        ``llm_response`` lifecycle events. Hooks are observers: fail-open,
        no return channel.
        """
        self._event_emitter = emitter

    async def _emit_lifecycle(self, event: str, payload: Any) -> None:
        """Notify observer lifecycle hooks. Fail-open; never blocks."""
        if self._event_emitter is None:
            return
        try:
            await self._event_emitter.emit(event, event=payload)
        except Exception:  # pragma: no cover - defensive belt-and-suspenders
            logger.debug("lifecycle emit failed for %s", event, exc_info=True)

    def set_explicit_skills(self, skill_names: list[str] | None) -> None:
        """Set per-run skill names that should be injected when available."""
        self._explicit_skills = list(skill_names or [])

    def _active_pins(self, *, turn: int) -> list[Any]:
        """Return active pins for ``turn`` (or empty when no pin state).

        Imported lazily to avoid a circular dependency with cognitive
        contracts.
        """
        if self._pin_state is None:
            return []
        try:
            return list(self._pin_state.active_at(turn))
        except Exception:  # pragma: no cover — defensive
            return []

    def _pin_messages(self, *, turn: int) -> list[Message]:
        """Render active pins as system-role ``Message`` objects.

        Each pinned block carries a small header so the LLM can tell it
        apart from ordinary system content. Pinned messages have the
        ``_pinned`` attribute set so downstream code can skip them during
        compression.
        """
        pins = self._active_pins(turn=turn)
        out: list[Message] = []
        for entry in pins:
            label = entry.label or "pinned content"
            content = f"[pinned: {label}]\n{entry.content}"
            msg = Message(role=MessageRole.SYSTEM, content=content)
            # Mark as pinned for downstream filtering.
            msg._pinned = True  # type: ignore[attr-defined]
            msg._pin_id = entry.pin_id  # type: ignore[attr-defined]
            msg._pin_label = entry.label  # type: ignore[attr-defined]
            out.append(msg)
        return out

    def _pin_token_total(self, pin_messages: list[Message]) -> int:
        return sum(m.token_count for m in pin_messages)

    def _apply_pins(
        self,
        curated: list[Message],
        pin_messages: list[Message],
    ) -> list[Message]:
        """Insert pinned messages into the curated list right after system.

        Also updates ``self.last_decision`` and ``self.last_report`` in
        place so callers see pins reflected in both. No-op when there
        are no pins.
        """
        if not pin_messages:
            return curated

        if curated:
            out = [curated[0], *pin_messages, *curated[1:]]
        else:
            out = list(pin_messages)

        # Augment last_decision with per-pin entries
        self._append_pin_decisions(self.last_decision, pin_messages)
        if self.last_decision is not None:
            self.last_decision.messages_out = len(out)
            self.last_decision.budget_used = (
                self.last_decision.budget_used
                + sum(m.token_count for m in pin_messages)
            )

        # Augment last_report with pin token accounting
        if self.last_report is not None:
            pin_total = sum(m.token_count for m in pin_messages)
            self.last_report.total_tokens += pin_total
            self.last_report.history_tokens += pin_total
            self.last_report.window_size = self._budget.total_window
            self.last_report.utilization = (
                self.last_report.total_tokens
                / max(self._budget.total_window, 1)
            )

        return out

    def _skill_messages(self) -> list[Message]:
        """Select and render skill context messages for the current goal."""
        self._last_skill_selections = []
        if self._skill_registry is None or self._max_skills <= 0:
            return []

        selected = self._skill_registry.select(
            goal=self._goal or "",
            explicit_names=self._explicit_skills,
            limit=self._max_skills,
        )
        messages: list[Message] = []
        for skill, reason in selected:
            self._last_skill_selections.append(skill.selection_record(reason))
            messages.append(
                Message(
                    role=MessageRole.SYSTEM,
                    content=skill.render_for_context(),
                )
            )
        return messages

    def _skill_token_total(self, skill_messages: list[Message]) -> int:
        return sum(m.token_count for m in skill_messages)

    def _apply_skills(
        self,
        curated: list[Message],
        skill_messages: list[Message],
    ) -> list[Message]:
        """Insert selected skill messages after the system message."""
        if not skill_messages:
            self._record_skill_accounting(loaded=0, tokens=0)
            return curated

        if curated:
            out = [curated[0], *skill_messages, *curated[1:]]
        else:
            out = list(skill_messages)

        skill_tokens = self._skill_token_total(skill_messages)
        self._record_skill_accounting(
            loaded=len(skill_messages),
            tokens=skill_tokens,
            messages_out=len(out),
        )
        return out

    def _record_skill_accounting(
        self,
        *,
        loaded: int,
        tokens: int,
        messages_out: int | None = None,
    ) -> None:
        available = self._skill_registry.total_count if self._skill_registry else 0
        if self.last_decision is not None:
            self.last_decision.skill_selections = list(self._last_skill_selections)
            self.last_decision.budget_used += tokens
            if messages_out is not None:
                self.last_decision.messages_out = messages_out
        if self.last_report is not None:
            self.last_report.skills_loaded = loaded
            self.last_report.skills_available = available
            self.last_report.skills_tokens = tokens
            self.last_report.total_tokens += tokens
            self.last_report.window_size = self._budget.total_window
            self.last_report.utilization = (
                self.last_report.total_tokens / max(self._budget.total_window, 1)
            )

    def _apply_context_injections(
        self,
        curated: list[Message],
        skill_messages: list[Message],
        pin_messages: list[Message],
    ) -> list[Message]:
        """Apply framework-authored context blocks in deterministic order."""
        with_skills = self._apply_skills(curated, skill_messages)
        return self._apply_pins(with_skills, pin_messages)

    def _append_pin_decisions(
        self,
        decision: ContextDecision | None,
        pin_messages: list[Message],
    ) -> None:
        """Add one MessageDecision per active pin to ``decision.decisions``.

        The pin entries are placed at the end of the decisions list with
        synthetic indices starting at ``len(decision.decisions)``; this is
        additive so existing per-message indices keep their meaning.
        """
        if decision is None or not pin_messages:
            return
        base_index = len(decision.decisions)
        for offset, msg in enumerate(pin_messages):
            role = msg.role if isinstance(msg.role, str) else msg.role.value
            decision.decisions.append(
                MessageDecision(
                    index=base_index + offset,
                    role=role,
                    outcome="kept",
                    fidelity="L0",
                    token_count_before=msg.token_count,
                    token_count_after=msg.token_count,
                    reason="pinned",
                )
            )

    # ------------------------------------------------------------------
    # Phase 0: Zero-cost tool result pruning
    # ------------------------------------------------------------------

    def _prune_stale_tool_results(
        self,
        messages: list[Message],
        *,
        current_turn: int,
    ) -> tuple[list[Message], int, int, dict[int, int]]:
        """Zero-cost pruning: replace old tool results with summary placeholders.

        Rules:
        - Only prune messages with role "tool"
        - Only prune if the message is in the "stale" region (before the recent tail)
        - The recent tail is defined as the last ``staleness_turns * 3`` messages
          (each turn typically has ~3 messages: user/assistant/tool)
        - Do NOT prune tool messages containing "error" or "failed"
        - Replace pruned messages with a shorter version preserving:
          - First N chars of content (configurable via tool_result_prune_max_chars)
          - A header: "[tool result pruned, was ~{original_tokens} tokens]"

        Returns:
            (pruned_messages, count_pruned, tokens_saved, pruning_info)
            where pruning_info maps pruned message index → original token count.
        """
        if self._strategy.mode == "off":
            return messages, 0, 0, {}

        staleness_turns = self._strategy.tool_result_staleness_turns
        max_chars = self._strategy.tool_result_prune_max_chars

        # Recent tail boundary: messages within this index range are "recent"
        recent_count = staleness_turns * 3
        stale_boundary = len(messages) - recent_count

        if stale_boundary <= 0:
            # All messages are recent — nothing to prune
            return messages, 0, 0, {}

        # Cache-friendly KV prefix preservation (DSH-inspired):
        # Below tool_result_prune_min_utilization, avoid mutating old messages
        # at all so provider prefix caches stay 100% hot. Above the floor,
        # advance the prune watermark in discrete epochs (batch_stride) instead
        # of shifting by ~3 messages every turn.
        min_util = self._strategy.tool_result_prune_min_utilization
        if min_util > 0.0 and self._strategy.mode != "always_compress":
            raw_total = sum(m.token_count for m in messages)
            raw_util = raw_total / max(self._budget.total_window, 1)
            if self._committed_prune_boundary == 0 and raw_util < min_util:
                return messages, 0, 0, {}
            batch_stride = max(recent_count, 1)
            if self._committed_prune_boundary == 0:
                self._committed_prune_boundary = stale_boundary
            elif stale_boundary < self._committed_prune_boundary:
                self._committed_prune_boundary = stale_boundary
            elif (
                stale_boundary - self._committed_prune_boundary >= batch_stride
                or raw_util >= self._strategy.passthrough_threshold
            ):
                self._committed_prune_boundary = stale_boundary
            effective_boundary = min(self._committed_prune_boundary, stale_boundary)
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

            role = self._msg_role(msg)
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
            # Only advertise `recall(...)` when `self._recall_enabled` is True.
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
                if (self._recall_enabled and msg._turn is not None)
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

        return result, count_pruned, tokens_saved, pruning_info

    # ------------------------------------------------------------------
    # Per-message evidence
    # ------------------------------------------------------------------

    def _make_decisions(
        self,
        messages: list[Message],
        *,
        per_index: dict[int, dict[str, Any]] | None = None,
        phase0_info: dict[int, int] | None = None,
        default_outcome: str = "kept",
        default_reason: str = "passthrough",
    ) -> list[MessageDecision]:
        """Build one MessageDecision per message in the post-injection,
        post-pruning strategy input list.

        per_index maps message index → dict with keys:
          outcome, reason, fidelity (opt), relevance_score (opt),
          token_count_after (opt)

        phase0_info maps indices pruned by Phase 0 → original token count.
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
                    out.append(MessageDecision(
                        index=i,
                        role=role,
                        outcome="compressed",
                        reason="stale_tool_result",
                        ref=msg_ref,
                        token_count_before=before,
                        token_count_after=msg.token_count,
                    ))
                else:
                    # Default — typically "kept / passthrough"
                    after = msg.token_count if default_outcome == "kept" else 0
                    out.append(MessageDecision(
                        index=i,
                        role=role,
                        outcome=default_outcome,  # type: ignore[arg-type]
                        reason=default_reason,
                        ref=msg_ref,
                        token_count_before=msg.token_count,
                        token_count_after=after,
                    ))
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
                out.append(MessageDecision(
                    index=i,
                    role=role,
                    outcome=outcome,
                    fidelity=entry.get("fidelity"),
                    relevance_score=entry.get("relevance_score"),
                    token_count_before=before,
                    token_count_after=after_int,
                    reason=reason,
                    ref=msg_ref,
                ))
        return out

    # ------------------------------------------------------------------
    # V2 Conversation mode — for ConversationAgent
    # ------------------------------------------------------------------

    def _resolve_strategy_name(self, utilization: float) -> str:
        """Resolve the compression strategy name based on mode and utilization."""
        mode = self._strategy.mode
        if mode == "off":
            return "passthrough"
        if mode == "always_compress":
            return "tail_preserve"
        # adaptive mode (default)
        if utilization < self._strategy.passthrough_threshold:
            return "passthrough"
        if utilization < self._strategy.tail_preserve_threshold:
            return "tail_preserve"
        if utilization < self._strategy.llm_summarize_threshold:
            return "llm_summarize"
        return "aggressive_truncate"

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
        identity_tokens = curated[0].token_count if curated else 0
        history_tokens = sum(m.token_count for m in curated[1:])
        memory_tok = estimate_tokens(memory_context) if memory_context and memory_injected else 0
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
            window_size=self._budget.total_window,
            utilization=(curated_total + tool_token_estimate) / max(self._budget.total_window, 1),
            fidelity_distribution=fidelity_dist,
        )

    def _aggressive_truncate_per_index(
        self,
        input_messages: list[Message],
        kept_messages: list[Message],
    ) -> dict[int, dict[str, Any]]:
        """Compute per-index decisions for aggressive_truncate.

        Output indices are against input_messages. Kept messages (identity-wise)
        get reason=aggressive_truncate_kept; the rest are dropped.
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

    def _aggressive_truncate(
        self,
        messages: list[Message],
    ) -> list[Message]:
        """Keep system message + last N user/assistant turn pairs only."""
        keep_turns = self._strategy.aggressive_keep_turns
        if not messages:
            return messages

        # Always keep system message (first)
        head = messages[:1]
        rest = messages[1:]

        # Collect recent turn pairs from the end
        # A "turn" is a user message + assistant response (possibly with tool messages)
        # Walk backwards and keep the last keep_turns worth of messages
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

    def build_conversation_context(
        self,
        messages: list[Message],
        *,
        memory_context: str | None = None,
        tool_token_estimate: int = 0,
        turn: int = 0,
    ) -> list[Message]:
        """Build curated message list for a conversation turn.

        Strategy:
        1. System message (identity + memory) — always kept
        2. Score middle messages by relevance to goal
        3. Recent messages (tail) — kept verbatim for coherence
        4. Old messages — compress with relevance-aware detail levels

        Produces a ContextDecision accessible via self.last_decision and
        a ContextReport accessible via self.last_report.
        """
        # v0.7.0 — reserve token budget for active pins. The pins
        # themselves are injected after the compression pipeline so
        # they're excluded from any compression step.
        pin_messages = self._pin_messages(turn=turn)
        pin_tokens = self._pin_token_total(pin_messages)
        skill_messages = self._skill_messages()
        skill_tokens = self._skill_token_total(skill_messages)

        # Apply per-layer budget caps
        effective_tool_tokens = tool_token_estimate
        if self._budget.tool_budget is not None:
            effective_tool_tokens = min(tool_token_estimate, self._budget.tool_budget)

        # Deduct pin tokens from the available budget so compression
        # makes room for them.
        budget = (
            self._budget.total_window
            - self._budget.response_reserve
            - effective_tool_tokens
            - pin_tokens
            - skill_tokens
        )

        # Apply memory budget cap
        memory_injected = False
        if memory_context:
            mem_tokens = estimate_tokens(memory_context)
            if self._budget.memory_budget is not None and mem_tokens > self._budget.memory_budget:
                # Truncate memory to fit budget
                ratio = self._budget.memory_budget / max(mem_tokens, 1)
                char_limit = int(len(memory_context) * ratio)
                memory_context = memory_context[:char_limit] + "\n[memory truncated]"

        total = sum(m.token_count for m in messages)
        messages_in = len(messages)

        # Inject memory into the first user message (keeps system prompt stable for cache,
        # avoids back-to-back user messages that Anthropic/DeepSeek reject)
        if memory_context and not self._memory_injected and messages:
            for _mi, _mm in enumerate(messages):
                if _mm.role in (MessageRole.USER, "user"):
                    merged = f"[Run context]\n{memory_context}\n\n{_content_text(_mm.content)}"
                    messages = [*messages[:_mi], Message(role=MessageRole.USER, content=merged), *messages[_mi + 1:]]
                    break
            else:
                # No user message yet — insert after system
                messages = [messages[0], Message(role=MessageRole.USER, content=f"[Run context]\n{memory_context}"), *messages[1:]]
            total = sum(m.token_count for m in messages)
            memory_injected = True
            self._memory_injected = True

        # Project through any committed CompactionOps (append-only raw history
        # stays untouched while prefix remains byte-stable across turns).
        messages, _sync_raw_offset, _sync_shadowed = self._apply_committed_compactions(
            messages
        )
        if _sync_shadowed > 0:
            total = sum(m.token_count for m in messages)

        # Phase 0: prune stale tool results (zero-cost, before compression)
        messages, p0_pruned, p0_saved, p0_info = self._prune_stale_tool_results(
            messages, current_turn=turn,
        )
        if p0_pruned > 0:
            total = sum(m.token_count for m in messages)

        # Check if history budget cap forces compression even if under total budget
        effective_budget = budget
        if self._budget.history_budget is not None and messages:
            sys_tokens = messages[0].token_count
            history_tokens = total - sys_tokens
            if history_tokens > self._budget.history_budget:
                effective_budget = sys_tokens + self._budget.history_budget

        # Compute utilization for strategy selection
        utilization = total / max(self._budget.total_window, 1)
        strategy_name = self._resolve_strategy_name(utilization)

        # Under budget — pass through (unless strategy forces compression)
        if total <= effective_budget:
            self.last_decision = ContextDecision(
                turn=turn,
                strategy="passthrough",
                budget_total=budget,
                budget_used=total,
                budget_tools=effective_tool_tokens,
                budget_reserve=self._budget.response_reserve,
                messages_in=messages_in,
                messages_out=len(messages),
                memory_injected=memory_injected,
                decisions=self._make_decisions(
                    messages,
                    phase0_info=p0_info,
                    default_outcome="kept",
                    default_reason="passthrough",
                ),
                explanation=f"Under budget ({total}/{budget} tokens), all {len(messages)} messages kept",
            )
            report = self._build_context_report(
                turn=turn,
                strategy_name="passthrough",
                curated=messages,
                messages=messages,
                tool_token_estimate=effective_tool_tokens,
                memory_context=memory_context,
                memory_injected=memory_injected,
                messages_in=messages_in,
            )
            report.tool_results_pruned = p0_pruned
            report.tool_results_tokens_saved = p0_saved
            self.last_report = report
            return self._apply_context_injections(messages, skill_messages, pin_messages)

        # Over budget — try tail_preserve first (relevance compression),
        # then fall back to aggressive_truncate if result is still too large.
        effective_strategy = strategy_name if strategy_name != "passthrough" else "tail_preserve"
        result = self._compress_with_relevance(
            messages,
            budget=effective_budget,
            turn=turn,
            messages_in=messages_in,
            effective_tool_tokens=effective_tool_tokens,
            memory_injected=memory_injected,
            p0_info=p0_info,
        )

        # If strategy says aggressive_truncate and relevance compression is still over budget,
        # fall back to aggressive truncation
        if strategy_name == "aggressive_truncate":
            result_total = sum(m.token_count for m in result)
            if result_total > effective_budget:
                curated = self._aggressive_truncate(messages)
                per_index = self._aggressive_truncate_per_index(messages, curated)
                self.last_decision = ContextDecision(
                    turn=turn,
                    strategy="aggressive_truncate",
                    budget_total=budget,
                    budget_used=sum(m.token_count for m in curated),
                    budget_tools=effective_tool_tokens,
                    budget_reserve=self._budget.response_reserve,
                    messages_in=messages_in,
                    messages_out=len(curated),
                    compressed_count=len(messages) - len(curated),
                    memory_injected=memory_injected,
                    history_compressed=True,
                    decisions=self._make_decisions(
                        messages,
                        per_index=per_index,
                        phase0_info=p0_info,
                        default_outcome="kept",
                        default_reason="aggressive_truncate_kept",
                    ),
                    explanation=f"Aggressive truncate: kept system + last {self._strategy.aggressive_keep_turns} turns",
                )
                report = self._build_context_report(
                    turn=turn,
                    strategy_name="aggressive_truncate",
                    curated=curated,
                    messages=messages,
                    tool_token_estimate=effective_tool_tokens,
                    memory_context=memory_context,
                    memory_injected=memory_injected,
                    messages_in=messages_in,
                )
                report.tool_results_pruned = p0_pruned
                report.tool_results_tokens_saved = p0_saved
                self.last_report = report
                return self._apply_context_injections(
                    curated,
                    skill_messages,
                    pin_messages,
                )

        report = self._build_context_report(
            turn=turn,
            strategy_name=effective_strategy,
            curated=result,
            messages=messages,
            tool_token_estimate=effective_tool_tokens,
            memory_context=memory_context,
            memory_injected=memory_injected,
            messages_in=messages_in,
        )
        report.tool_results_pruned = p0_pruned
        report.tool_results_tokens_saved = p0_saved
        self.last_report = report
        return self._apply_context_injections(result, skill_messages, pin_messages)

    @staticmethod
    def _msg_role(msg: Message) -> str:
        return msg.role.value if isinstance(msg.role, MessageRole) else str(msg.role)

    @classmethod
    def _align_tail_start(
        cls,
        messages: list[Message],
        keep_head: int,
        tail_start_idx: int,
    ) -> int:
        """Ensure the middle/tail split never bisects an assistant(tool_calls)+tool group."""
        idx = max(keep_head, min(tail_start_idx, len(messages)))
        # If tail begins on a tool result, pull the entire preceding tool-call
        # group (including its owning assistant message) into tail.
        while idx > keep_head and idx < len(messages) and cls._msg_role(messages[idx]) == "tool":
            idx -= 1
        return idx

    @classmethod
    def _group_atomic_units(cls, messages: list[Message]) -> list[list[int]]:
        """Group message indices so assistant(tool_calls) + its tool results stay atomic."""
        groups: list[list[int]] = []
        i = 0
        n = len(messages)
        while i < n:
            msg = messages[i]
            if cls._msg_role(msg) == "assistant" and msg.tool_calls:
                group = [i]
                j = i + 1
                while j < n and cls._msg_role(messages[j]) == "tool":
                    group.append(j)
                    j += 1
                groups.append(group)
                i = j
            else:
                groups.append([i])
                i += 1
        return groups

    @classmethod
    def _apply_fidelity(
        cls,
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
        role_str = cls._msg_role(msg)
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
        """Compress messages using relevance-aware strategy.

        Instead of blindly truncating middle messages to 150 chars each,
        we score them and give more detail to relevant ones. Tool-call groups
        (assistant with ``tool_calls`` + matching ``tool`` results) are treated
        atomically so wire-level tool pairing is never broken.
        """
        p0_info = p0_info or {}
        keep_head = 1  # system prompt
        keep_tail = min(len(messages) - keep_head, self._strategy.tail_preserve_keep_recent)

        raw_tail_start = len(messages) - keep_tail if keep_tail > 0 else len(messages)
        tail_start_idx = self._align_tail_start(messages, keep_head, raw_tail_start)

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
            role = self._msg_role(msg)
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
            self.last_decision = ContextDecision(
                turn=turn,
                strategy="tail_preserve",
                budget_total=budget,
                budget_used=head_tokens + tail_tokens,
                budget_tools=effective_tool_tokens,
                budget_reserve=self._budget.response_reserve,
                messages_in=messages_in,
                messages_out=len(head) + len(tail),
                compressed_count=len(middle),
                memory_injected=memory_injected,
                history_compressed=True,
                compressed_messages=compressed_descs,
                decisions=self._make_decisions(
                    messages,
                    per_index=per_index,
                    phase0_info=p0_info,
                ),
                explanation=f"No budget for summary, {len(middle)} messages dropped",
            )
            return head + tail

        # Score middle messages and group assistant(tool_calls)+tool atomically
        per_msg_scores = [self._relevance_score(msg) for msg in middle]
        raw_groups = self._group_atomic_units(middle)

        # Each active group tracks:
        #   {"score": float, "level": int, "orig_indices": list[int],
        #    "orig_msgs": list[Message], "msg_scores": list[float],
        #    "fidelity_msgs": list[Message]}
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
                self._apply_fidelity(
                    m, init_level, recall_enabled=self._recall_enabled
                )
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
        # keyed by original absolute index in `messages`.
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
                    self._apply_fidelity(
                        orig_m, next_level, recall_enabled=self._recall_enabled
                    )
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

        self.last_decision = ContextDecision(
            turn=turn,
            strategy="tail_preserve",
            budget_total=budget,
            budget_used=used_tokens,
            budget_tools=effective_tool_tokens,
            budget_reserve=self._budget.response_reserve,
            messages_in=messages_in,
            messages_out=len(result),
            compressed_count=len(middle),
            memory_injected=memory_injected,
            history_compressed=True,
            compressed_messages=compressed_descs,
            decisions=self._make_decisions(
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
        return result

    # ------------------------------------------------------------------
    # Async conversation mode — uses LLM compression when available
    # ------------------------------------------------------------------

    async def abuild_conversation_context(
        self,
        messages: list[Message],
        *,
        memory_context: str | None = None,
        tool_token_estimate: int = 0,
        turn: int = 0,
        trace_ctx: Any = None,
    ) -> list[Message]:
        """Async version of build_conversation_context.

        When a gateway is configured and the middle section is large enough,
        uses LLM-based semantic compression instead of keyword truncation.
        Falls back to sync compression if no gateway is set or on failure.

        ``trace_ctx`` is forwarded to the compression LLM call so it is
        audited; its usage is recorded for the caller to account via
        :meth:`consume_compression_usage`.
        """
        # Reset compression usage; set only if an LLM summarization runs.
        self._last_compression_usage = None
        # v0.7.0 — reserve budget for active pins (async path).
        pin_messages = self._pin_messages(turn=turn)
        pin_tokens = self._pin_token_total(pin_messages)
        skill_messages = self._skill_messages()
        skill_tokens = self._skill_token_total(skill_messages)

        # Apply per-layer budget caps (identical to sync version)
        effective_tool_tokens = tool_token_estimate
        if self._budget.tool_budget is not None:
            effective_tool_tokens = min(tool_token_estimate, self._budget.tool_budget)

        budget = (
            self._budget.total_window
            - self._budget.response_reserve
            - effective_tool_tokens
            - pin_tokens
            - skill_tokens
        )

        # Apply memory budget cap
        memory_injected = False
        if memory_context:
            mem_tokens = estimate_tokens(memory_context)
            if self._budget.memory_budget is not None and mem_tokens > self._budget.memory_budget:
                ratio = self._budget.memory_budget / max(mem_tokens, 1)
                char_limit = int(len(memory_context) * ratio)
                memory_context = memory_context[:char_limit] + "\n[memory truncated]"

        total = sum(m.token_count for m in messages)
        messages_in = len(messages)

        # Inject memory into the first user message (keeps system prompt stable for cache,
        # avoids back-to-back user messages that Anthropic/DeepSeek reject)
        if memory_context and not self._memory_injected and messages:
            for _mi, _mm in enumerate(messages):
                if _mm.role in (MessageRole.USER, "user"):
                    merged = f"[Run context]\n{memory_context}\n\n{_content_text(_mm.content)}"
                    messages = [*messages[:_mi], Message(role=MessageRole.USER, content=merged), *messages[_mi + 1:]]
                    break
            else:
                # No user message yet — insert after system
                messages = [messages[0], Message(role=MessageRole.USER, content=f"[Run context]\n{memory_context}"), *messages[1:]]
            total = sum(m.token_count for m in messages)
            memory_injected = True
            self._memory_injected = True

        # Project through any committed CompactionOps before measuring tokens so
        # subsequent turns stay byte-stable and do NOT re-run LLM summarization.
        messages, raw_index_offset, shadowed_count = self._apply_committed_compactions(
            messages
        )
        if shadowed_count > 0:
            total = sum(m.token_count for m in messages)

        # Phase 0: prune stale tool results (zero-cost, before compression)
        messages, p0_pruned, p0_saved, p0_info = self._prune_stale_tool_results(
            messages, current_turn=turn,
        )
        if p0_pruned > 0:
            total = sum(m.token_count for m in messages)

        # Check if history budget cap forces compression
        effective_budget = budget
        if self._budget.history_budget is not None and messages:
            sys_tokens = messages[0].token_count
            history_tokens = total - sys_tokens
            if history_tokens > self._budget.history_budget:
                effective_budget = sys_tokens + self._budget.history_budget

        # Compute utilization for strategy selection
        utilization = total / max(self._budget.total_window, 1)
        strategy_name = self._resolve_strategy_name(utilization)

        # Under budget — pass through
        if total <= effective_budget:
            self.last_decision = ContextDecision(
                turn=turn,
                strategy="passthrough",
                budget_total=budget,
                budget_used=total,
                budget_tools=effective_tool_tokens,
                budget_reserve=self._budget.response_reserve,
                messages_in=messages_in,
                messages_out=len(messages),
                memory_injected=memory_injected,
                decisions=self._make_decisions(
                    messages,
                    phase0_info=p0_info,
                    default_outcome="kept",
                    default_reason="passthrough",
                ),
                explanation=f"Under budget ({total}/{budget} tokens), all {len(messages)} messages kept",
            )
            report = self._build_context_report(
                turn=turn,
                strategy_name="passthrough",
                curated=messages,
                messages=messages,
                tool_token_estimate=effective_tool_tokens,
                memory_context=memory_context,
                memory_injected=memory_injected,
                messages_in=messages_in,
            )
            report.tool_results_pruned = p0_pruned
            report.tool_results_tokens_saved = p0_saved
            self.last_report = report
            return self._apply_context_injections(messages, skill_messages, pin_messages)

        # Strategy: llm_summarize or aggressive_truncate with gateway available —
        # try LLM compression first (gateway-assisted), fall back to aggressive truncate
        if (strategy_name in ("llm_summarize", "aggressive_truncate")) and self._gateway is not None:
            result = await self._acompress_with_relevance(
                messages,
                budget=effective_budget,
                turn=turn,
                messages_in=messages_in,
                effective_tool_tokens=effective_tool_tokens,
                memory_injected=memory_injected,
                p0_info=p0_info,
                trace_ctx=trace_ctx,
                raw_index_offset=raw_index_offset,
            )
            # If aggressive was requested and LLM compression is still over budget,
            # fall back to aggressive truncation
            if strategy_name == "aggressive_truncate":
                result_total = sum(m.token_count for m in result)
                if result_total > effective_budget:
                    curated = self._aggressive_truncate(messages)
                    per_index_at = self._aggressive_truncate_per_index(messages, curated)
                    self.last_decision = ContextDecision(
                        turn=turn,
                        strategy="aggressive_truncate",
                        budget_total=budget,
                        budget_used=sum(m.token_count for m in curated),
                        budget_tools=effective_tool_tokens,
                        budget_reserve=self._budget.response_reserve,
                        messages_in=messages_in,
                        messages_out=len(curated),
                        compressed_count=len(messages) - len(curated),
                        memory_injected=memory_injected,
                        history_compressed=True,
                        decisions=self._make_decisions(
                            messages,
                            per_index=per_index_at,
                            phase0_info=p0_info,
                            default_outcome="kept",
                            default_reason="aggressive_truncate_kept",
                        ),
                        explanation=f"Aggressive truncate: kept system + last {self._strategy.aggressive_keep_turns} turns",
                    )
                    report = self._build_context_report(
                        turn=turn,
                        strategy_name="aggressive_truncate",
                        curated=curated,
                        messages=messages,
                        tool_token_estimate=effective_tool_tokens,
                        memory_context=memory_context,
                        memory_injected=memory_injected,
                        messages_in=messages_in,
                    )
                    report.tool_results_pruned = p0_pruned
                    report.tool_results_tokens_saved = p0_saved
                    self.last_report = report
                    return self._apply_context_injections(
                        curated,
                        skill_messages,
                        pin_messages,
                    )
            report = self._build_context_report(
                turn=turn,
                strategy_name="llm_summarize",
                curated=result,
                messages=messages,
                tool_token_estimate=effective_tool_tokens,
                memory_context=memory_context,
                memory_injected=memory_injected,
                messages_in=messages_in,
            )
            report.tool_results_pruned = p0_pruned
            report.tool_results_tokens_saved = p0_saved
            self.last_report = report
            return self._apply_context_injections(result, skill_messages, pin_messages)

        # Default: tail_preserve (or aggressive without gateway)
        effective_strategy = strategy_name if strategy_name not in ("passthrough",) else "tail_preserve"
        result = self._compress_with_relevance(
            messages,
            budget=effective_budget,
            turn=turn,
            messages_in=messages_in,
            effective_tool_tokens=effective_tool_tokens,
            memory_injected=memory_injected,
            p0_info=p0_info,
        )
        # If aggressive was requested and relevance compression is still over budget
        if strategy_name == "aggressive_truncate":
            result_total = sum(m.token_count for m in result)
            if result_total > effective_budget:
                curated = self._aggressive_truncate(messages)
                per_index = self._aggressive_truncate_per_index(messages, curated)
                self.last_decision = ContextDecision(
                    turn=turn,
                    strategy="aggressive_truncate",
                    budget_total=budget,
                    budget_used=sum(m.token_count for m in curated),
                    budget_tools=effective_tool_tokens,
                    budget_reserve=self._budget.response_reserve,
                    messages_in=messages_in,
                    messages_out=len(curated),
                    compressed_count=len(messages) - len(curated),
                    memory_injected=memory_injected,
                    history_compressed=True,
                    decisions=self._make_decisions(
                        messages,
                        per_index=per_index,
                        phase0_info=p0_info,
                        default_outcome="kept",
                        default_reason="aggressive_truncate_kept",
                    ),
                    explanation=f"Aggressive truncate: kept system + last {self._strategy.aggressive_keep_turns} turns",
                )
                report = self._build_context_report(
                    turn=turn,
                    strategy_name="aggressive_truncate",
                    curated=curated,
                    messages=messages,
                    tool_token_estimate=effective_tool_tokens,
                    memory_context=memory_context,
                    memory_injected=memory_injected,
                    messages_in=messages_in,
                )
                report.tool_results_pruned = p0_pruned
                report.tool_results_tokens_saved = p0_saved
                self.last_report = report
                return self._apply_context_injections(
                    curated,
                    skill_messages,
                    pin_messages,
                )
        report = self._build_context_report(
            turn=turn,
            strategy_name=effective_strategy,
            curated=result,
            messages=messages,
            tool_token_estimate=effective_tool_tokens,
            memory_context=memory_context,
            memory_injected=memory_injected,
            messages_in=messages_in,
        )
        report.tool_results_pruned = p0_pruned
        report.tool_results_tokens_saved = p0_saved
        self.last_report = report
        return self._apply_context_injections(result, skill_messages, pin_messages)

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
    ) -> list[Message]:
        """Async compression: uses LLM when available, falls back to keyword-based."""
        p0_info = p0_info or {}
        keep_head = 1
        keep_tail = min(len(messages) - keep_head, self._strategy.tail_preserve_keep_recent)

        raw_tail_start = len(messages) - keep_tail if keep_tail > 0 else len(messages)
        tail_start_idx = self._align_tail_start(messages, keep_head, raw_tail_start)

        head = messages[:keep_head]
        tail = messages[tail_start_idx:]
        middle = messages[keep_head:tail_start_idx]

        head_tokens = sum(m.token_count for m in head)
        tail_tokens = sum(m.token_count for m in tail)
        summary_budget = budget - head_tokens - tail_tokens - 100

        middle_tokens = sum(m.token_count for m in middle)

        # Try LLM compression if gateway is available and middle section is large enough
        if (
            self._gateway is not None
            and middle
            and middle_tokens > _LLM_COMPRESSION_THRESHOLD
            and summary_budget > 0
        ):
            try:
                # Preserve turn numbers already covered by prior committed
                # CompactionOps so a 2nd/3rd consolidated compaction does NOT
                # strip valid turn citations carried forward from epoch 1.
                prior_turns_covered: set[int] = set()
                for prev_op in self._compactions:
                    prior_turns_covered.update(prev_op.turns_covered)

                summary_text = await self._compress_with_llm(
                    middle,
                    summary_budget,
                    turn=turn,
                    trace_ctx=trace_ctx,
                    prefix_messages=head + middle,
                    extra_valid_turns=prior_turns_covered,
                )
                summary_msg = Message(role=MessageRole.USER, content=summary_text)
                result = head + [summary_msg] + tail

                # Commit a stable CompactionOp projection over the raw append-only
                # message indices so subsequent turns reuse this exact summary
                # prefix (95%+ KV prefix cache hit, zero redundant LLM summaries).
                raw_end_index = tail_start_idx + raw_index_offset
                if raw_end_index > keep_head:
                    turns_covered = sorted(
                        prior_turns_covered
                        | {m._turn for m in middle if m._turn is not None}
                    )
                    self._compactions = [
                        CompactionOp(
                            start_index=keep_head,
                            end_index=raw_end_index,
                            summary_content=summary_text,
                            summary_role="user",
                            turns_covered=turns_covered,
                            created_at_turn=turn,
                        )
                    ]
                    self._committed_prune_boundary = 0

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

                invalid_note = (
                    f"; stripped invalid turn refs: {', '.join(self._last_invalid_summary_refs)}"
                    if self._last_invalid_summary_refs
                    else ""
                )
                self.last_decision = ContextDecision(
                    turn=turn,
                    strategy="llm_summarize",
                    budget_total=budget,
                    budget_used=used_tokens,
                    budget_tools=effective_tool_tokens,
                    budget_reserve=self._budget.response_reserve,
                    messages_in=messages_in,
                    messages_out=len(result),
                    compressed_count=len(middle),
                    memory_injected=memory_injected,
                    history_compressed=True,
                    compressed_messages=compressed_descs,
                    decisions=self._make_decisions(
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
                return result
            except Exception:
                logger.warning(
                    "LLM compression failed, falling back to keyword-based compression",
                    exc_info=True,
                )

        # Fall back to sync keyword-based compression
        return self._compress_with_relevance(
            messages,
            budget=budget,
            turn=turn,
            messages_in=messages_in,
            effective_tool_tokens=effective_tool_tokens,
            memory_injected=memory_injected,
            p0_info=p0_info,
        )

    async def _compress_with_llm(
        self,
        messages: list[Message],
        budget_tokens: int,
        *,
        turn: int = 0,
        trace_ctx: Any = None,
        prefix_messages: list[Message] | None = None,
        extra_valid_turns: set[int] | None = None,
    ) -> str:
        """Use a cheap LLM to summarize middle messages semantically.

        When ``strategy.prefix_cache_compaction`` is enabled and
        ``prefix_messages`` has no tool-call/tool-result blocks (which providers
        like Anthropic reject when ``tools`` are omitted), replays the warm
        conversation prefix byte-for-byte with a trailing compaction prompt.
        Otherwise uses the provider-universal standalone 2-message summarizer.
        """
        assert self._gateway is not None  # Caller must check

        # Collect source turns present in the summarized slice PLUS turns
        # already covered by prior committed CompactionOps.
        valid_turns: set[int] = {
            msg._turn for msg in messages if msg._turn is not None
        }
        if extra_valid_turns:
            valid_turns |= extra_valid_turns

        # Estimate max_tokens for the summary response (~4 chars per token)
        max_summary_tokens = min(budget_tokens, 500)

        goal_instruction = ""
        if self._goal:
            goal_instruction = f"\nThe user's current goal is: {self._goal}\nPreserve details relevant to this goal."

        cite_instruction = (
            " Cite the source turn after each bullet in parentheses (e.g. '(t3)'), "
            f"using only turn numbers from {sorted(valid_turns)}."
            if valid_turns
            else ""
        )

        from arcana.contracts.llm import LLMRequest

        # Anthropic rejects requests containing tool_use / tool_result blocks
        # when `tools` is omitted. Only use same-prefix compaction when the
        # prefix contains no tool blocks; otherwise use standalone text summary.
        prefix_has_tool_blocks = bool(prefix_messages) and any(
            bool(m.tool_calls) or self._msg_role(m) == "tool"
            for m in (prefix_messages or ())
        )
        if (
            self._strategy.prefix_cache_compaction
            and prefix_messages
            and not prefix_has_tool_blocks
        ):
            # Same-prefix compaction: preserve exact warm prefix bytes and
            # append a single trailing user instruction.
            compaction_messages: list[Message] = list(prefix_messages)
            if self._msg_role(compaction_messages[-1]) == "user":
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
                f"Use at most {max_summary_tokens * 4} characters."
                f"{goal_instruction}"
            )
            compaction_messages.append(
                Message(role=MessageRole.USER, content=tail_prompt)
            )
            request = LLMRequest(messages=compaction_messages)
        else:
            conversation_lines: list[str] = []
            for msg in messages:
                role = self._msg_role(msg)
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
                f"Use at most {max_summary_tokens * 4} characters."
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

        # Use compression_model if configured, otherwise build a cheap default
        config = self._compression_model
        if config is None:
            # Derive a cheap config from the gateway's default provider
            provider_name = self._gateway.default_provider
            if provider_name is None:
                providers = self._gateway.list_providers()
                if not providers:
                    raise RuntimeError("No providers registered in gateway")
                provider_name = providers[0]
            config = ModelConfig(
                provider=provider_name,
                model_id="",  # Will be resolved by provider's default_model
                temperature=0.0,
                max_tokens=max_summary_tokens,
            )
            # Try to get the provider's default model
            provider = self._gateway.get(provider_name)
            if provider and hasattr(provider, "default_model"):
                dm = provider.default_model
                if isinstance(dm, str) and dm:
                    config = config.model_copy(update={"model_id": dm})

        # Observer lifecycle hooks around the compression call: it is an LLM
        # call like any other, so surface it the same way (fail-open).
        import time as _time

        from arcana.contracts.lifecycle import LLMRequestEvent, LLMResponseEvent
        from arcana.utils.hashing import canonical_hash

        run_id = trace_ctx.run_id if trace_ctx is not None else ""
        await self._emit_lifecycle(
            "llm_request",
            LLMRequestEvent(
                run_id=run_id,
                turn=turn,
                provider=config.provider,
                model=config.model_id,
                request_digest=canonical_hash(request),
            ),
        )
        _llm_start = _time.monotonic()
        try:
            response = await self._gateway.generate(request, config, trace_ctx=trace_ctx)
        except Exception as exc:
            await self._emit_lifecycle(
                "llm_response",
                LLMResponseEvent(
                    run_id=run_id,
                    turn=turn,
                    provider=config.provider,
                    model=config.model_id,
                    latency_ms=int((_time.monotonic() - _llm_start) * 1000),
                    success=False,
                    error=str(exc),
                ),
            )
            raise
        await self._emit_lifecycle(
            "llm_response",
            LLMResponseEvent(
                run_id=run_id,
                turn=turn,
                provider=config.provider,
                model=response.model or config.model_id,
                total_tokens=response.usage.total_tokens if response.usage else 0,
                cached_tokens=response.usage.cached_tokens if response.usage else None,
                latency_ms=int((_time.monotonic() - _llm_start) * 1000),
                finish_reason=response.finish_reason or "",
                success=True,
            ),
        )
        # Record usage so the agent can fold compression cost into the
        # reported total + budget (otherwise long conversations under-count).
        self._last_compression_usage = response.usage
        summary = response.content or ""

        # Validate cited turn numbers against actual turns present in the
        # summarized slice; strip fabricated refs and record them for audit.
        summary, invalid_refs = _validate_summary_turn_refs(summary, valid_turns)
        self._last_invalid_summary_refs = invalid_refs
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

        if self._recall_enabled:
            header = (
                f"[arcana:summary{turns_part} · source turns cited; "
                "recall(turn=N) retrieves verbatim]"
            )
        else:
            header = f"[arcana:summary{turns_part} · source turns cited]"

        return f"{header}\n{summary}"

    def _relevance_score(self, msg: Message) -> float:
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
        if self._goal_keywords:
            msg_keywords = _extract_keywords(content)
            overlap = len(self._goal_keywords & msg_keywords)
            score += min(overlap * 0.1, 0.4)

        # Error/diagnosis content is always important
        if "error" in content or "failed" in content or "recovery" in content:
            score += 0.3

        return min(score, 1.0)

    # ------------------------------------------------------------------
    # V1 Policy mode — for Agent + AdaptivePolicy
    # ------------------------------------------------------------------

    def build(
        self,
        state: AgentState,
        step_context: StepContext,
        *,
        tool_descriptions: str | None = None,
        memory_results: str | None = None,
        recent_history: list[dict] | None = None,  # type: ignore[type-arg]
    ) -> WorkingSet:
        """Build the working set for a single LLM call (V1 policy mode)."""

        # Layer 0: Identity (always)
        identity = self._identity_block

        # Layer 1: Task
        task_content = f"Goal: {state.goal or 'No goal specified'}"
        if step_context.focus_instruction:
            task_content += f"\nFocus: {step_context.focus_instruction}"
        task = ContextBlock(
            layer=ContextLayer.TASK,
            key="task",
            content=task_content,
            token_count=estimate_tokens(task_content),
            priority=1.0,
            compressible=False,
        )

        # Layer 2: Working (dynamic)
        working_blocks: list[ContextBlock] = []
        remaining = self._budget.working_budget

        # Error context (highest priority)
        if step_context.previous_error:
            error_content = step_context.previous_error.get(
                "recovery_prompt", str(step_context.previous_error)
            )
            block = ContextBlock(
                layer=ContextLayer.WORKING,
                key="error_context",
                content=error_content,
                token_count=estimate_tokens(error_content),
                priority=0.95,
            )
            working_blocks.append(block)

        # Tool descriptions
        if step_context.needs_tools and tool_descriptions:
            block = ContextBlock(
                layer=ContextLayer.WORKING,
                key="tools",
                content=tool_descriptions,
                token_count=estimate_tokens(tool_descriptions),
                priority=0.8,
            )
            working_blocks.append(block)

        # Recent history (compressed)
        if recent_history:
            history_content = self._format_history(recent_history, max_entries=5)
            block = ContextBlock(
                layer=ContextLayer.WORKING,
                key="history",
                content=history_content,
                token_count=estimate_tokens(history_content),
                priority=0.6,
                compressible=True,
            )
            working_blocks.append(block)

        # Memory results
        if step_context.needs_memory and memory_results:
            block = ContextBlock(
                layer=ContextLayer.WORKING,
                key="memory",
                content=memory_results,
                token_count=estimate_tokens(memory_results),
                priority=0.5,
                compressible=True,
            )
            working_blocks.append(block)

        # Pack by priority (highest first), drop what doesn't fit
        working_blocks.sort(key=lambda b: b.priority, reverse=True)
        final_blocks = []
        dropped = []

        for block in working_blocks:
            if remaining >= block.token_count:
                final_blocks.append(block)
                remaining -= block.token_count
            else:
                dropped.append(block.key)

        total_tokens = (
            identity.token_count
            + task.token_count
            + sum(b.token_count for b in final_blocks)
        )

        return WorkingSet(
            identity=identity,
            task=task,
            working_blocks=final_blocks,
            total_tokens=total_tokens,
            dropped_keys=dropped,
        )

    def to_messages(self, working_set: WorkingSet) -> list[Message]:
        """Convert WorkingSet to LLM messages (V1 policy mode)."""
        messages = []

        # System message: identity + task
        system_content = working_set.identity.content
        if working_set.task.content:
            system_content += "\n\n" + working_set.task.content

        messages.append(
            Message(
                role=MessageRole.SYSTEM,
                content=system_content,
            )
        )

        # Working blocks as user context
        for block in working_set.working_blocks:
            if block.key == "history":
                messages.append(
                    Message(
                        role=MessageRole.USER,
                        content=f"[Context: {block.key}]\n{block.content}",
                    )
                )
            else:
                messages.append(
                    Message(
                        role=MessageRole.USER,
                        content=f"[{block.key}]\n{block.content}",
                    )
                )

        return messages

    def _format_history(
        self,
        history: list[dict],  # type: ignore[type-arg]
        max_entries: int = 5,
    ) -> str:
        """Format recent history into a compact string."""
        recent = history[-max_entries:] if len(history) > max_entries else history
        lines = []
        for entry in recent:
            role = entry.get("role", "unknown")
            content = entry.get("content", "")
            if len(content) > 200:
                content = content[:200] + "..."
            lines.append(f"{role}: {content}")
        return "\n".join(lines)
