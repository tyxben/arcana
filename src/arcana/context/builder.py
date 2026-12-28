"""Working Set Context Builder -- assembles minimal context for each LLM call."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from arcana.context.compression import (
    _LLM_COMPRESSION_THRESHOLD as _LLM_COMPRESSION_THRESHOLD,
)
from arcana.context.compression import (
    CompactionOp as CompactionOp,
)
from arcana.context.compression import (
    _CompressionMixin,
)
from arcana.context.compression import (
    _extract_keywords as _extract_keywords,
)
from arcana.context.compression import (
    _validate_summary_turn_refs as _validate_summary_turn_refs,
)
from arcana.context.compression import (
    enforce_hard_window_ceiling as enforce_hard_window_ceiling,
)
from arcana.context.skill_injection import _SkillInjectionMixin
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


@dataclass
class _PreparedTurn:
    """Intermediate state prepared before strategy execution for a conversation turn."""

    messages: list[Message]
    pin_messages: list[Message]
    skill_messages: list[Message]
    effective_tool_tokens: int
    budget: int
    effective_budget: int
    total: int
    messages_in: int
    memory_context: str | None
    memory_injected: bool
    raw_index_offset: int
    p0_pruned: int
    p0_saved: int
    p0_info: dict[int, int]
    strategy_name: str


class WorkingSetBuilder(_CompressionMixin, _SkillInjectionMixin):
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

        # Usage and model ID from LLM compression calls, pending accounting by
        # the agent (folded into reported cost + budget). Accumulated in a list
        # via ``_record_compression_usage`` BEFORE summary content validation
        # so empty/failed LLM summaries still charge their real token spend.
        self._last_compression_usage: Any = None
        self._last_compression_model_id: str | None = None
        self._token_calibration_ratio: float = 1.0
        self._pending_compression_usages: list[tuple[Any, str | None]] = []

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

    def _record_compression_usage(self, usage: Any, model_id: str | None) -> None:
        """Record actual usage from an LLM compression call immediately upon response."""
        self._pending_compression_usages.append((usage, model_id))
        self._last_compression_usage = usage
        self._last_compression_model_id = model_id

    @property
    def last_compression_model_id(self) -> str | None:
        """Model ID used by the most recent LLM compression call, if any."""
        return self._last_compression_model_id

    def consume_compression_usages(self) -> list[tuple[Any, str | None]]:
        """Return and clear all pending ``(usage, model_id)`` compression records."""
        if self._pending_compression_usages:
            drained = list(self._pending_compression_usages)
            self._pending_compression_usages.clear()
            self._last_compression_usage = None
            return drained
        if self._last_compression_usage is not None:
            usage = self._last_compression_usage
            self._last_compression_usage = None
            return [(usage, self._last_compression_model_id)]
        return []

    def consume_compression_usage(self) -> Any:
        """Return and clear usage from the last LLM compression call.

        ``abuild_conversation_context`` records the token usage of any LLM
        summarization it performs (including responses that fall back due to
        empty summary text). The agent calls this once per turn and folds the
        usage into reported cost + budget, so compression is never an un-counted
        cost. Returns ``None`` when no LLM compression ran.
        """
        drained = self.consume_compression_usages()
        if not drained:
            return None
        return drained[-1][0]

    def set_goal(self, goal: str) -> None:
        """Update goal keywords for relevance scoring."""
        self._goal = goal
        self._goal_keywords = _extract_keywords(goal)
        self._memory_injected = False
        self._compactions.clear()
        self._committed_prune_boundary = 0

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

    # ------------------------------------------------------------------
    # Pin & context block injections
    # ------------------------------------------------------------------

    def _active_pins(self, *, turn: int) -> list[Any]:
        """Return active pins for ``turn`` (or empty when no pin state)."""
        if self._pin_state is None:
            return []
        try:
            return list(self._pin_state.active_at(turn))
        except Exception:  # pragma: no cover — defensive
            return []

    def _pin_messages(self, *, turn: int) -> list[Message]:
        """Render active pins as system-role ``Message`` objects."""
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
        """Add one MessageDecision per active pin to ``decision.decisions``."""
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
    # V2 Conversation mode — shared turn preparation & finalization
    # ------------------------------------------------------------------

    def _prepare_conversation_turn(
        self,
        messages: list[Message],
        *,
        memory_context: str | None,
        tool_token_estimate: int,
        turn: int,
    ) -> _PreparedTurn:
        """Run budget reservation, memory injection, compaction projection, and Phase 0 pruning."""
        # Reserve token budget for active pins & skills (injected post-compression).
        pin_messages = self._pin_messages(turn=turn)
        pin_tokens = self._pin_token_total(pin_messages)
        skill_messages = self._skill_messages()
        skill_tokens = self._skill_token_total(skill_messages)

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
            if (
                self._budget.memory_budget is not None
                and mem_tokens > self._budget.memory_budget
            ):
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
                    merged = (
                        f"[Run context]\n{memory_context}\n\n"
                        f"{_content_text(_mm.content)}"
                    )
                    messages = [
                        *messages[:_mi],
                        Message(role=MessageRole.USER, content=merged),
                        *messages[_mi + 1 :],
                    ]
                    break
            else:
                # No user message yet — insert after system
                messages = [
                    messages[0],
                    Message(
                        role=MessageRole.USER,
                        content=f"[Run context]\n{memory_context}",
                    ),
                    *messages[1:],
                ]
            total = sum(m.token_count for m in messages)
            memory_injected = True
            self._memory_injected = True

        # Project through any committed CompactionOps (append-only raw history
        # stays untouched while prefix remains byte-stable across turns).
        messages, raw_index_offset, shadowed_count = self._apply_committed_compactions(
            messages
        )
        if shadowed_count > 0:
            total = sum(m.token_count for m in messages)

        # Phase 0: prune stale tool results (zero-cost, before compression)
        messages, p0_pruned, p0_saved, p0_info = self._prune_stale_tool_results(
            messages,
            current_turn=turn,
        )
        if p0_pruned > 0:
            total = sum(m.token_count for m in messages)

        # Check if history budget cap forces compression even if under total budget.
        # Never widen effective_budget past the remaining window budget.
        effective_budget = budget
        if self._budget.history_budget is not None and messages:
            sys_tokens = messages[0].token_count
            history_tokens = total - sys_tokens
            if history_tokens > self._budget.history_budget:
                effective_budget = min(budget, sys_tokens + self._budget.history_budget)

        utilization = total / max(self._budget.total_window, 1)
        strategy_name = self._resolve_strategy_name(utilization)

        return _PreparedTurn(
            messages=messages,
            pin_messages=pin_messages,
            skill_messages=skill_messages,
            effective_tool_tokens=effective_tool_tokens,
            budget=budget,
            effective_budget=effective_budget,
            total=total,
            messages_in=messages_in,
            memory_context=memory_context,
            memory_injected=memory_injected,
            raw_index_offset=raw_index_offset,
            p0_pruned=p0_pruned,
            p0_saved=p0_saved,
            p0_info=p0_info,
            strategy_name=strategy_name,
        )

    def _finalize_report_and_inject(
        self,
        prep: _PreparedTurn,
        *,
        curated: list[Message],
        strategy_name: str,
        turn: int,
    ) -> list[Message]:
        """Enforce hard window ceiling if needed, build ContextReport, and inject skills + pins."""
        ceiling_target = max(1, prep.effective_budget)
        if strategy_name != "passthrough" and (
            prep.effective_budget <= 0
            or sum(m.token_count for m in curated) > ceiling_target
        ):
            if prep.effective_budget <= 0:
                logger.warning(
                    "Context window effective_budget=%d <= 0 (tools/pins/skills/reserve "
                    "exhausted total_window=%d); applying maximum hard ceiling shrinkage.",
                    prep.effective_budget,
                    self._budget.total_window,
                )
            curated = enforce_hard_window_ceiling(
                curated, max_tokens=ceiling_target
            )
            final_used = sum(m.token_count for m in curated)
            if self.last_decision is not None:
                self.last_decision.budget_used = final_used
                self.last_decision.messages_out = len(curated)
                if final_used > ceiling_target:
                    self.last_decision.explanation += (
                        f" [warning: window floor reached ({final_used}/{ceiling_target} tokens)]"
                    )

        report = self._build_context_report(
            turn=turn,
            strategy_name=strategy_name,
            curated=curated,
            messages=prep.messages,
            tool_token_estimate=prep.effective_tool_tokens,
            memory_context=prep.memory_context,
            memory_injected=prep.memory_injected,
            messages_in=prep.messages_in,
        )
        report.tool_results_pruned = prep.p0_pruned
        report.tool_results_tokens_saved = prep.p0_saved
        self.last_report = report
        return self._apply_context_injections(
            curated,
            prep.skill_messages,
            prep.pin_messages,
        )

    def _finalize_passthrough(
        self,
        prep: _PreparedTurn,
        *,
        turn: int,
    ) -> list[Message]:
        """Record passthrough decision/report and return messages with injections."""
        self.last_decision = ContextDecision(
            turn=turn,
            strategy="passthrough",
            budget_total=prep.budget,
            budget_used=prep.total,
            budget_tools=prep.effective_tool_tokens,
            budget_reserve=self._budget.response_reserve,
            messages_in=prep.messages_in,
            messages_out=len(prep.messages),
            memory_injected=prep.memory_injected,
            decisions=self._make_decisions(
                prep.messages,
                phase0_info=prep.p0_info,
                default_outcome="kept",
                default_reason="passthrough",
            ),
            explanation=(
                f"Under budget ({prep.total}/{prep.budget} tokens), "
                f"all {len(prep.messages)} messages kept"
            ),
        )
        return self._finalize_report_and_inject(
            prep,
            curated=prep.messages,
            strategy_name="passthrough",
            turn=turn,
        )

    def _finalize_aggressive_truncate(
        self,
        prep: _PreparedTurn,
        *,
        turn: int,
    ) -> list[Message]:
        """Apply aggressive truncation fallback, enforce hard ceiling, record decision/report, and inject."""
        curated = self._aggressive_truncate(prep.messages)
        per_index = self._aggressive_truncate_per_index(prep.messages, curated)
        window_trimmed = False
        ceiling_target = max(1, prep.effective_budget)
        if (
            prep.effective_budget <= 0
            or sum(m.token_count for m in curated) > ceiling_target
        ):
            orig_id_to_index = {id(m): idx for idx, m in enumerate(prep.messages)}
            kept_orig_indices = [orig_id_to_index.get(id(m)) for m in curated]
            curated = enforce_hard_window_ceiling(
                curated, max_tokens=ceiling_target
            )
            window_trimmed = True
            for msg, orig_idx in zip(curated, kept_orig_indices, strict=True):
                if orig_idx is not None and orig_idx in per_index:
                    per_index[orig_idx]["token_count_after"] = msg.token_count

        explanation = (
            "Aggressive truncate: kept system + last "
            f"{self._strategy.aggressive_keep_turns} turns"
        )
        if window_trimmed:
            final_used = sum(m.token_count for m in curated)
            explanation += f" (enforced hard window ceiling <= {ceiling_target} tokens)"
            if final_used > ceiling_target:
                explanation += (
                    f" [warning: window floor reached ({final_used}/{ceiling_target} tokens)]"
                )

        self.last_decision = ContextDecision(
            turn=turn,
            strategy="aggressive_truncate",
            budget_total=prep.budget,
            budget_used=sum(m.token_count for m in curated),
            budget_tools=prep.effective_tool_tokens,
            budget_reserve=self._budget.response_reserve,
            messages_in=prep.messages_in,
            messages_out=len(curated),
            compressed_count=len(prep.messages) - len(curated),
            memory_injected=prep.memory_injected,
            history_compressed=True,
            decisions=self._make_decisions(
                prep.messages,
                per_index=per_index,
                phase0_info=prep.p0_info,
                default_outcome="kept",
                default_reason="aggressive_truncate_kept",
            ),
            explanation=explanation,
        )
        return self._finalize_report_and_inject(
            prep,
            curated=curated,
            strategy_name="aggressive_truncate",
            turn=turn,
        )

    # ------------------------------------------------------------------
    # V2 Conversation mode — public entry points
    # ------------------------------------------------------------------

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
        prep = self._prepare_conversation_turn(
            messages,
            memory_context=memory_context,
            tool_token_estimate=tool_token_estimate,
            turn=turn,
        )

        # Under budget — pass through (unless strategy forces compression)
        if prep.total <= prep.effective_budget:
            return self._finalize_passthrough(prep, turn=turn)

        # Over budget — try tail_preserve first (relevance compression),
        # then fall back to aggressive_truncate if result is still too large.
        effective_strategy = (
            prep.strategy_name
            if prep.strategy_name != "passthrough"
            else "tail_preserve"
        )
        result = self._compress_with_relevance(
            prep.messages,
            budget=prep.effective_budget,
            turn=turn,
            messages_in=prep.messages_in,
            effective_tool_tokens=prep.effective_tool_tokens,
            memory_injected=prep.memory_injected,
            p0_info=prep.p0_info,
        )

        if prep.strategy_name == "aggressive_truncate":
            result_total = sum(m.token_count for m in result)
            if result_total > prep.effective_budget:
                return self._finalize_aggressive_truncate(prep, turn=turn)

        return self._finalize_report_and_inject(
            prep,
            curated=result,
            strategy_name=effective_strategy,
            turn=turn,
        )

    async def abuild_conversation_context(
        self,
        messages: list[Message],
        *,
        memory_context: str | None = None,
        tool_token_estimate: int = 0,
        turn: int = 0,
        trace_ctx: Any = None,
        budget_tracker: Any = None,
        token_calibration_ratio: float = 1.0,
    ) -> list[Message]:
        """Async version of build_conversation_context.

        When a gateway is configured and the middle section is large enough,
        uses LLM-based semantic compression instead of keyword truncation.
        Falls back to sync compression if no gateway is set, if remaining
        budget cannot afford the compression LLM call, or on failure.

        ``trace_ctx`` is forwarded to the compression LLM call so it is
        audited; its usage is recorded for the caller to account via
        :meth:`consume_compression_usage`.
        """
        # Reset compression usage/model; set only if an LLM summarization runs.
        self._last_compression_usage = None
        self._last_compression_model_id = None
        self._token_calibration_ratio = max(0.25, min(2.5, float(token_calibration_ratio)))
        prep = self._prepare_conversation_turn(
            messages,
            memory_context=memory_context,
            tool_token_estimate=tool_token_estimate,
            turn=turn,
        )

        # Under budget — pass through
        if prep.total <= prep.effective_budget:
            return self._finalize_passthrough(prep, turn=turn)

        # Strategy: llm_summarize or aggressive_truncate with gateway available —
        # try LLM compression first (gateway-assisted), fall back to aggressive truncate
        if (
            prep.strategy_name in ("llm_summarize", "aggressive_truncate")
            and self._gateway is not None
        ):
            result = await self._acompress_with_relevance(
                prep.messages,
                budget=prep.effective_budget,
                turn=turn,
                messages_in=prep.messages_in,
                effective_tool_tokens=prep.effective_tool_tokens,
                memory_injected=prep.memory_injected,
                p0_info=prep.p0_info,
                trace_ctx=trace_ctx,
                raw_index_offset=prep.raw_index_offset,
                budget_tracker=budget_tracker,
            )
            if prep.strategy_name == "aggressive_truncate":
                result_total = sum(m.token_count for m in result)
                if result_total > prep.effective_budget:
                    return self._finalize_aggressive_truncate(prep, turn=turn)
            effective_strategy_after_llm = (
                self.last_decision.strategy
                if self.last_decision is not None
                else "llm_summarize"
            )
            return self._finalize_report_and_inject(
                prep,
                curated=result,
                strategy_name=effective_strategy_after_llm,
                turn=turn,
            )

        # Default: tail_preserve (or aggressive without gateway)
        effective_strategy = (
            prep.strategy_name
            if prep.strategy_name not in ("passthrough",)
            else "tail_preserve"
        )
        result = self._compress_with_relevance(
            prep.messages,
            budget=prep.effective_budget,
            turn=turn,
            messages_in=prep.messages_in,
            effective_tool_tokens=prep.effective_tool_tokens,
            memory_injected=prep.memory_injected,
            p0_info=prep.p0_info,
        )
        if prep.strategy_name == "aggressive_truncate":
            result_total = sum(m.token_count for m in result)
            if result_total > prep.effective_budget:
                return self._finalize_aggressive_truncate(prep, turn=turn)

        return self._finalize_report_and_inject(
            prep,
            curated=result,
            strategy_name=effective_strategy,
            turn=turn,
        )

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
            working_blocks.append(
                ContextBlock(
                    layer=ContextLayer.WORKING,
                    key="error_context",
                    content=error_content,
                    token_count=estimate_tokens(error_content),
                    priority=0.95,
                )
            )

        # Tool descriptions
        if step_context.needs_tools and tool_descriptions:
            working_blocks.append(
                ContextBlock(
                    layer=ContextLayer.WORKING,
                    key="tools",
                    content=tool_descriptions,
                    token_count=estimate_tokens(tool_descriptions),
                    priority=0.8,
                )
            )

        # Recent history (compressed)
        if recent_history:
            history_content = self._format_history(recent_history, max_entries=5)
            working_blocks.append(
                ContextBlock(
                    layer=ContextLayer.WORKING,
                    key="history",
                    content=history_content,
                    token_count=estimate_tokens(history_content),
                    priority=0.6,
                    compressible=True,
                )
            )

        # Memory results
        if step_context.needs_memory and memory_results:
            working_blocks.append(
                ContextBlock(
                    layer=ContextLayer.WORKING,
                    key="memory",
                    content=memory_results,
                    token_count=estimate_tokens(memory_results),
                    priority=0.5,
                    compressible=True,
                )
            )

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
