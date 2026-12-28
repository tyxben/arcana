"""Context compression, pruning, compaction projections, and LLM summarization.

Facade module orchestrating internal compression submodules:
- :mod:`arcana.context._compaction_ops` — ``CompactionOp`` model, projection
  application, checkpoint serialization, citation validation, decisions & reports
- :mod:`arcana.context._truncation` — Phase 0 tool-result pruning, relevance
  scoring, L0-L3 fidelity degradation, atomic grouping, and aggressive truncation
- :mod:`arcana.context._window_ceiling` — hard context-window ceiling enforcement
- :mod:`arcana.context._llm_summarizer` — LLM summarization request building,
  prefix-cache compaction, budget-gated invocation, and keyword fallback

All previously exposed symbols (including private helpers and constants) are
re-exported here so existing imports, tests, and monkeypatches remain 100%
compatible.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from arcana.context._compaction_ops import (
    _TURN_CITE_GROUP_RE as _TURN_CITE_GROUP_RE,
)
from arcana.context._compaction_ops import (
    _TURN_CITE_SINGLE_RE as _TURN_CITE_SINGLE_RE,
)
from arcana.context._compaction_ops import (
    CompactionOp as CompactionOp,
)
from arcana.context._compaction_ops import (
    _validate_summary_turn_refs as _validate_summary_turn_refs,
)
from arcana.context._compaction_ops import (
    apply_committed_compactions as apply_committed_compactions,
)
from arcana.context._compaction_ops import (
    build_context_report as build_context_report,
)
from arcana.context._compaction_ops import (
    build_message_decisions as build_message_decisions,
)
from arcana.context._compaction_ops import (
    deserialize_compactions as deserialize_compactions,
)
from arcana.context._compaction_ops import (
    msg_role as msg_role,
)
from arcana.context._compaction_ops import (
    resolve_strategy_name as resolve_strategy_name,
)
from arcana.context._compaction_ops import (
    serialize_compactions as serialize_compactions,
)
from arcana.context._compaction_ops import (
    validate_summary_turn_refs as validate_summary_turn_refs,
)
from arcana.context._llm_summarizer import (
    _LEADING_THINK_RE as _LEADING_THINK_RE,
)
from arcana.context._llm_summarizer import (
    _LLM_COMPRESSION_THRESHOLD as _LLM_COMPRESSION_THRESHOLD,
)
from arcana.context._llm_summarizer import (
    AsyncCompressionOutcome as AsyncCompressionOutcome,
)
from arcana.context._llm_summarizer import (
    _compress_with_llm_with_model as _compress_with_llm_with_model,
)
from arcana.context._llm_summarizer import (
    _CompressionBudgetSkipped as _CompressionBudgetSkipped,
)
from arcana.context._llm_summarizer import (
    _strip_leading_think as _strip_leading_think,
)
from arcana.context._llm_summarizer import (
    acompress_with_relevance as acompress_with_relevance,
)
from arcana.context._llm_summarizer import (
    build_llm_compression_request as build_llm_compression_request,
)
from arcana.context._llm_summarizer import (
    compress_with_llm as compress_with_llm,
)
from arcana.context._llm_summarizer import (
    format_llm_summary as format_llm_summary,
)
from arcana.context._llm_summarizer import (
    resolve_compression_model_config as resolve_compression_model_config,
)
from arcana.context._truncation import (
    _extract_keywords as _extract_keywords,
)
from arcana.context._truncation import (
    aggressive_truncate as aggressive_truncate,
)
from arcana.context._truncation import (
    aggressive_truncate_per_index as aggressive_truncate_per_index,
)
from arcana.context._truncation import (
    align_tail_start as align_tail_start,
)
from arcana.context._truncation import (
    apply_fidelity as apply_fidelity,
)
from arcana.context._truncation import (
    compress_with_relevance as compress_with_relevance,
)
from arcana.context._truncation import (
    extract_keywords as extract_keywords,
)
from arcana.context._truncation import (
    group_atomic_units as group_atomic_units,
)
from arcana.context._truncation import (
    prune_stale_tool_results as prune_stale_tool_results,
)
from arcana.context._truncation import (
    relevance_score as relevance_score,
)
from arcana.context._window_ceiling import (
    _WINDOW_TRUNCATE_MARKER_TOKENS as _WINDOW_TRUNCATE_MARKER_TOKENS,
)
from arcana.context._window_ceiling import (
    _WINDOW_TRUNCATE_MIN_CHARS as _WINDOW_TRUNCATE_MIN_CHARS,
)
from arcana.context._window_ceiling import (
    _clone_message_with_content as _clone_message_with_content,
)
from arcana.context._window_ceiling import (
    _is_message_shrinkable as _is_message_shrinkable,
)
from arcana.context._window_ceiling import (
    _message_text_len as _message_text_len,
)
from arcana.context._window_ceiling import (
    _shrink_indices_to_budget as _shrink_indices_to_budget,
)
from arcana.context._window_ceiling import (
    _shrink_message_to_chars as _shrink_message_to_chars,
)
from arcana.context._window_ceiling import (
    _truncate_text_head_tail as _truncate_text_head_tail,
)
from arcana.context._window_ceiling import (
    enforce_hard_window_ceiling as enforce_hard_window_ceiling,
)
from arcana.contracts.context import (
    ContextDecision as ContextDecision,
)
from arcana.contracts.context import (
    ContextReport as ContextReport,
)
from arcana.contracts.context import (
    ContextStrategy as ContextStrategy,
)
from arcana.contracts.context import (
    MessageDecision as MessageDecision,
)
from arcana.contracts.context import (
    TokenBudget as TokenBudget,
)
from arcana.contracts.lifecycle import (
    LLMRequestEvent as LLMRequestEvent,
)
from arcana.contracts.lifecycle import (
    LLMResponseEvent as LLMResponseEvent,
)
from arcana.contracts.llm import (
    LLMRequest as LLMRequest,
)
from arcana.contracts.llm import (
    Message as Message,
)
from arcana.contracts.llm import (
    MessageRole as MessageRole,
)
from arcana.contracts.llm import (
    ModelConfig as ModelConfig,
)
from arcana.utils.hashing import canonical_hash as canonical_hash
from arcana.utils.models import estimate_preflight_cost as estimate_preflight_cost
from arcana.utils.tokens import _content_text as _content_text
from arcana.utils.tokens import estimate_tokens as estimate_tokens

if TYPE_CHECKING:
    from arcana.gateway.registry import ModelGatewayRegistry

logger = logging.getLogger(__name__)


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
