"""Internal trace-minimization and event-emission helpers for ConversationAgent."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import uuid4

from arcana.contracts.trace import (
    BudgetSnapshot,
    EventType,
    PromptSnapshot,
    TraceEvent,
)
from arcana.utils.hashing import canonical_hash

if TYPE_CHECKING:
    from arcana.contracts.llm import LLMRequest, ModelConfig
    from arcana.contracts.state import AgentState
    from arcana.contracts.turn import TurnAssessment, TurnFacts
    from arcana.runtime.conversation import ConversationAgent


def digest_text(value: str | None) -> str | None:
    """Return canonical hash digest of non-empty text, or None."""
    return canonical_hash(value) if value else None


def minimized_turn_facts(facts: TurnFacts) -> dict[str, Any]:
    """Return TurnFacts with raw text/arguments replaced by evidence digests."""
    assistant_text = facts.assistant_text or ""
    thinking = facts.thinking or ""
    return {
        "assistant_text": None,
        "assistant_text_digest": digest_text(assistant_text),
        "assistant_text_chars": len(assistant_text),
        "tool_calls": [
            {
                "id": tc.id,
                "name": tc.name,
                "arguments": None,
                "arguments_digest": digest_text(tc.arguments),
                "arguments_chars": len(tc.arguments or ""),
            }
            for tc in facts.tool_calls
        ],
        "usage": facts.usage.model_dump() if facts.usage else None,
        "finish_reason": facts.finish_reason,
        "thinking": None,
        "thinking_digest": digest_text(thinking),
        "thinking_chars": len(thinking),
        "provider_metadata": None,
        "provider_metadata_keys": sorted(facts.provider_metadata.keys()),
        "provider_metadata_digest": (
            canonical_hash(facts.provider_metadata)
            if facts.provider_metadata
            else None
        ),
    }


def minimized_turn_assessment(assessment: TurnAssessment) -> dict[str, Any]:
    """Return TurnAssessment without the raw final answer."""
    answer = assessment.answer or ""
    return {
        "completed": assessment.completed,
        "failed": assessment.failed,
        "needs_clarification": assessment.needs_clarification,
        "answer": None,
        "answer_digest": digest_text(answer),
        "answer_chars": len(answer),
        "completion_reason": assessment.completion_reason,
        "confidence": assessment.confidence,
    }


def turn_trace_metadata(
    facts: TurnFacts,
    assessment: TurnAssessment,
    state: AgentState,
    *,
    include_turn_content: bool,
) -> dict[str, Any]:
    """Build privacy-aware TURN metadata."""
    if include_turn_content:
        return {
            "step": state.current_step,
            "facts": facts.model_dump(),
            "assessment": assessment.model_dump(),
            "trace_privacy": {
                "turn_content": "raw",
                "contains_raw_content": True,
                "reason": "trace_include_turn_content_enabled",
            },
        }

    return {
        "step": state.current_step,
        "facts": minimized_turn_facts(facts),
        "assessment": minimized_turn_assessment(assessment),
        "trace_privacy": {
            "turn_content": "minimized",
            "contains_raw_content": False,
            "omitted_fields": [
                "facts.assistant_text",
                "facts.thinking",
                "facts.tool_calls.arguments",
                "facts.provider_metadata",
                "assessment.answer",
            ],
        },
    }


def trace_turn(
    agent: ConversationAgent,
    facts: TurnFacts,
    assessment: TurnAssessment,
    state: AgentState,
) -> None:
    """Record turn facts and assessment to the agent's trace writer."""
    if not agent.trace_writer:
        return

    turn_step_id = getattr(agent, "_current_turn_step_id", None)
    prev_turn_step_id = getattr(agent, "_prev_turn_step_id", None)
    metadata = turn_trace_metadata(
        facts,
        assessment,
        state,
        include_turn_content=agent._trace_include_turn_content,
    )
    clamp_info = getattr(agent, "_last_max_tokens_clamp", None)
    if isinstance(clamp_info, dict) and clamp_info:
        metadata["max_tokens_clamp"] = dict(clamp_info)
        metadata["semantic_downgrades"] = ["max_tokens_clamped"]
    agent.trace_writer.write(
        TraceEvent(
            run_id=state.run_id,
            step_id=turn_step_id or str(uuid4()),
            parent_step_id=prev_turn_step_id,
            event_type=EventType.TURN,
            metadata=metadata,
        )
    )


def emit_context_decision_event(
    agent: ConversationAgent,
    state: AgentState,
) -> None:
    """Emit the CONTEXT_DECISION trace event with structured working-set evidence."""
    if not agent.trace_writer:
        return
    decision = agent._context_builder.last_decision
    if decision is None:
        return

    report = agent._context_builder.last_report
    metadata: dict[str, Any] = {
        "turn": decision.turn,
        "context_decision": decision.model_dump(),
        "explanation": decision.explanation,
        "compressed_count": decision.compressed_count,
        "messages_in": decision.messages_in,
        "messages_out": decision.messages_out,
    }
    if report is not None:
        metadata["context_report"] = report.model_dump()

    agent.trace_writer.write(
        TraceEvent(
            run_id=state.run_id,
            parent_step_id=getattr(agent, "_current_turn_step_id", None),
            event_type=EventType.CONTEXT_DECISION,
            metadata=metadata,
        )
    )


def emit_prompt_snapshot_event(
    agent: ConversationAgent,
    state: AgentState,
    request: LLMRequest,
    config: ModelConfig,
) -> None:
    """Emit the PROMPT_SNAPSHOT trace event when opted in."""
    if not agent._trace_include_prompt_snapshots:
        return
    if not agent.trace_writer:
        return

    budget_snapshot: BudgetSnapshot | None = None
    if agent.budget_tracker is not None:
        bt = agent.budget_tracker
        budget_snapshot = BudgetSnapshot(
            max_tokens=bt.max_tokens,
            max_cost_usd=bt.max_cost_usd,
            max_time_ms=bt.max_time_ms,
            max_iterations=bt.max_iterations,
            tokens_used=bt.tokens_used,
            cost_usd=bt.cost_usd,
            time_ms=bt.elapsed_ms,
            iterations_used=bt.iterations_used,
        )

    snapshot = PromptSnapshot(
        turn=state.current_step,
        model=config.model_id,
        messages=[m.model_dump() for m in request.messages],
        tools=list(request.tools or []),
        response_format=request.response_format,
        budget_snapshot=budget_snapshot,
    )

    agent.trace_writer.write(
        TraceEvent(
            run_id=state.run_id,
            parent_step_id=getattr(agent, "_current_turn_step_id", None),
            event_type=EventType.PROMPT_SNAPSHOT,
            model=config.model_id,
            metadata={
                "turn": state.current_step,
                "prompt_snapshot": snapshot.model_dump(),
            },
        )
    )
