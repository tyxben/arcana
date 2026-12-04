"""Internal turn-parsing and turn-assessment helpers for ConversationAgent.

Kept strictly separate from the turn loop to enforce the TurnFacts /
TurnAssessment separation (Constitution Chapter IV & Principle 4 Corollary:
Thinking as Signal, Not Contract).
"""

from __future__ import annotations

from arcana.contracts.llm import LLMResponse
from arcana.contracts.state import AgentState
from arcana.contracts.turn import TurnAssessment, TurnFacts

_UNCERTAINTY_PATTERNS: tuple[str, ...] = (
    "not sure",
    "uncertain",
    "might be wrong",
    "i'm guessing",
    "hard to say",
    "unclear",
    "don't know",
    "not confident",
    "不确定",
    "可能不对",
    "不太确定",
)

_VERIFY_PATTERNS: tuple[str, ...] = (
    "need to verify",
    "should check",
    "let me confirm",
    "i should validate",
    "need to double-check",
    "需要验证",
    "应该确认",
)

_INCOMPLETE_PATTERNS: tuple[str, ...] = (
    "need more information",
    "missing data",
    "not enough context",
    "i don't have",
    "would need to know",
    "信息不足",
    "需要更多",
)


def parse_turn(response: object) -> TurnFacts:
    """Parse provider response into raw facts. ONLY facts, NO interpretation.

    This function MUST NOT set completed/failed/answer.
    Pure, deterministic, provider-to-framework mapping.
    """
    if not isinstance(response, LLMResponse):  # pragma: no cover
        raise TypeError(f"Expected LLMResponse, got {type(response).__name__}")

    thinking: str | None = None
    provider_metadata: dict[str, object] = {}

    if response.anthropic:
        if response.anthropic.thinking_blocks:
            thinking = "\n".join(
                tb.thinking for tb in response.anthropic.thinking_blocks
            )
        provider_metadata["anthropic"] = response.anthropic.model_dump()

    if response.gemini:
        if response.gemini.thinking_text:
            thinking = thinking or response.gemini.thinking_text
        provider_metadata["gemini"] = response.gemini.model_dump()

    return TurnFacts(
        assistant_text=response.content,
        tool_calls=response.tool_calls or [],
        usage=response.usage,
        finish_reason=response.finish_reason,
        thinking=thinking,
        provider_metadata=provider_metadata,
    )


def assess_turn(facts: TurnFacts, state: AgentState) -> TurnAssessment:
    """Runtime interprets the facts. Separate step, separate function.

    Trust the LLM's natural signals — no artificial markers needed.

    Rules, priority ordered:
    1. Tool calls present -> not done (LLM wants to act)
    2. No text and no tools -> failed
    3. finish_reason=stop + text -> completed (LLM chose to stop)
    4. finish_reason=length -> not done (LLM was cut off)
    """
    _ = state  # Reserved for state-informed signals; kept for signature parity.
    assessment = TurnAssessment()

    # Rule 1: tool calls present -> LLM wants to use tools, not done
    if facts.tool_calls:
        return assessment

    # Rule 2: no output at all -> something went wrong
    if not facts.assistant_text:
        assessment.failed = True
        assessment.completion_reason = "empty_response"
        return assessment

    text = facts.assistant_text.strip()

    # Rule 3: LLM stopped naturally with a response -> completed.
    if facts.finish_reason == "stop" and text:
        assessment.completed = True
        assessment.answer = text
        assessment.completion_reason = "natural_stop"
        assessment.confidence = 0.85

        # Thinking-informed confidence adjustment (NEVER overrides completion).
        if facts.thinking:
            thinking_lower = facts.thinking.lower()

            if any(p in thinking_lower for p in _UNCERTAINTY_PATTERNS):
                assessment.confidence *= 0.6

            if any(p in thinking_lower for p in _VERIFY_PATTERNS):
                assessment.confidence *= 0.7

            if any(p in thinking_lower for p in _INCOMPLETE_PATTERNS):
                assessment.confidence *= 0.5

        return assessment

    # Rule 4: finish_reason=length -> LLM was cut off, not done
    return assessment
