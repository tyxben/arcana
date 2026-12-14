"""Unified event dispatcher for ConversationAgent (v1.4.1 internal refactor).

Consolidates the three observability/streaming channels previously scattered
across ``ConversationAgent``:

1. **Trace channel** (``TraceWriter``): ``TURN``, ``CONTEXT_DECISION``,
   ``PROMPT_SNAPSHOT``, ``COGNITIVE_PRIMITIVE``, and ``ERROR`` trace events.
2. **Lifecycle observer channel** (``event_emitter`` / ``Runtime._EventBus``):
   fail-open ``turn_start``, ``turn_end``, ``llm_request``, ``llm_response``,
   ``tool_start``, and ``tool_end`` observer hooks.
3. **Stream channel** (``StreamEvent``): uniform builders for ``RUN_START``,
   ``RUN_COMPLETE``, ``CONTEXT_REPORT``, ``LLM_CHUNK``, ``LLM_THINKING``,
   ``STEP_COMPLETE``, ``TOOL_START``, ``TOOL_END``, ``TOOL_RESULT``,
   ``TURN_END``, ``INPUT_NEEDED``, and ``ERROR`` events.

Layering: L1 (``arcana.runtime``) — imports only stdlib, L0 contracts/utils,
and sibling L1 runtime helpers. Never imports facade or SDK modules.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from arcana.contracts.lifecycle import (
    LLMRequestEvent,
    LLMResponseEvent,
    ToolEndEvent,
    ToolStartEvent,
    TurnEndEvent,
    TurnStartEvent,
)
from arcana.contracts.state import AgentState, ExecutionStatus
from arcana.contracts.streaming import StreamEvent, StreamEventType
from arcana.contracts.trace import (
    BudgetSnapshot,
    EventType,
    PromptSnapshot,
    TraceEvent,
)
from arcana.runtime._conversation_trace import (
    emit_context_decision_event as _trace_emit_context_decision,
)
from arcana.runtime._conversation_trace import (
    emit_prompt_snapshot_event as _trace_emit_prompt_snapshot,
)
from arcana.runtime._conversation_trace import (
    trace_turn as _trace_emit_turn,
)
from arcana.runtime._conversation_trace import (
    turn_trace_metadata,
)

if TYPE_CHECKING:
    from arcana.contracts.llm import LLMRequest, ModelConfig
    from arcana.contracts.tool import ToolResult
    from arcana.contracts.turn import TurnAssessment, TurnFacts
    from arcana.runtime.conversation import ConversationAgent
    from arcana.trace.writer import TraceWriter

logger = logging.getLogger("arcana.runtime.conversation")


class _EventDispatcher:
    """Single internal dispatch surface for trace, lifecycle, and stream events.

    Can wrap a live :class:`ConversationAgent` (reading ``trace_writer``,
    ``_event_emitter``, ``_current_turn_step_id``, etc. dynamically so runtime
    mutations and test overrides are always respected) or operate standalone
    when constructed with explicit channel dependencies in unit tests.
    """

    def __init__(
        self,
        agent: ConversationAgent | None = None,
        *,
        trace_writer: TraceWriter | None = None,
        event_emitter: Any = None,
        trace_include_turn_content: bool = False,
        trace_include_prompt_snapshots: bool = False,
    ) -> None:
        self._agent = agent
        self._trace_writer_override = trace_writer
        self._event_emitter_override = event_emitter
        self._trace_include_turn_content_override = trace_include_turn_content
        self._trace_include_prompt_snapshots_override = trace_include_prompt_snapshots
        self._standalone_turn_step_id: str | None = None
        self._standalone_prev_turn_step_id: str | None = None

    # ------------------------------------------------------------------
    # Dynamic channel accessors (agent-backed or standalone)
    # ------------------------------------------------------------------

    @property
    def trace_writer(self) -> TraceWriter | None:
        if self._agent is not None:
            return self._agent.trace_writer
        return self._trace_writer_override

    @property
    def event_emitter(self) -> Any:
        if self._agent is not None:
            return self._agent._event_emitter
        return self._event_emitter_override

    @property
    def current_turn_step_id(self) -> str | None:
        if self._agent is not None:
            return getattr(self._agent, "_current_turn_step_id", None)
        return self._standalone_turn_step_id

    @property
    def prev_turn_step_id(self) -> str | None:
        if self._agent is not None:
            return getattr(self._agent, "_prev_turn_step_id", None)
        return self._standalone_prev_turn_step_id

    @property
    def trace_include_turn_content(self) -> bool:
        if self._agent is not None:
            return self._agent._trace_include_turn_content
        return self._trace_include_turn_content_override

    @property
    def trace_include_prompt_snapshots(self) -> bool:
        if self._agent is not None:
            return self._agent._trace_include_prompt_snapshots
        return self._trace_include_prompt_snapshots_override

    # ------------------------------------------------------------------
    # Core primitive emitters
    # ------------------------------------------------------------------

    async def emit_lifecycle(self, event: str, payload: Any) -> None:
        """Notify observer lifecycle hooks. Fail-open; never blocks the run."""
        emitter = self.event_emitter
        if emitter is None:
            return
        try:
            await emitter.emit(event, event=payload)
        except Exception:  # pragma: no cover - defensive belt-and-suspenders
            logger.debug("lifecycle emit failed for %s", event, exc_info=True)

    def emit_trace(self, event: TraceEvent) -> None:
        """Write a single trace event when a trace writer is configured."""
        writer = self.trace_writer
        if writer is None:
            return
        writer.write(event)

    def emit_event(
        self,
        event_type: StreamEventType,
        *,
        run_id: str,
        **kwargs: Any,
    ) -> StreamEvent:
        """Construct a ``StreamEvent`` through one canonical factory."""
        return StreamEvent(event_type=event_type, run_id=run_id, **kwargs)

    # ------------------------------------------------------------------
    # Run / stream event builders
    # ------------------------------------------------------------------

    def emit_run_start(self, *, run_id: str, goal: str) -> StreamEvent:
        """Build the ``RUN_START`` stream event."""
        return self.emit_event(
            StreamEventType.RUN_START,
            run_id=run_id,
            content=goal,
        )

    def emit_run_complete(
        self,
        *,
        run_id: str,
        state: AgentState,
    ) -> StreamEvent:
        """Build the ``RUN_COMPLETE`` stream event from terminal ``AgentState``."""
        return self.emit_event(
            StreamEventType.RUN_COMPLETE,
            run_id=run_id,
            status=state.status.value,
            content=state.working_memory.get("answer", ""),
            tokens_used=state.tokens_used,
            cost_usd=state.cost_usd,
            error=(
                state.last_error
                if state.status == ExecutionStatus.FAILED
                else None
            ),
        )

    def emit_context_report(
        self,
        *,
        run_id: str,
        step_id: str,
        ctx_report: Any,
    ) -> StreamEvent:
        """Build the ``CONTEXT_REPORT`` stream event."""
        return self.emit_event(
            StreamEventType.CONTEXT_REPORT,
            run_id=run_id,
            step_id=step_id,
            metadata=ctx_report.model_dump(),
        )

    def emit_llm_chunk(
        self,
        *,
        run_id: str,
        step_id: str,
        content: str,
    ) -> StreamEvent:
        """Build an ``LLM_CHUNK`` text delta stream event."""
        return self.emit_event(
            StreamEventType.LLM_CHUNK,
            run_id=run_id,
            step_id=step_id,
            content=content,
        )

    def emit_llm_thinking(
        self,
        *,
        run_id: str,
        step_id: str,
        thinking: str,
    ) -> StreamEvent:
        """Build an ``LLM_THINKING`` delta stream event."""
        return self.emit_event(
            StreamEventType.LLM_THINKING,
            run_id=run_id,
            step_id=step_id,
            thinking=thinking,
        )

    def emit_step_complete(
        self,
        *,
        run_id: str,
        content: str | None,
        step_id: str | None = None,
    ) -> StreamEvent:
        """Build a ``STEP_COMPLETE`` stream event."""
        return self.emit_event(
            StreamEventType.STEP_COMPLETE,
            run_id=run_id,
            step_id=step_id,
            content=content,
        )

    def emit_tool_result(
        self,
        *,
        run_id: str,
        result: ToolResult,
    ) -> StreamEvent:
        """Build a ``TOOL_RESULT`` stream event."""
        return self.emit_event(
            StreamEventType.TOOL_RESULT,
            run_id=run_id,
            content=result.output_str,
            tool_result_data=result.model_dump(),
        )

    def emit_input_needed(self, *, run_id: str, question: str) -> StreamEvent:
        """Build an ``INPUT_NEEDED`` stream event for ``ask_user``."""
        return self.emit_event(
            StreamEventType.INPUT_NEEDED,
            run_id=run_id,
            content=question,
        )

    # ------------------------------------------------------------------
    # Paired lifecycle + stream emissions
    # ------------------------------------------------------------------

    async def emit_turn_start(self, *, run_id: str, turn: int) -> None:
        """Notify ``turn_start`` lifecycle observers."""
        await self.emit_lifecycle(
            "turn_start",
            TurnStartEvent(run_id=run_id, turn=turn),
        )

    async def emit_turn_end(
        self,
        *,
        run_id: str,
        turn: int,
        step_id: str | None = None,
        turn_tokens: int = 0,
        turn_cost_usd: float = 0.0,
        tool_calls_made: int = 0,
        completed: bool = False,
        failed: bool = False,
        paused: bool = False,
    ) -> StreamEvent:
        """Notify ``turn_end`` lifecycle observers and build the ``TURN_END`` stream event."""
        await self.emit_lifecycle(
            "turn_end",
            TurnEndEvent(
                run_id=run_id,
                turn=turn,
                turn_tokens=turn_tokens,
                turn_cost_usd=turn_cost_usd,
                tool_calls_made=tool_calls_made,
                completed=completed,
                failed=failed,
                paused=paused,
            ),
        )
        return self.emit_event(
            StreamEventType.TURN_END,
            run_id=run_id,
            step_id=step_id,
            turn_tokens=turn_tokens,
            turn_cost_usd=turn_cost_usd,
        )

    async def emit_llm_request(
        self,
        *,
        run_id: str,
        turn: int,
        provider: str,
        model: str,
        request_digest: str,
    ) -> None:
        """Notify ``llm_request`` lifecycle observers."""
        await self.emit_lifecycle(
            "llm_request",
            LLMRequestEvent(
                run_id=run_id,
                turn=turn,
                provider=provider,
                model=model,
                request_digest=request_digest,
            ),
        )

    async def emit_llm_response(
        self,
        *,
        run_id: str,
        turn: int,
        provider: str,
        model: str,
        latency_ms: int,
        success: bool,
        total_tokens: int = 0,
        cached_tokens: int | None = None,
        finish_reason: str = "",
        error: str | None = None,
    ) -> None:
        """Notify ``llm_response`` lifecycle observers."""
        await self.emit_lifecycle(
            "llm_response",
            LLMResponseEvent(
                run_id=run_id,
                turn=turn,
                provider=provider,
                model=model,
                total_tokens=total_tokens,
                cached_tokens=cached_tokens,
                latency_ms=latency_ms,
                finish_reason=finish_reason,
                success=success,
                error=error,
            ),
        )

    async def emit_tool_start(
        self,
        *,
        run_id: str,
        turn: int,
        step_id: str,
        tool_name: str,
        tool_call_id: str,
        arguments: dict[str, Any],
    ) -> StreamEvent:
        """Notify ``tool_start`` lifecycle observers and return the ``TOOL_START`` stream event."""
        await self.emit_lifecycle(
            "tool_start",
            ToolStartEvent(
                run_id=run_id,
                turn=turn,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                arguments=arguments,
            ),
        )
        return self.emit_event(
            StreamEventType.TOOL_START,
            run_id=run_id,
            step_id=step_id,
            tool_name=tool_name,
            tool_args=arguments,
        )

    async def emit_tool_end(
        self,
        *,
        run_id: str,
        turn: int,
        step_id: str,
        result: ToolResult,
        duration_ms: int | None = None,
    ) -> StreamEvent:
        """Notify ``tool_end`` lifecycle observers and return the ``TOOL_END`` stream event."""
        await self.emit_lifecycle(
            "tool_end",
            ToolEndEvent(
                run_id=run_id,
                turn=turn,
                tool_name=result.name,
                tool_call_id=result.tool_call_id or "",
                success=result.success,
                error=result.error.message if result.error else None,
            ),
        )
        return self.emit_event(
            StreamEventType.TOOL_END,
            run_id=run_id,
            step_id=step_id,
            tool_name=result.name,
            tool_result=result.output_str,
            tool_duration_ms=duration_ms,
        )

    # ------------------------------------------------------------------
    # Trace event emissions
    # ------------------------------------------------------------------

    def emit_turn_event(
        self,
        facts: TurnFacts,
        assessment: TurnAssessment,
        state: AgentState,
    ) -> None:
        """Record a ``TURN`` trace event with privacy minimization defaults."""
        if self._agent is not None:
            _trace_emit_turn(self._agent, facts, assessment, state)
            return
        if self.trace_writer is None:
            return
        metadata = turn_trace_metadata(
            facts,
            assessment,
            state,
            include_turn_content=self.trace_include_turn_content,
        )
        self.emit_trace(
            TraceEvent(
                run_id=state.run_id,
                step_id=self.current_turn_step_id or str(uuid4()),
                parent_step_id=self.prev_turn_step_id,
                event_type=EventType.TURN,
                metadata=metadata,
            )
        )

    def emit_context_decision_event(
        self,
        state: AgentState,
        *,
        decision: Any = None,
        report: Any = None,
    ) -> None:
        """Record a ``CONTEXT_DECISION`` trace event with structured evidence."""
        if self._agent is not None and decision is None:
            _trace_emit_context_decision(self._agent, state)
            return
        if self.trace_writer is None or decision is None:
            return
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
        self.emit_trace(
            TraceEvent(
                run_id=state.run_id,
                parent_step_id=self.current_turn_step_id,
                event_type=EventType.CONTEXT_DECISION,
                metadata=metadata,
            )
        )

    def emit_prompt_snapshot_event(
        self,
        state: AgentState,
        request: LLMRequest,
        config: ModelConfig,
        *,
        budget_snapshot: BudgetSnapshot | None = None,
    ) -> None:
        """Record a ``PROMPT_SNAPSHOT`` trace event when opted in."""
        if self._agent is not None and budget_snapshot is None:
            _trace_emit_prompt_snapshot(self._agent, state, request, config)
            return
        if not self.trace_include_prompt_snapshots or self.trace_writer is None:
            return
        snapshot = PromptSnapshot(
            turn=state.current_step,
            model=config.model_id,
            messages=[m.model_dump() for m in request.messages],
            tools=list(request.tools or []),
            response_format=request.response_format,
            budget_snapshot=budget_snapshot,
        )
        self.emit_trace(
            TraceEvent(
                run_id=state.run_id,
                parent_step_id=self.current_turn_step_id,
                event_type=EventType.PROMPT_SNAPSHOT,
                model=config.model_id,
                metadata={
                    "turn": state.current_step,
                    "prompt_snapshot": snapshot.model_dump(),
                },
            )
        )

    def emit_cognitive_primitive_event(
        self,
        *,
        run_id: str,
        primitive: str,
        args: dict[str, Any],
        result: dict[str, Any],
    ) -> None:
        """Record a ``COGNITIVE_PRIMITIVE`` trace event, redacting recall bodies by default."""
        if self.trace_writer is None:
            return
        traced_args: dict[str, Any] = args
        if (
            primitive == "pin"
            and not self.trace_include_turn_content
            and isinstance(args.get("content"), str)
        ):
            traced_args = {k: v for k, v in args.items() if k != "content"}
            traced_args["content_chars"] = len(args["content"])
            traced_args["content_redacted"] = True

        traced_result: dict[str, Any] = result
        if (
            primitive == "recall"
            and not self.trace_include_turn_content
            and isinstance(result.get("messages"), list)
        ):
            msgs = result["messages"]
            total_chars = sum(
                len(str(m.get("content", ""))) for m in msgs if isinstance(m, dict)
            )
            traced_result = {
                k: v for k, v in result.items() if k != "messages"
            }
            traced_result["message_count"] = len(msgs)
            traced_result["total_chars"] = total_chars
            traced_result["messages_redacted"] = True

        self.emit_trace(
            TraceEvent(
                run_id=run_id,
                parent_step_id=self.current_turn_step_id,
                event_type=EventType.COGNITIVE_PRIMITIVE,
                metadata={
                    "primitive": primitive,
                    "args": traced_args,
                    "result": traced_result,
                },
            )
        )

    def emit_error_event(
        self,
        *,
        run_id: str,
        error: str,
        error_type: str | None = None,
        step_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> StreamEvent:
        """Record an ``ERROR`` trace event (if tracing) and return an ``ERROR`` stream event."""
        trace_meta = dict(metadata) if metadata else {}
        trace_meta.setdefault("error", error)
        if error_type:
            trace_meta.setdefault("error_type", error_type)
        self.emit_trace(
            TraceEvent(
                run_id=run_id,
                parent_step_id=self.current_turn_step_id,
                event_type=EventType.ERROR,
                metadata=trace_meta,
            )
        )
        return self.emit_event(
            StreamEventType.ERROR,
            run_id=run_id,
            step_id=step_id,
            error=error,
            error_type=error_type,
            metadata=metadata or {},
        )
