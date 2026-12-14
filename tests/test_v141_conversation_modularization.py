"""Tests for v1.4.1 conversation modularization, unified event dispatcher,
single structured-output parser, and error-signature circuit breaker.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

from arcana.contracts.context import ContextDecision
from arcana.contracts.lifecycle import (
    LLMRequestEvent,
    LLMResponseEvent,
    ToolEndEvent,
    ToolStartEvent,
    TurnEndEvent,
    TurnStartEvent,
)
from arcana.contracts.llm import (
    LLMRequest,
    LLMResponse,
    Message,
    MessageRole,
    ModelConfig,
    TokenUsage,
    ToolCallRequest,
)
from arcana.contracts.state import AgentState, ExecutionStatus
from arcana.contracts.streaming import StreamEventType
from arcana.contracts.tool import (
    ToolCall,
    ToolError,
    ToolErrorCategory,
    ToolResult,
    ToolSpec,
)
from arcana.contracts.trace import EventType
from arcana.contracts.turn import TurnAssessment, TurnFacts
from arcana.runtime._event_dispatcher import _EventDispatcher
from arcana.runtime._structured_output import (
    try_parse_json_object,
    validate_structured_output,
)
from arcana.runtime._tool_runner import (
    _fit_recall_json_within_limit as canonical_fit_recall,
)
from arcana.runtime._tool_runner import _ToolCallTracker
from arcana.runtime.conversation import (
    ConversationAgent,
    _fit_recall_json_within_limit,
)
from arcana.tool_gateway.gateway import ToolGateway
from arcana.tool_gateway.registry import ToolRegistry
from arcana.trace.reader import TraceReader
from arcana.trace.writer import TraceWriter

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _WeatherSchema(BaseModel):
    city: str
    temp_c: int


class _RecordingEmitter:
    """Minimal async event bus recording lifecycle hook payloads."""

    def __init__(self, *, fail: bool = False) -> None:
        self.events: list[tuple[str, Any]] = []
        self._fail = fail

    async def emit(self, name: str, **kwargs: Any) -> None:
        if self._fail:
            raise RuntimeError("observer failure")
        self.events.append((name, kwargs.get("event")))


def _tool_resp(name: str, args: dict[str, Any], call_id: str) -> LLMResponse:
    return LLMResponse(
        content=None,
        tool_calls=[
            ToolCallRequest(
                id=call_id,
                name=name,
                arguments=json.dumps(args),
            )
        ],
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        model="mock-model",
        finish_reason="tool_calls",
    )


def _text_resp(content: str) -> LLMResponse:
    return LLMResponse(
        content=content,
        tool_calls=None,
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        model="mock-model",
        finish_reason="stop",
    )


# ---------------------------------------------------------------------------
# 1. Single canonical _structured_output.py
# ---------------------------------------------------------------------------


class TestStructuredOutputCanonical:
    def test_try_parse_json_object_handles_think_fences_and_done_marker(self) -> None:
        raw = '<think>reasoning here</think>\n```json\n{"city": "Tokyo", "temp_c": 22}\n``` [DONE]'
        parsed = try_parse_json_object(raw, required_keys={"city", "temp_c"})
        assert parsed == {"city": "Tokyo", "temp_c": 22}

    def test_try_parse_json_object_rejects_missing_keys_non_dict_and_invalid_json(self) -> None:
        assert try_parse_json_object('{"city": "Tokyo"}', required_keys={"city", "temp_c"}) is None
        assert try_parse_json_object("[1, 2, 3]") is None
        assert try_parse_json_object("not json at all") is None
        assert try_parse_json_object("   [DONE]   ") is None

    @pytest.mark.asyncio
    async def test_validate_structured_output_with_think_fences_and_done(self) -> None:
        raw = '<think>check</think>\n```json\n{"city": "Osaka", "temp_c": 19}\n```\n[done]'
        outcome = await validate_structured_output(raw, _WeatherSchema)
        assert outcome.ok is True
        assert outcome.error is None
        assert outcome.model == _WeatherSchema(city="Osaka", temp_c=19)

    @pytest.mark.asyncio
    async def test_validate_structured_output_invalid_json_without_recovery(self) -> None:
        outcome = await validate_structured_output("broken json", _WeatherSchema)
        assert outcome.ok is False
        assert outcome.model is None
        assert isinstance(outcome.error, json.JSONDecodeError)

    @pytest.mark.asyncio
    async def test_validate_structured_output_on_parse_error_sync_and_async_recovery(self) -> None:
        # Sync recovery returning Pydantic model
        sync_outcome = await validate_structured_output(
            '{"city": "Kyoto"}',
            _WeatherSchema,
            on_parse_error=lambda _raw, _err: _WeatherSchema(city="Kyoto", temp_c=18),
        )
        assert sync_outcome.ok is True
        assert sync_outcome.model == _WeatherSchema(city="Kyoto", temp_c=18)

        # Async recovery returning dict (validated against response_format)
        async def _async_recover(_raw: Any, _err: Exception) -> dict[str, Any]:
            return {"city": "Sapporo", "temp_c": 4}

        async_outcome = await validate_structured_output(
            "not json",
            _WeatherSchema,
            on_parse_error=_async_recover,
        )
        assert async_outcome.ok is True
        assert async_outcome.model == _WeatherSchema(city="Sapporo", temp_c=4)

    @pytest.mark.asyncio
    async def test_finalize_structured_output_skips_reformat_when_valid(self) -> None:
        gateway = MagicMock()
        gateway.generate = AsyncMock()
        agent = ConversationAgent(
            gateway=gateway,
            model_config=ModelConfig(provider="mock", model_id="mock-model"),
            response_format_schema=_WeatherSchema.model_json_schema(),
        )
        state = AgentState(run_id="r-fmt", goal="weather")
        already_valid = '<think>ok</think>\n```json\n{"city": "Tokyo", "temp_c": 22}\n``` [DONE]'

        answer, new_state = await agent._finalize_structured_output(
            answer=already_valid,
            curated=[],
            config=ModelConfig(provider="mock", model_id="mock-model"),
            trace_ctx=None,
            state=state,
        )
        assert answer == already_valid
        assert new_state.tokens_used == 0
        gateway.generate.assert_not_called()


# ---------------------------------------------------------------------------
# 2. Unified _EventDispatcher across trace + lifecycle + stream
# ---------------------------------------------------------------------------


class TestEventDispatcherUnified:
    @pytest.mark.asyncio
    async def test_dispatcher_emits_across_trace_lifecycle_and_stream(
        self, tmp_path: Path
    ) -> None:
        writer = TraceWriter(trace_dir=tmp_path)
        emitter = _RecordingEmitter()
        dispatcher = _EventDispatcher(
            trace_writer=writer,
            event_emitter=emitter,
            trace_include_turn_content=False,
            trace_include_prompt_snapshots=True,
        )
        dispatcher._standalone_turn_step_id = "step-t1"

        run_id = "run-dispatch-1"
        state = AgentState(
            run_id=run_id,
            goal="check weather",
            status=ExecutionStatus.COMPLETED,
            current_step=1,
            working_memory={"answer": "Sunny"},
            tokens_used=42,
            cost_usd=0.001,
        )

        # Stream-only run lifecycle
        ev_start = dispatcher.emit_run_start(run_id=run_id, goal="check weather")
        assert ev_start.event_type == StreamEventType.RUN_START
        assert ev_start.content == "check weather"

        # Paired lifecycle + stream emissions
        await dispatcher.emit_turn_start(run_id=run_id, turn=1)
        await dispatcher.emit_llm_request(
            run_id=run_id, turn=1, provider="mock", model="m1", request_digest="abc123"
        )
        await dispatcher.emit_llm_response(
            run_id=run_id,
            turn=1,
            provider="mock",
            model="m1",
            latency_ms=12,
            success=True,
            total_tokens=42,
            finish_reason="stop",
        )
        ev_tool_start = await dispatcher.emit_tool_start(
            run_id=run_id,
            turn=1,
            step_id="0",
            tool_name="lookup",
            tool_call_id="tc-1",
            arguments={"q": "x"},
        )
        tool_res = ToolResult(tool_call_id="tc-1", name="lookup", success=True, output="ok")
        ev_tool_end = await dispatcher.emit_tool_end(
            run_id=run_id, turn=1, step_id="0", result=tool_res, duration_ms=5
        )
        ev_tool_result = dispatcher.emit_tool_result(run_id=run_id, result=tool_res)
        ev_turn_end = await dispatcher.emit_turn_end(
            run_id=run_id,
            turn=1,
            step_id="1",
            turn_tokens=42,
            turn_cost_usd=0.001,
            tool_calls_made=1,
            completed=True,
        )
        ev_complete = dispatcher.emit_run_complete(run_id=run_id, state=state)

        assert ev_tool_start.event_type == StreamEventType.TOOL_START
        assert ev_tool_end.event_type == StreamEventType.TOOL_END
        assert ev_tool_end.tool_duration_ms == 5
        assert ev_tool_result.event_type == StreamEventType.TOOL_RESULT
        assert ev_turn_end.event_type == StreamEventType.TURN_END
        assert ev_complete.event_type == StreamEventType.RUN_COMPLETE
        assert ev_complete.status == "completed"

        # Lifecycle observer received all typed events in order
        assert [name for name, _ in emitter.events] == [
            "turn_start",
            "llm_request",
            "llm_response",
            "tool_start",
            "tool_end",
            "turn_end",
        ]
        assert isinstance(emitter.events[0][1], TurnStartEvent)
        assert isinstance(emitter.events[1][1], LLMRequestEvent)
        assert isinstance(emitter.events[2][1], LLMResponseEvent)
        assert isinstance(emitter.events[3][1], ToolStartEvent)
        assert isinstance(emitter.events[4][1], ToolEndEvent)
        assert isinstance(emitter.events[5][1], TurnEndEvent)

        # Trace emissions through the same dispatcher
        dispatcher.emit_turn_event(
            TurnFacts(assistant_text="Sunny"),
            TurnAssessment(completed=True, answer="Sunny"),
            state,
        )
        dispatcher.emit_context_decision_event(
            state,
            decision=ContextDecision(
                turn=1,
                strategy="tail_preserve",
                budget_total=1000,
                budget_used=100,
                messages_in=2,
                messages_out=2,
            ),
        )
        dispatcher.emit_prompt_snapshot_event(
            state,
            LLMRequest(messages=[Message(role=MessageRole.USER, content="hi")]),
            ModelConfig(provider="mock", model_id="m1"),
        )
        dispatcher.emit_cognitive_primitive_event(
            run_id=run_id,
            primitive="recall",
            args={"turn": 1},
            result={"found": True, "messages": [{"role": "tool", "content": "secret payload"}]},
        )
        ev_err = dispatcher.emit_error_event(
            run_id=run_id, error="boom", error_type="RuntimeError", step_id="1"
        )
        assert ev_err.event_type == StreamEventType.ERROR
        assert ev_err.error == "boom"

        trace_events = TraceReader(trace_dir=tmp_path).read_events(run_id)
        trace_types = [e.event_type for e in trace_events]
        assert trace_types == [
            EventType.TURN,
            EventType.CONTEXT_DECISION,
            EventType.PROMPT_SNAPSHOT,
            EventType.COGNITIVE_PRIMITIVE,
            EventType.ERROR,
        ]
        cog_event = trace_events[3]
        assert cog_event.parent_step_id == "step-t1"
        assert cog_event.metadata["result"]["messages_redacted"] is True
        assert "messages" not in cog_event.metadata["result"]

    @pytest.mark.asyncio
    async def test_dispatcher_lifecycle_fails_open_when_emitter_raises(self) -> None:
        dispatcher = _EventDispatcher(event_emitter=_RecordingEmitter(fail=True))
        await dispatcher.emit_turn_start(run_id="r1", turn=1)
        ev = await dispatcher.emit_turn_end(run_id="r1", turn=1, step_id="1")
        assert ev.event_type == StreamEventType.TURN_END


# ---------------------------------------------------------------------------
# 3. Error-Signature Circuit Breaker (Prohibition #4)
# ---------------------------------------------------------------------------


class TestErrorSignatureCircuitBreaker:
    def test_tracker_trips_after_three_consecutive_same_signature_with_varied_args(
        self,
    ) -> None:
        tracker = _ToolCallTracker(has_input_handler=False)

        for turn, q in enumerate(["v1", "v2", "v3"], start=1):
            tc = ToolCallRequest(id=f"c{turn}", name="search", arguments=json.dumps({"q": q}))
            res = ToolResult(
                tool_call_id=f"c{turn}",
                name="search",
                success=False,
                error=ToolError(
                    category=ToolErrorCategory.VALIDATION,
                    code="BAD_QUERY",
                    message=f"Rejected query {q}",
                ),
            )
            notes = tracker.record_and_observe([tc], [res], current_turn=turn)
            if turn < 3:
                assert notes == []
                assert tracker.consecutive_error_count("search") == turn
            else:
                assert tracker.consecutive_error_count("search") == 3
                assert len(notes) == 1
                assert "search" in notes[0]
                assert "validation" in notes[0]
                assert "BAD_QUERY" in notes[0]
                assert "3 consecutive times" in notes[0]
                # Must not be confused with exact-argument spin-loop note
                assert "Identical tool call" not in notes[0]

    def test_tracker_resets_on_different_signature_and_on_success(self) -> None:
        tracker = _ToolCallTracker()

        def _fail(call_id: str, q: str, cat: ToolErrorCategory, code: str) -> list[str]:
            tc = ToolCallRequest(id=call_id, name="search", arguments=json.dumps({"q": q}))
            res = ToolResult(
                tool_call_id=call_id,
                name="search",
                success=False,
                error=ToolError(category=cat, code=code, message="failed"),
            )
            return tracker.record_and_observe([tc], [res], current_turn=1)

        # Two validation errors -> count 2
        assert _fail("c1", "a", ToolErrorCategory.VALIDATION, "BAD_QUERY") == []
        assert _fail("c2", "b", ToolErrorCategory.VALIDATION, "BAD_QUERY") == []
        assert tracker.consecutive_error_count("search") == 2

        # Different error signature resets count to 1 (does not trip)
        assert _fail("c3", "c", ToolErrorCategory.TIMEOUT, "UPSTREAM_TIMEOUT") == []
        assert tracker.consecutive_error_count("search") == 1

        # Two more of the new signature -> trips at count 3
        assert _fail("c4", "d", ToolErrorCategory.TIMEOUT, "UPSTREAM_TIMEOUT") == []
        tripped = _fail("c5", "e", ToolErrorCategory.TIMEOUT, "UPSTREAM_TIMEOUT")
        assert len(tripped) == 1
        assert "UPSTREAM_TIMEOUT" in tripped[0]

        # Tool succeeds -> resets counter cleanly to 0
        ok_tc = ToolCallRequest(id="c6", name="search", arguments='{"q": "good"}')
        ok_res = ToolResult(tool_call_id="c6", name="search", success=True, output="found")
        assert tracker.record_and_observe([ok_tc], [ok_res], current_turn=6) == []
        assert tracker.consecutive_error_count("search") == 0

        # Next two failures do not trip yet
        assert _fail("c7", "f", ToolErrorCategory.TIMEOUT, "UPSTREAM_TIMEOUT") == []
        assert _fail("c8", "g", ToolErrorCategory.TIMEOUT, "UPSTREAM_TIMEOUT") == []
        assert tracker.consecutive_error_count("search") == 2

    @pytest.mark.asyncio
    async def test_conversation_agent_injects_circuit_breaker_on_turn_4_and_resets_on_success(
        self,
    ) -> None:
        """End-to-end: 3 varied-arg calls with identical (tool, category, code) inject
        ``[Runtime observation]`` on turn 4, and a successful call resets the counter.
        """

        class _SearchProvider:
            @property
            def spec(self) -> ToolSpec:
                return ToolSpec(
                    name="search",
                    description="Search documents",
                    input_schema={
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                        "required": ["q"],
                    },
                )

            async def execute(self, call: ToolCall) -> ToolResult:
                q = call.arguments.get("q", "")
                if q == "valid":
                    return ToolResult(
                        tool_call_id=call.id,
                        name=call.name,
                        success=True,
                        output="matched record #42",
                    )
                return ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    success=False,
                    error=ToolError(
                        category=ToolErrorCategory.VALIDATION,
                        code="BAD_QUERY",
                        message=f"Unsupported query syntax: {q}",
                    ),
                )

            async def health_check(self) -> bool:
                return True

        registry = ToolRegistry()
        registry.register(_SearchProvider())
        tool_gw = ToolGateway(registry=registry)

        # Turn 1..3: 3 distinct args, all fail with (search, validation, BAD_QUERY)
        # Turn 4: receives circuit-breaker observation, calls valid query -> succeeds (resets!)
        # Turn 5..6: 2 more distinct failing args -> counter reaches 2 (< 3, no new breaker note)
        # Turn 7: final answer
        scripted_responses = [
            _tool_resp("search", {"q": "v1"}, "tc-1"),
            _tool_resp("search", {"q": "v2"}, "tc-2"),
            _tool_resp("search", {"q": "v3"}, "tc-3"),
            _tool_resp("search", {"q": "valid"}, "tc-4"),
            _tool_resp("search", {"q": "after-reset-1"}, "tc-5"),
            _tool_resp("search", {"q": "after-reset-2"}, "tc-6"),
            _text_resp("Completed after switching query format."),
        ]

        captured_requests: list[LLMRequest] = []
        gateway = MagicMock()

        async def _mock_generate(
            request: LLMRequest, config: ModelConfig, trace_ctx: Any = None
        ) -> LLMResponse:
            captured_requests.append(request)
            return scripted_responses[len(captured_requests) - 1]

        gateway.generate = AsyncMock(side_effect=_mock_generate)
        gateway.stream = MagicMock(side_effect=NotImplementedError)
        gateway.default_provider = "mock"
        gateway.get = MagicMock(return_value=None)

        agent = ConversationAgent(
            gateway=gateway,
            model_config=ModelConfig(provider="mock", model_id="mock-model"),
            tool_gateway=tool_gw,
            max_turns=10,
            auto_route=False,
        )

        state = await agent.run("Find the record")
        assert state.status == ExecutionStatus.COMPLETED
        assert len(captured_requests) == 7

        def _runtime_observations(req: LLMRequest) -> list[str]:
            return [
                m.content
                for m in req.messages
                if m.role == MessageRole.USER
                and isinstance(m.content, str)
                and m.content.startswith("[Runtime observation]")
            ]

        # Turns 1, 2, 3: no [Runtime observation] because args were varied (v1, v2, v3)
        assert _runtime_observations(captured_requests[0]) == []
        assert _runtime_observations(captured_requests[1]) == []
        assert _runtime_observations(captured_requests[2]) == []

        # Turn 4: circuit-breaker observation injected after 3 consecutive identical error signatures
        turn4_obs = _runtime_observations(captured_requests[3])
        assert len(turn4_obs) == 1
        assert "Repeating error signature" in turn4_obs[0]
        assert "search" in turn4_obs[0]
        assert "validation" in turn4_obs[0]
        assert "BAD_QUERY" in turn4_obs[0]
        assert "3 consecutive times" in turn4_obs[0]

        # Turns 5, 6, 7: after Turn 4 succeeded, 2 new failures must NOT emit a 2nd breaker note
        assert len(_runtime_observations(captured_requests[4])) == 1
        assert len(_runtime_observations(captured_requests[5])) == 1
        assert len(_runtime_observations(captured_requests[6])) == 1


# ---------------------------------------------------------------------------
# 4. Modularization & backward-compatibility guards
# ---------------------------------------------------------------------------


class TestConversationModularization:
    def test_conversation_is_decomposed_and_keeps_minimal_public_surface(self) -> None:
        import arcana.runtime.conversation as conv_mod

        assert conv_mod.__all__ == ["ConversationAgent"]

        conv_path = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "arcana"
            / "runtime"
            / "conversation.py"
        )
        source = conv_path.read_text(encoding="utf-8")
        lines = source.splitlines()
        assert len(lines) <= 1150, f"conversation.py grew to {len(lines)} lines"

        tree = ast.parse(source)
        method_lengths: dict[str, int] = {}
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "ConversationAgent":
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        assert item.end_lineno is not None
                        method_lengths[item.name] = item.end_lineno - item.lineno + 1

        assert "_run_turn_loop" in method_lengths
        assert method_lengths["_run_turn_loop"] <= 200

        for phase_method in (
            "_prepare_turn_context",
            "_check_pre_call_budget",
            "_stream_llm_turn",
            "_execute_turn_tools",
            "_finalize_turn_answer",
            "_maybe_save_periodic_checkpoint",
        ):
            assert phase_method in method_lengths

    def test_fit_recall_json_within_limit_reexported_from_conversation(self) -> None:
        assert _fit_recall_json_within_limit is canonical_fit_recall
        raw = json.dumps({"turn": 1, "found": True, "messages": [{"content": "x" * 500}]})
        fitted = _fit_recall_json_within_limit(raw, 200)
        assert len(fitted) <= 200
        parsed = json.loads(fitted)
        assert parsed["truncated"] is True
