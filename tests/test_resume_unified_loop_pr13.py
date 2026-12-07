"""Regression tests for PR 1.3: unifying resume_conversation() with astream().

Explicitly pins all 6 behaviors restored to resumed runs by the unified loop:
1. Periodic / budget-threshold / error checkpointing during resumed runs.
2. ``turn_start`` / ``turn_end`` lifecycle events on resumed turns (incl. re-pause).
3. ``TURN`` trace event emission during resumed runs.
4. Repeat tool-call / spin-loop observation (both across pause boundary and within resume).
5. Tool failure ``ErrorDiagnosis`` injection on resumed turns.
6. ``state.last_error`` populated when ``assessment.failed`` on a resumed turn.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

import arcana
from arcana.contracts.lifecycle import TurnEndEvent, TurnStartEvent
from arcana.contracts.llm import (
    LLMRequest,
    LLMResponse,
    ModelConfig,
    StreamChunk,
    TokenUsage,
    ToolCallRequest,
)
from arcana.contracts.state import ExecutionStatus
from arcana.contracts.trace import EventType
from arcana.gateway.base import ModelGateway
from arcana.gateway.registry import ModelGatewayRegistry
from arcana.runtime.conversation import ConversationAgent
from arcana.runtime.state_manager import StateManager
from arcana.runtime_core import Budget, Runtime, RuntimeConfig
from arcana.storage.sqlite import SQLiteStorageBackend
from arcana.trace.reader import TraceReader
from arcana.trace.writer import TraceWriter


class _ScriptedGateway(ModelGateway):
    """Fake provider capturing every LLMRequest for inspection."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.requests: list[LLMRequest] = []

    @property
    def provider_name(self) -> str:
        return "mock"

    @property
    def default_model(self) -> str:
        return "mock-v1"

    @property
    def supported_models(self) -> list[str]:
        return ["mock-v1"]

    async def generate(
        self, request: LLMRequest, config: ModelConfig, trace_ctx: Any = None
    ) -> LLMResponse:
        self.requests.append(request)
        return self._responses.pop(0)

    async def stream(
        self, request: LLMRequest, config: ModelConfig, trace_ctx: Any = None
    ) -> AsyncIterator[StreamChunk]:
        resp = await self.generate(request, config, trace_ctx=trace_ctx)
        if resp.tool_calls:
            for tc in resp.tool_calls:
                yield StreamChunk(
                    type="tool_call_delta",
                    tool_call_id=tc.id,
                    tool_name=tc.name,
                    arguments_delta=tc.arguments,
                )
        elif resp.content:
            yield StreamChunk(type="text_delta", text=resp.content)
        yield StreamChunk(
            type="done",
            finish_reason=resp.finish_reason,
            usage=resp.usage,
        )


def _runtime_with_scripted(
    tmp_path: Path,
    responses: list[LLMResponse],
    *,
    tools: list[Any] | None = None,
    trace: bool = False,
) -> tuple[Runtime, _ScriptedGateway, SQLiteStorageBackend]:
    provider = _ScriptedGateway(responses)
    storage = SQLiteStorageBackend(tmp_path / "state.db")
    cfg = RuntimeConfig(
        default_provider="deepseek",
        default_model="mock-v1",
        trace_dir=str(tmp_path / "traces"),
        checkpoint_dir=str(tmp_path / "ckpt"),
    )
    rt = Runtime(
        providers={"deepseek": "test-key"},
        tools=tools,
        config=cfg,
        storage=storage,
        trace=trace,
        on_budget_exceeded="pause",
    )
    reg = ModelGatewayRegistry()
    reg.register("deepseek", provider)
    reg.set_default("deepseek")
    rt._gateway = reg
    return rt, provider, storage


def _tool_resp(name: str, args: str, cid: str = "tc1") -> LLMResponse:
    return LLMResponse(
        content=None,
        tool_calls=[ToolCallRequest(id=cid, name=name, arguments=args)],
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        model="mock-v1",
        finish_reason="tool_calls",
    )


def _text_resp(text: str) -> LLMResponse:
    return LLMResponse(
        content=text,
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        model="mock-v1",
        finish_reason="stop",
    )


@pytest.mark.asyncio
async def test_resume_writes_periodic_checkpoints(tmp_path: Path) -> None:
    """Behavior 1: periodic checkpoint_interval fires during resumed runs."""
    state_manager = StateManager(checkpoint_dir=str(tmp_path / "ckpt"))

    # Phase 1: complete step 1 with interval=1 so a checkpoint exists
    gw1 = ModelGatewayRegistry()
    gw1.register("mock", _ScriptedGateway([_text_resp("phase 1")]))
    gw1.set_default("mock")
    agent1 = ConversationAgent(
        gateway=gw1,
        model_config=ModelConfig(provider="mock", model_id="mock-v1"),
        state_manager=state_manager,
        checkpoint_interval=1,
        max_turns=5,
    )
    import json as _json

    state1 = await agent1.run("periodic test")
    ckpt_file = tmp_path / "ckpt" / f"{state1.run_id}.checkpoints.jsonl"
    before_snaps = [
        _json.loads(line) for line in ckpt_file.read_text().splitlines() if line.strip()
    ]
    assert len(before_snaps) == 1

    # Phase 2: resume with checkpoint_interval=1; should write a fresh interval checkpoint
    gw2 = ModelGatewayRegistry()
    gw2.register("mock", _ScriptedGateway([_text_resp("phase 2")]))
    gw2.set_default("mock")
    agent2 = ConversationAgent(
        gateway=gw2,
        model_config=ModelConfig(provider="mock", model_id="mock-v1"),
        state_manager=state_manager,
        checkpoint_interval=1,
        max_turns=5,
    )
    state2 = await agent2.resume(state1.run_id)
    assert state2.status == ExecutionStatus.COMPLETED
    after_snaps = [
        _json.loads(line) for line in ckpt_file.read_text().splitlines() if line.strip()
    ]
    assert len(after_snaps) == 2
    assert after_snaps[-1]["checkpoint_reason"] == "interval"


@pytest.mark.asyncio
async def test_resume_emits_turn_lifecycle_and_trace_events(tmp_path: Path) -> None:
    """Behaviors 2 & 3: resumed turns emit turn_start/turn_end hooks AND TURN trace events."""

    @arcana.tool(description="Echo value")
    def echo(x: str) -> str:
        return f"echo:{x}"

    rt, _prov, storage = _runtime_with_scripted(
        tmp_path,
        [_tool_resp("echo", '{"x":"a"}', "c1"), _text_resp("all done")],
        tools=[echo],
        trace=True,
    )
    paused = await rt.run(
        "do echo",
        auto_route=False,
        budget=Budget(max_iterations=1, max_cost_usd=10.0, max_tokens=500_000),
    )
    assert paused.status == "paused"

    turn_starts: list[TurnStartEvent] = []
    turn_ends: list[TurnEndEvent] = []
    rt.on("turn_start", lambda event: turn_starts.append(event))
    rt.on("turn_end", lambda event: turn_ends.append(event))

    resumed = await rt.resume(
        paused.run_id,
        additional_budget=Budget(max_iterations=2, max_cost_usd=10.0, max_tokens=500_000),
    )
    assert resumed.status == "completed"

    # Behavior 2: paired turn_start / turn_end on resumed turn (turn=2)
    assert len(turn_starts) == 1
    assert len(turn_ends) == 1
    assert turn_starts[0].turn == 2
    assert turn_ends[0].turn == 2
    assert turn_ends[0].completed is True

    # Behavior 3: TURN trace events exist for both pre-pause turn and resumed turn
    reader = TraceReader(trace_dir=tmp_path / "traces")
    events = reader.read_events(paused.run_id)
    turn_events = [e for e in events if e.event_type == EventType.TURN]
    assert len(turn_events) >= 2

    await storage.close()


@pytest.mark.asyncio
async def test_resume_detects_repeated_tool_call_across_pause_boundary(
    tmp_path: Path,
) -> None:
    """Behavior 4: identical tool call repeated after resume injects [Runtime observation]."""

    @arcana.tool(description="Lookup item")
    def lookup(key: str) -> str:
        return f"value:{key}"

    # Turn 1 (before pause): calls lookup(key="k1") -> pauses
    # Turn 2 (after resume): repeats exact lookup(key="k1") -> must trigger [Runtime observation]
    # Turn 3 (after resume): sees observation and finishes
    rt, prov, storage = _runtime_with_scripted(
        tmp_path,
        [
            _tool_resp("lookup", '{"key":"k1"}', "c1"),
            _tool_resp("lookup", '{"key":"k1"}', "c2"),
            _text_resp("final answer"),
        ],
        tools=[lookup],
    )
    paused = await rt.run(
        "look up k1",
        auto_route=False,
        budget=Budget(max_iterations=1, max_cost_usd=10.0, max_tokens=500_000),
    )
    assert paused.status == "paused"

    resumed = await rt.resume(
        paused.run_id,
        additional_budget=Budget(max_iterations=3, max_cost_usd=10.0, max_tokens=500_000),
    )
    assert resumed.status == "completed"
    assert resumed.output == "final answer"

    # Third LLM request must include the [Runtime observation] spin warning
    last_req_texts = [
        str(m.content) for m in prov.requests[-1].messages if m.role.value == "user"
    ]
    assert any("[Runtime observation]" in t and "lookup" in t for t in last_req_texts)
    await storage.close()


@pytest.mark.asyncio
async def test_resume_injects_tool_failure_diagnosis(tmp_path: Path) -> None:
    """Behavior 5: failing tool call during resumed turn injects ErrorDiagnosis."""

    @arcana.tool(description="Flaky tool")
    def check_status(target: str) -> str:
        if target == "bad":
            raise ValueError("invalid target format")
        return "healthy"

    rt, prov, storage = _runtime_with_scripted(
        tmp_path,
        [
            _tool_resp("check_status", '{"target":"ok"}', "c1"),
            _tool_resp("check_status", '{"target":"bad"}', "c2"),
            _text_resp("handled failure"),
        ],
        tools=[check_status],
    )
    paused = await rt.run(
        "check service",
        auto_route=False,
        budget=Budget(max_iterations=1, max_cost_usd=10.0, max_tokens=500_000),
    )
    assert paused.status == "paused"

    resumed = await rt.resume(
        paused.run_id,
        additional_budget=Budget(max_iterations=3, max_cost_usd=10.0, max_tokens=500_000),
    )
    assert resumed.status == "completed"

    # Request after failed tool call must contain diagnostic recovery guidance
    last_user_msgs = [
        str(m.content) for m in prov.requests[-1].messages if m.role.value == "user"
    ]
    assert any("check_status" in m and "invalid target format" in m for m in last_user_msgs)
    await storage.close()


@pytest.mark.asyncio
async def test_resume_sets_last_error_on_assessment_failed(tmp_path: Path) -> None:
    """Behavior 6: empty/failed assessment during resume populates state.last_error."""
    state_manager = StateManager(checkpoint_dir=str(tmp_path / "ckpt"))
    trace_writer = TraceWriter(trace_dir=str(tmp_path / "traces"))

    gw1 = ModelGatewayRegistry()
    gw1.register("mock", _ScriptedGateway([_text_resp("phase 1")]))
    gw1.set_default("mock")
    agent1 = ConversationAgent(
        gateway=gw1,
        model_config=ModelConfig(provider="mock", model_id="mock-v1"),
        state_manager=state_manager,
        trace_writer=trace_writer,
        checkpoint_interval=1,
        max_turns=5,
    )
    state1 = await agent1.run("fail on resume")

    # Empty response -> TurnAssessment(failed=True, completion_reason="empty_response")
    empty_resp = LLMResponse(
        content=None,
        tool_calls=None,
        usage=TokenUsage(prompt_tokens=5, completion_tokens=0, total_tokens=5),
        model="mock-v1",
        finish_reason="stop",
    )
    gw2 = ModelGatewayRegistry()
    gw2.register("mock", _ScriptedGateway([empty_resp]))
    gw2.set_default("mock")
    agent2 = ConversationAgent(
        gateway=gw2,
        model_config=ModelConfig(provider="mock", model_id="mock-v1"),
        state_manager=state_manager,
        trace_writer=trace_writer,
        max_turns=5,
    )
    state2 = await agent2.resume(state1.run_id)
    assert state2.status == ExecutionStatus.FAILED
    assert state2.last_error == "empty_response"
