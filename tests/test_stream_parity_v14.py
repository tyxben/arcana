"""Tests for Step 2A: Runtime.stream() semantic parity with Runtime.run().

Covers:
- StreamEvent.status populated on RUN_COMPLETE ("completed", "failed", "paused")
  and error populated on failure (e.g. max_turns exhaustion).
- Budget pause in Runtime.stream() -> resumable via Runtime.resume(), matching run().
- Final-answer structured output (response_format + on_parse_error) in Runtime.stream().
- One-time UserWarning when ChatSession is opened on a pause-configured Runtime.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

import arcana
from arcana.contracts.llm import (
    LLMRequest,
    LLMResponse,
    ModelConfig,
    StreamChunk,
    TokenUsage,
    ToolCallRequest,
)
from arcana.contracts.streaming import StreamEvent, StreamEventType
from arcana.gateway.base import ModelGateway
from arcana.gateway.registry import ModelGatewayRegistry
from arcana.runtime_core import Budget, Runtime, RuntimeConfig
from arcana.storage.sqlite import SQLiteStorageBackend


class _AnswerSchema(BaseModel):
    city: str
    temp_c: int


class _FakeProvider(ModelGateway):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)

    @property
    def provider_name(self) -> str:
        return "deepseek"

    @property
    def default_model(self) -> str:
        return "deepseek-chat"

    @property
    def supported_models(self) -> list[str]:
        return ["deepseek-chat"]

    async def generate(
        self, request: LLMRequest, config: ModelConfig, trace_ctx: Any = None
    ) -> LLMResponse:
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


def _make_runtime(
    tmp_path: Path,
    responses: list[LLMResponse],
    *,
    tools: list[Any] | None = None,
    on_budget_exceeded: str = "raise",
) -> tuple[Runtime, SQLiteStorageBackend]:
    storage = SQLiteStorageBackend(tmp_path / "state.db")
    rt = Runtime(
        providers={"deepseek": "test-key"},
        tools=tools,
        config=RuntimeConfig(
            default_provider="deepseek",
            default_model="deepseek-chat",
            checkpoint_dir=str(tmp_path / "ckpt"),
        ),
        storage=storage,
        trace=False,
        on_budget_exceeded=on_budget_exceeded,  # type: ignore[arg-type]
    )
    reg = ModelGatewayRegistry()
    reg.register("deepseek", _FakeProvider(responses))
    reg.set_default("deepseek")
    rt._gateway = reg
    return rt, storage


def _text(content: str) -> LLMResponse:
    return LLMResponse(
        content=content,
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        model="deepseek-chat",
        finish_reason="stop",
    )


def _tool(name: str, args: str, cid: str = "tc1") -> LLMResponse:
    return LLMResponse(
        content=None,
        tool_calls=[ToolCallRequest(id=cid, name=name, arguments=args)],
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        model="deepseek-chat",
        finish_reason="tool_calls",
    )


@pytest.mark.asyncio
async def test_stream_run_complete_carries_status_on_completed_and_max_turns_failed(
    tmp_path: Path,
) -> None:
    # 1. Direct answer fast path -> status="completed"
    rt1, s1 = _make_runtime(tmp_path / "r1", [_text("42")])
    events1: list[StreamEvent] = [e async for e in rt1.stream("What is 2+2?")]
    done1 = [e for e in events1 if e.event_type == StreamEventType.RUN_COMPLETE][-1]
    assert done1.status == "completed"
    assert done1.error is None
    await s1.close()

    # 2. max_turns exhaustion -> status="failed" with error populated
    @arcana.tool(description="Loop tool")
    def step_tool(n: int) -> str:
        return f"step-{n}"

    rt2, s2 = _make_runtime(
        tmp_path / "r2",
        [_tool("step_tool", '{"n":1}', "c1"), _tool("step_tool", '{"n":2}', "c2")],
        tools=[step_tool],
    )
    events2 = [
        e async for e in rt2.stream("loop forever", max_turns=2, auto_route=False)
    ]
    done2 = [e for e in events2 if e.event_type == StreamEventType.RUN_COMPLETE][-1]
    assert done2.status == "failed"
    assert done2.error is not None and "max_turns" in done2.error
    await s2.close()


@pytest.mark.asyncio
async def test_stream_budget_pause_matches_run_and_resumes_cleanly(tmp_path: Path) -> None:
    @arcana.tool(description="Lookup")
    def get_weather(city: str) -> str:
        return f"{city}: 22C"

    # Parity test: same goal via stream() vs run() under pause mode
    rt_stream, s_stream = _make_runtime(
        tmp_path / "stream",
        [_tool("get_weather", '{"city":"Tokyo"}', "c1"), _text("Tokyo is 22C.")],
        tools=[get_weather],
        on_budget_exceeded="pause",
    )
    stream_events = [
        e
        async for e in rt_stream.stream(
            "Check Tokyo weather",
            auto_route=False,
            budget=Budget(max_iterations=1, max_cost_usd=10.0, max_tokens=500_000),
        )
    ]
    paused_event = [
        e for e in stream_events if e.event_type == StreamEventType.RUN_COMPLETE
    ][-1]
    assert paused_event.status == "paused"
    assert paused_event.run_id

    resumed_from_stream = await rt_stream.resume(
        paused_event.run_id,
        additional_budget=Budget(max_iterations=2, max_cost_usd=10.0, max_tokens=500_000),
    )

    rt_run, s_run = _make_runtime(
        tmp_path / "run",
        [_tool("get_weather", '{"city":"Tokyo"}', "c1"), _text("Tokyo is 22C.")],
        tools=[get_weather],
        on_budget_exceeded="pause",
    )
    paused_run = await rt_run.run(
        "Check Tokyo weather",
        auto_route=False,
        budget=Budget(max_iterations=1, max_cost_usd=10.0, max_tokens=500_000),
    )
    resumed_from_run = await rt_run.resume(
        paused_run.run_id,
        additional_budget=Budget(max_iterations=2, max_cost_usd=10.0, max_tokens=500_000),
    )

    assert paused_event.status == paused_run.status == "paused"
    assert resumed_from_stream.status == resumed_from_run.status == "completed"
    assert resumed_from_stream.output == resumed_from_run.output == "Tokyo is 22C."

    await s_stream.close()
    await s_run.close()


@pytest.mark.asyncio
async def test_stream_structured_output_with_tools_and_parse_error(tmp_path: Path) -> None:
    @arcana.tool(description="Get temp")
    def get_temp(city: str) -> str:
        return "21"

    # 1. Valid structured output after tool call
    rt1, s1 = _make_runtime(
        tmp_path / "ok",
        [
            _tool("get_temp", '{"city":"Osaka"}', "c1"),
            _text("Osaka is 21 degrees."),
            _text('{"city": "Osaka", "temp_c": 21}'),
        ],
        tools=[get_temp],
    )
    events = [
        e
        async for e in rt1.stream(
            "Weather in Osaka",
            auto_route=False,
            response_format=_AnswerSchema,
        )
    ]
    tool_events = [e for e in events if e.event_type == StreamEventType.TOOL_END]
    assert len(tool_events) == 1
    done = [e for e in events if e.event_type == StreamEventType.RUN_COMPLETE][-1]
    assert done.status == "completed"
    assert done.metadata["structured_output"] == {"city": "Osaka", "temp_c": 21}
    assert _AnswerSchema.model_validate(json.loads(done.content or "")) == _AnswerSchema(
        city="Osaka", temp_c=21
    )
    await s1.close()

    # 2. Invalid JSON without recovery -> status="failed"
    rt2, s2 = _make_runtime(tmp_path / "bad", [_text("not valid json")])
    events2 = [
        e
        async for e in rt2.stream(
            "Weather",
            auto_route=False,
            response_format=_AnswerSchema,
        )
    ]
    done2 = [e for e in events2 if e.event_type == StreamEventType.RUN_COMPLETE][-1]
    assert done2.status == "failed"
    assert done2.error is not None
    await s2.close()

    # 3. Invalid JSON WITH on_parse_error recovery -> status="completed"
    rt3, s3 = _make_runtime(tmp_path / "recover", [_text("broken")])
    events3 = [
        e
        async for e in rt3.stream(
            "Weather",
            auto_route=False,
            response_format=_AnswerSchema,
            on_parse_error=lambda _raw, _err: _AnswerSchema(city="Kyoto", temp_c=19),
        )
    ]
    done3 = [e for e in events3 if e.event_type == StreamEventType.RUN_COMPLETE][-1]
    assert done3.status == "completed"
    assert done3.metadata["structured_output"] == {"city": "Kyoto", "temp_c": 19}
    await s3.close()


@pytest.mark.asyncio
async def test_chat_on_pause_runtime_warns_once(tmp_path: Path) -> None:
    rt, storage = _make_runtime(tmp_path, [], on_budget_exceeded="pause")

    with pytest.warns(UserWarning, match="not yet supported by ChatSession"):
        _c1 = rt.create_chat_session()

    # Second open must not re-warn
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        async with rt.chat() as _c2:
            pass
    assert not caught
    await storage.close()
