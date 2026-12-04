"""Regression suite for all v1.3.0 pre-release review findings (Bugs 1-11).

Uses strict OpenAI/DeepSeek and Anthropic wire-protocol validators rather than
permissive mocks so message-pairing, usage-accounting, trace-emission, process
cleanup, Rich escaping, redaction, resume fidelity, and SQLite lifecycle bugs
cannot regress silently.
"""

from __future__ import annotations

import asyncio
import io
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel
from rich.console import Console

import arcana
from arcana.cli.dx import redact_secrets, run_trace_timeline
from arcana.context.builder import WorkingSetBuilder
from arcana.contracts.context import ContextStrategy, TokenBudget
from arcana.contracts.llm import (
    Budget,
    LLMRequest,
    LLMResponse,
    Message,
    MessageRole,
    ModelConfig,
    StreamChunk,
    TokenUsage,
    ToolCallRequest,
)
from arcana.contracts.tool import SideEffect, ToolCall, ToolSpec
from arcana.contracts.trace import EventType, ToolCallRecord, TraceContext, TraceEvent
from arcana.eval.signals import extract_signals
from arcana.gateway.base import BudgetExceededError, ModelGateway, ProviderError
from arcana.gateway.budget import BudgetTracker
from arcana.gateway.providers.anthropic import (
    ANTHROPIC_AVAILABLE,
    AnthropicProvider,
    to_anthropic_request,
)
from arcana.gateway.providers.openai_compatible import OpenAICompatibleProvider
from arcana.gateway.registry import ModelGatewayRegistry
from arcana.runtime._conversation_checkpoint import restore_messages, serialize_messages
from arcana.runtime.stream_accumulator import StreamAccumulator
from arcana.sdk import _FunctionToolProvider
from arcana.storage.sqlite import SQLiteStorageBackend
from arcana.tool_gateway.execution_backend import SubprocessBackend
from arcana.trace.reader import TraceReader
from arcana.trace.writer import TraceWriter

# ---------------------------------------------------------------------------
# Strict wire-format validators (OpenAI/DeepSeek & Anthropic)
# ---------------------------------------------------------------------------


def assert_valid_openai_wire_messages(wire_messages: list[dict[str, Any]]) -> None:
    """Assert strict OpenAI/DeepSeek tool_calls <-> tool_call_id pairing rules."""
    i = 0
    n = len(wire_messages)
    while i < n:
        msg = wire_messages[i]
        role = msg.get("role")
        if role == "tool":
            raise AssertionError(
                f"Orphaned tool message at index {i} without preceding assistant tool_calls: {msg}"
            )
        if role == "assistant" and msg.get("tool_calls"):
            expected_ids = [tc["id"] for tc in msg["tool_calls"]]
            assert all(expected_ids), f"Empty tool_call id in assistant message {i}: {msg}"
            seen_ids: list[str] = []
            j = i + 1
            while j < n and wire_messages[j].get("role") == "tool":
                tcid = wire_messages[j].get("tool_call_id")
                assert tcid, f"Tool message at index {j} missing tool_call_id: {wire_messages[j]}"
                seen_ids.append(tcid)
                j += 1
            assert set(seen_ids) == set(expected_ids), (
                f"Mismatched tool responses after assistant[{i}]: "
                f"expected={expected_ids}, got={seen_ids}"
            )
            i = j
            continue
        i += 1


def assert_valid_anthropic_wire_request(params: dict[str, Any]) -> None:
    """Assert strict Anthropic Messages API alternating roles + tool_use/tool_result pairing."""
    msgs = params["messages"]
    assert msgs, "Anthropic messages must not be empty"
    for idx, msg in enumerate(msgs):
        role = msg["role"]
        assert role in ("user", "assistant"), f"Invalid Anthropic role at {idx}: {role}"
        if idx > 0:
            assert msgs[idx - 1]["role"] != role, (
                f"Adjacent same-role Anthropic messages at {idx - 1}/{idx}: {role}"
            )
        content = msg["content"]
        assert isinstance(content, list) and content, f"Empty content at {idx}"

        tool_uses = [b for b in content if b.get("type") == "tool_use"]
        if tool_uses:
            assert role == "assistant", f"tool_use in non-assistant message at {idx}"
            for b in content:
                if b.get("type") == "text":
                    assert b.get("text"), f"Empty text block alongside tool_use at {idx}"
            assert idx + 1 < len(msgs), f"assistant tool_use at {idx} has no following user message"
            next_msg = msgs[idx + 1]
            assert next_msg["role"] == "user"
            next_results = [
                b["tool_use_id"]
                for b in next_msg["content"]
                if b.get("type") == "tool_result"
            ]
            use_ids = [b["id"] for b in tool_uses]
            assert set(use_ids).issubset(set(next_results)), (
                f"Missing tool_result for tool_use IDs {use_ids} in message {idx + 1}: {next_results}"
            )

        tool_results = [b for b in content if b.get("type") == "tool_result"]
        if tool_results:
            assert role == "user", f"tool_result in non-user message at {idx}"
            assert idx > 0 and msgs[idx - 1]["role"] == "assistant"
            prev_use_ids = {
                b["id"]
                for b in msgs[idx - 1]["content"]
                if b.get("type") == "tool_use"
            }
            for tr in tool_results:
                assert tr["tool_use_id"] in prev_use_ids, (
                    f"Orphaned tool_result {tr['tool_use_id']!r} at {idx}; "
                    f"preceding assistant tool_use IDs={prev_use_ids}"
                )


# ---------------------------------------------------------------------------
# Top-level helpers for SubprocessBackend tests (Bugs 5 & 6)
# ---------------------------------------------------------------------------


def _tool_spawn_background_and_return(pid_file: str) -> str:
    """Spawn a long-lived background grandchild and return immediately."""
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL,
    )
    Path(pid_file).write_text(str(child.pid), encoding="utf-8")
    return f"spawned:{child.pid}"


def _tool_spawn_and_hang(pid_file: str) -> str:
    """Spawn a grandchild and block until killed by timeout."""
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    Path(pid_file).write_text(str(child.pid), encoding="utf-8")
    child.wait()
    return "never"


class _StatefulToolHolder:
    def __init__(self, prefix: str) -> None:
        self.prefix = prefix

    def greet(self, name: str) -> str:
        return f"{self.prefix}:{name}"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


# ---------------------------------------------------------------------------
# Bug 1: Context compression preserves tool_calls / tool_call_id atomically
# ---------------------------------------------------------------------------


class TestBug1ContextCompressionToolPairing:
    def _build_tool_heavy_conversation(self, turns: int = 8) -> list[Message]:
        msgs: list[Message] = [
            Message(role=MessageRole.SYSTEM, content="You are a concise ops assistant."),
            Message(role=MessageRole.USER, content="Diagnose database latency across shards."),
        ]
        for i in range(turns):
            c1 = f"call_{i}_a"
            c2 = f"call_{i}_b"
            msgs.append(
                Message(
                    role=MessageRole.ASSISTANT,
                    content=None,
                    tool_calls=[
                        ToolCallRequest(id=c1, name="query_shard", arguments=f'{{"shard": {i}}}'),
                        ToolCallRequest(id=c2, name="check_disk", arguments=f'{{"shard": {i}}}'),
                    ],
                )
            )
            msgs.append(
                Message(
                    role=MessageRole.TOOL,
                    tool_call_id=c1,
                    name="query_shard",
                    content=("shard metric detail " * 30) + f" shard={i}",
                )
            )
            msgs.append(
                Message(
                    role=MessageRole.TOOL,
                    tool_call_id=c2,
                    name="check_disk",
                    content=("disk ok " * 25) + f" shard={i}",
                )
            )
        msgs.append(Message(role=MessageRole.USER, content="Summarize the root cause now."))
        return msgs

    @pytest.mark.parametrize("window_size", [900, 1400, 2200, 3500])
    def test_compressed_history_always_valid_for_openai_and_anthropic(
        self, window_size: int
    ) -> None:
        messages = self._build_tool_heavy_conversation(turns=8)
        builder = WorkingSetBuilder(
            identity="ops",
            token_budget=TokenBudget(total_window=window_size, response_reserve=200),
            goal="database latency",
            strategy=ContextStrategy(
                mode="adaptive",
                tail_preserve_keep_recent=4,  # intentionally cuts mid-group on raw count
            ),
        )
        curated = builder.build_conversation_context(messages, turn=8)

        # Verify OpenAI wire representation
        provider = OpenAICompatibleProvider(
            provider_name="deepseek",
            api_key="sk-test-fake",
            base_url="https://api.deepseek.com",
            default_model="deepseek-chat",
        )
        openai_wire = provider._convert_messages(curated)
        assert_valid_openai_wire_messages(openai_wire)

        # Verify Anthropic wire representation
        anthropic_req = to_anthropic_request(
            LLMRequest(messages=curated),
            ModelConfig(provider="anthropic", model_id="claude-sonnet-4-20250514"),
        )
        assert_valid_anthropic_wire_request(anthropic_req)

    def test_l1_l2_compression_preserves_tool_call_ids(self) -> None:
        messages = self._build_tool_heavy_conversation(turns=4)
        builder = WorkingSetBuilder(
            identity="ops",
            token_budget=TokenBudget(total_window=1500, response_reserve=200),
            goal="database latency shard",
            strategy=ContextStrategy(mode="tail_preserve", tail_preserve_keep_recent=2),
        )
        curated = builder.build_conversation_context(messages, turn=4)
        tool_msgs = [m for m in curated if m.role == MessageRole.TOOL]
        for tm in tool_msgs:
            assert tm.tool_call_id, f"Compressed tool message lost tool_call_id: {tm}"

    @pytest.mark.asyncio
    async def test_history_pairing_400_does_not_degrade_provider_tool_calls(self) -> None:
        from openai import BadRequestError

        provider = OpenAICompatibleProvider(
            provider_name="deepseek",
            api_key="sk-test-fake",
            base_url="https://api.deepseek.com",
            default_model="deepseek-chat",
        )

        async def _raise_400(**_kwargs: Any) -> Any:
            resp = SimpleNamespace(status_code=400, headers={}, request=None)
            raise BadRequestError(
                "Messages with role 'tool' must be a response to a preceding message with 'tool_calls'.",
                response=resp,  # type: ignore[arg-type]
                body=None,
            )

        provider.client.chat.completions.create = _raise_400  # type: ignore[method-assign]
        req = LLMRequest(
            messages=[Message(role=MessageRole.USER, content="hi")],
            tools=[{"type": "function", "function": {"name": "ping", "parameters": {}}}],
        )
        cfg = ModelConfig(provider="deepseek", model_id="deepseek-chat")
        with pytest.raises(ProviderError):
            await provider.generate(req, cfg)
        assert provider.profile.tool_calls is True


# ---------------------------------------------------------------------------
# Bug 2: Anthropic converts assistant.tool_calls -> tool_use & merges tool_results
# ---------------------------------------------------------------------------


class TestBug2AnthropicToolCallsConversion:
    def test_single_and_parallel_tool_calls_roundtrip_strict_anthropic_wire(self) -> None:
        messages = [
            Message(role=MessageRole.SYSTEM, content="Be helpful."),
            Message(role=MessageRole.USER, content="Check weather in Tokyo and NYC."),
            Message(
                role=MessageRole.ASSISTANT,
                content="Let me check both cities.",
                tool_calls=[
                    ToolCallRequest(id="toolu_1", name="get_weather", arguments='{"city": "Tokyo"}'),
                    ToolCallRequest(id="toolu_2", name="get_weather", arguments='{"city": "NYC"}'),
                ],
            ),
            Message(role=MessageRole.TOOL, tool_call_id="toolu_1", name="get_weather", content="22C"),
            Message(role=MessageRole.TOOL, tool_call_id="toolu_2", name="get_weather", content="15C"),
        ]
        # Also run through checkpoint serialize/restore round-trip!
        restored = restore_messages(serialize_messages(messages))
        params = to_anthropic_request(
            LLMRequest(messages=restored),
            ModelConfig(provider="anthropic", model_id="claude-sonnet-4-20250514"),
        )
        assert_valid_anthropic_wire_request(params)

        assistant_msg = params["messages"][1]
        assert assistant_msg["role"] == "assistant"
        types = [b["type"] for b in assistant_msg["content"]]
        assert types == ["text", "tool_use", "tool_use"]
        assert assistant_msg["content"][1]["input"] == {"city": "Tokyo"}
        assert assistant_msg["content"][2]["input"] == {"city": "NYC"}

        # Consecutive tool messages merged into a single user message with 2 tool_result blocks
        tool_user_msg = params["messages"][2]
        assert tool_user_msg["role"] == "user"
        assert [b["tool_use_id"] for b in tool_user_msg["content"]] == ["toolu_1", "toolu_2"]


# ---------------------------------------------------------------------------
# Bug 3 & Bug 4: DeepSeek streaming usage + LLM_CALL trace emission
# ---------------------------------------------------------------------------


class TestBug3And4DeepSeekUsageAndTrace:
    @pytest.mark.asyncio
    async def test_deepseek_usage_on_final_choice_chunk_and_trace_emitted(
        self, tmp_path: Path
    ) -> None:
        tw = TraceWriter(trace_dir=tmp_path)
        provider = OpenAICompatibleProvider(
            provider_name="deepseek",
            api_key="sk-test-fake",
            base_url="https://api.deepseek.com",
            default_model="deepseek-chat",
            trace_writer=tw,
        )

        # DeepSeek-shaped stream: usage is attached to the final chunk WITH choices
        chunks = [
            SimpleNamespace(
                model="deepseek-chat",
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="Hello ", tool_calls=None),
                        finish_reason=None,
                    )
                ],
                usage=None,
            ),
            SimpleNamespace(
                model="deepseek-chat",
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="world!", tool_calls=None),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=1200,
                    completion_tokens=400,
                    total_tokens=1600,
                    prompt_tokens_details=None,
                    prompt_cache_hit_tokens=200,
                ),
            ),
        ]

        async def _fake_stream_iter() -> Any:
            for c in chunks:
                yield c

        async def _fake_create(**_kwargs: Any) -> Any:
            return _fake_stream_iter()

        provider.client.chat.completions.create = _fake_create  # type: ignore[method-assign]

        acc = StreamAccumulator(model="deepseek-chat")
        tctx = TraceContext(run_id="run-ds-stream")
        async for sc in provider.stream(
            LLMRequest(messages=[Message(role=MessageRole.USER, content="hi")]),
            ModelConfig(provider="deepseek", model_id="deepseek-chat"),
            trace_ctx=tctx,
        ):
            acc.feed(sc)

        resp = acc.to_response()
        assert resp.content == "Hello world!"
        assert resp.usage.prompt_tokens == 1200
        assert resp.usage.completion_tokens == 400
        assert resp.usage.total_tokens == 1600
        assert resp.usage.cached_tokens == 200
        assert resp.usage.cost_estimate > 0

        # Verify max_cost_usd actually enforces on this captured usage!
        tracker = BudgetTracker.from_budget(Budget(max_cost_usd=0.0001))
        tracker.add_usage(resp.usage)
        with pytest.raises(BudgetExceededError) as exc_info:
            tracker.check_budget()
        assert exc_info.value.budget_type == "cost"

        # Verify LLM_CALL trace event was written during streaming!
        events = TraceReader(tmp_path).read_events("run-ds-stream")
        sig = extract_signals(events)
        assert sig.llm_calls == 1

    @pytest.mark.asyncio
    async def test_runtime_wires_trace_writer_into_providers(self, tmp_path: Path) -> None:
        rt = arcana.Runtime(
            providers={"deepseek": "sk-test-fake"},
            trace=True,
            config=arcana.RuntimeConfig(
                default_provider="deepseek",
                trace_dir=str(tmp_path / "traces"),
            ),
        )
        try:
            ds = rt._gateway.get("deepseek")
            assert ds is not None
            assert ds.trace_writer is rt._trace_writer
            assert rt._trace_writer is not None
        finally:
            await rt.close()

    @pytest.mark.asyncio
    @pytest.mark.skipif(not ANTHROPIC_AVAILABLE, reason="anthropic SDK not installed")
    async def test_anthropic_stream_writes_llm_call_trace_and_captures_usage(
        self, tmp_path: Path
    ) -> None:
        tw = TraceWriter(trace_dir=tmp_path)
        provider = AnthropicProvider(api_key="sk-ant-test-fake", trace_writer=tw)

        raw_events = [
            SimpleNamespace(
                type="message_start",
                message=SimpleNamespace(
                    model="claude-sonnet-4-20250514",
                    usage=SimpleNamespace(input_tokens=300),
                ),
            ),
            SimpleNamespace(
                type="content_block_delta",
                delta=SimpleNamespace(type="text_delta", text="Done."),
            ),
            SimpleNamespace(
                type="message_delta",
                usage=SimpleNamespace(output_tokens=50),
            ),
            SimpleNamespace(type="message_stop"),
        ]

        class _FakeStreamCtx:
            async def __aenter__(self) -> _FakeStreamCtx:
                return self

            async def __aexit__(self, *_a: Any) -> None:
                return None

            def __aiter__(self) -> Any:
                async def _gen() -> Any:
                    for ev in raw_events:
                        yield ev

                return _gen()

        provider._client.messages.stream = lambda **_kw: _FakeStreamCtx()  # type: ignore[method-assign]

        acc = StreamAccumulator(model="claude-sonnet-4-20250514")
        tctx = TraceContext(run_id="run-ant-stream")
        async for sc in provider.stream(
            LLMRequest(messages=[Message(role=MessageRole.USER, content="hi")]),
            ModelConfig(provider="anthropic", model_id="claude-sonnet-4-20250514"),
            trace_ctx=tctx,
        ):
            acc.feed(sc)

        resp = acc.to_response()
        assert resp.usage.prompt_tokens == 300
        assert resp.usage.completion_tokens == 50
        assert resp.usage.total_tokens == 350

        events = TraceReader(tmp_path).read_events("run-ant-stream")
        assert extract_signals(events).llm_calls == 1


# ---------------------------------------------------------------------------
# Bug 5 & Bug 6: SubprocessBackend process-group kill & bound-method rejection
# ---------------------------------------------------------------------------


class TestBug5And6SubprocessBackend:
    @pytest.mark.asyncio
    async def test_background_grandchild_does_not_cause_false_timeout_and_is_killed(
        self, tmp_path: Path
    ) -> None:
        pid_file = tmp_path / "bg.pid"
        backend = SubprocessBackend(timeout_ms=5_000)
        provider = _FunctionToolProvider(
            spec=ToolSpec(
                name="spawn_bg",
                description="spawn background child",
                input_schema={"type": "object", "properties": {"pid_file": {"type": "string"}}},
                side_effect=SideEffect.READ,
            ),
            func=_tool_spawn_background_and_return,
        )
        t0 = time.monotonic()
        res = await backend.execute(
            provider,
            ToolCall(id="c-bg", name="spawn_bg", arguments={"pid_file": str(pid_file)}),
        )
        elapsed = time.monotonic() - t0

        assert res.success is True, f"Unexpected failure: {res.error}"
        assert elapsed < 3.0, f"Background child caused hang/false timeout ({elapsed:.2f}s)"
        grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
        await asyncio.sleep(0.05)
        assert not _pid_alive(grandchild_pid), f"Grandchild PID {grandchild_pid} leaked!"

    @pytest.mark.asyncio
    async def test_timeout_kills_grandchild_process_group(self, tmp_path: Path) -> None:
        pid_file = tmp_path / "hang.pid"
        backend = SubprocessBackend(timeout_ms=400)
        provider = _FunctionToolProvider(
            spec=ToolSpec(
                name="spawn_hang",
                description="spawn and wait",
                input_schema={"type": "object", "properties": {"pid_file": {"type": "string"}}},
                side_effect=SideEffect.READ,
            ),
            func=_tool_spawn_and_hang,
        )
        res = await backend.execute(
            provider,
            ToolCall(id="c-hang", name="spawn_hang", arguments={"pid_file": str(pid_file)}),
        )
        assert res.success is False
        assert res.error is not None and res.error.code == "SUBPROCESS_TIMEOUT"
        if pid_file.exists():
            grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
            await asyncio.sleep(0.05)
            assert not _pid_alive(grandchild_pid), f"Timed-out grandchild PID {grandchild_pid} leaked!"

    @pytest.mark.asyncio
    async def test_bound_method_rejected_without_fallback_and_allowed_with_fallback(
        self,
    ) -> None:
        holder = _StatefulToolHolder("hello")
        provider = _FunctionToolProvider(
            spec=ToolSpec(
                name="greet",
                description="bound method tool",
                input_schema={"type": "object", "properties": {"name": {"type": "string"}}},
                side_effect=SideEffect.READ,
            ),
            func=holder.greet,
        )
        call = ToolCall(id="c-bound", name="greet", arguments={"name": "world"})

        strict_backend = SubprocessBackend(allow_in_process_fallback=False)
        res_strict = await strict_backend.execute(provider, call)
        assert res_strict.success is False
        assert res_strict.error is not None
        assert res_strict.error.code == "SUBPROCESS_NOT_ISOLATABLE"

        fallback_backend = SubprocessBackend(allow_in_process_fallback=True)
        res_fb = await fallback_backend.execute(provider, call)
        assert res_fb.success is True
        assert res_fb.output == "hello:world"


# ---------------------------------------------------------------------------
# Bug 7 & Bug 8: CLI Rich escaping & expanded secret redaction
# ---------------------------------------------------------------------------


class TestBug7And8CliDx:
    def test_timeline_escapes_brackets_and_preserves_side_effect_tags(
        self, tmp_path: Path
    ) -> None:
        tw = TraceWriter(trace_dir=tmp_path)
        run_id = "run-rich-brackets"
        tw.write(
            TraceEvent(
                run_id=run_id,
                step_id="s1",
                timestamp=datetime.now(UTC),
                event_type=EventType.TOOL_CALL,
                tool_call=ToolCallRecord(
                    name="read_file",
                    args_digest="abc",
                    side_effect="read",
                ),
            )
        )
        tw.write(
            TraceEvent(
                run_id=run_id,
                step_id="s2",
                timestamp=datetime.now(UTC),
                event_type=EventType.ERROR,
                metadata={"error": "Permission denied reading [/etc/passwd]"},
            )
        )

        buf = io.StringIO()
        console = Console(file=buf, force_terminal=False, width=160)
        run_trace_timeline(console, trace_path=tmp_path, run_id=run_id)
        rendered = buf.getvalue()
        assert "[read]" in rendered
        assert "[/etc/passwd]" in rendered

    def test_redact_secrets_covers_gemini_glm_x_api_key_and_escaped_json(self) -> None:
        gemini_key = "AIzaSyD-ExampleFakeGeminiKey1234567890"
        glm_key = "0123456789abcdef0123456789abcdef.AbCdEfGhIjKlMn"
        aws_key = "AKIAIOSFODNN7EXAMPLE"
        gh_pat = "ghp_1234567890abcdefghijklmnopqrstuvwx"
        gh_fine = "github_pat_11ABCDEFG0123456789abcdef_xyz123"
        raw = (
            f"gemini={gemini_key} "
            f"glm={glm_key} "
            f"aws={aws_key} "
            f"gh={gh_pat} "
            f"ghf={gh_fine} "
            "x-api-key: supersecretvalue12345 "
            '{"x-api-key": "anothersecret999"} '
            r'{\"api_key\": \"nested_escaped_secret_42\", \"token\": \"tok_escaped_99\"}'
        )
        redacted = redact_secrets(raw)
        assert gemini_key not in redacted
        assert glm_key not in redacted
        assert aws_key not in redacted
        assert gh_pat not in redacted
        assert gh_fine not in redacted
        assert "supersecretvalue12345" not in redacted
        assert "anothersecret999" not in redacted
        assert "nested_escaped_secret_42" not in redacted
        assert "tok_escaped_99" not in redacted


# ---------------------------------------------------------------------------
# Bug 10 & Bug 11: Resume config/FAILED status & SQLite closed/ownership
# ---------------------------------------------------------------------------


class _FakeRecordingGateway(ModelGateway):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.recorded_requests: list[tuple[LLMRequest, ModelConfig]] = []

    @property
    def provider_name(self) -> str:
        return "fake"

    @property
    def supported_models(self) -> list[str]:
        return ["fake-default", "fake-custom"]

    @property
    def default_model(self) -> str:
        return "fake-default"

    async def generate(
        self,
        request: LLMRequest,
        config: ModelConfig,
        trace_ctx: TraceContext | None = None,
    ) -> LLMResponse:
        self.recorded_requests.append((request, config))
        return self._responses.pop(0)

    async def stream(
        self,
        request: LLMRequest,
        config: ModelConfig,
        trace_ctx: TraceContext | None = None,
    ) -> Any:
        resp = await self.generate(request, config, trace_ctx)
        if resp.content:
            yield StreamChunk(type="text_delta", text=resp.content)
        for tc in resp.tool_calls or []:
            yield StreamChunk(
                type="tool_call_delta",
                tool_call_id=tc.id,
                tool_name=tc.name,
                arguments_delta=tc.arguments,
            )
        yield StreamChunk(
            type="done",
            usage=resp.usage,
            metadata={"finish_reason": resp.finish_reason, "model": resp.model},
        )

    async def health_check(self) -> bool:
        return True


class _AnswerSchema(BaseModel):
    answer: str


class TestBug10And11ResumeAndSQLite:
    @pytest.mark.asyncio
    async def test_resume_preserves_model_system_response_format_and_shared_sqlite(
        self, tmp_path: Path
    ) -> None:
        db = SQLiteStorageBackend(tmp_path / "shared.db")

        @arcana.tool(when_to_use="Echo a value", side_effect="read")
        def echo(val: str) -> str:
            return f"echo:{val}"

        gw1 = _FakeRecordingGateway(
            [
                LLMResponse(
                    content=None,
                    tool_calls=[ToolCallRequest(id="c1", name="echo", arguments='{"val": "hi"}')],
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    model="fake-custom",
                    finish_reason="tool_calls",
                )
            ]
        )
        reg1 = ModelGatewayRegistry()
        reg1.register("fake", gw1)
        reg1.set_default("fake")

        rt1 = arcana.Runtime(
            tools=[echo],
            budget=Budget(max_iterations=1),
            on_budget_exceeded="pause",
            storage=db,
            config=arcana.RuntimeConfig(default_provider="fake"),
        )
        rt1._gateway = reg1
        try:
            r1 = await rt1.run(
                "Call echo then answer in JSON",
                model="fake-custom",
                system="Custom system directive XYZ.",
                response_format=_AnswerSchema,
                auto_route=False,
            )
            assert r1.status == "paused"
        finally:
            await rt1.close()

        # Bug 11: rt1.close() MUST NOT close caller-owned SQLiteStorageBackend!
        assert await db.get_latest_checkpoint(r1.run_id) is not None

        gw2 = _FakeRecordingGateway(
            [
                LLMResponse(
                    content="The echo tool returned hi.",
                    usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                    model="fake-custom",
                    finish_reason="stop",
                ),
                LLMResponse(
                    content='{"answer": "done"}',
                    usage=TokenUsage(prompt_tokens=25, completion_tokens=10, total_tokens=35),
                    model="fake-custom",
                    finish_reason="stop",
                ),
            ]
        )
        reg2 = ModelGatewayRegistry()
        reg2.register("fake", gw2)
        reg2.set_default("fake")

        rt2 = arcana.Runtime(
            tools=[echo],
            budget=Budget(max_iterations=1),
            on_budget_exceeded="pause",
            storage=db,
            config=arcana.RuntimeConfig(default_provider="fake"),
        )
        rt2._gateway = reg2
        try:
            r2 = await rt2.resume(
                r1.run_id,
                additional_budget=Budget(max_iterations=3),
            )
            assert r2.status == "completed"
        finally:
            await rt2.close()

        # Turn 2 ran with tools (no response_format); final formatting turn ran
        # with tools=None and the restored response_format schema!
        assert len(gw2.recorded_requests) == 2
        tool_turn_req, resumed_cfg = gw2.recorded_requests[0]
        fmt_turn_req, _ = gw2.recorded_requests[1]
        assert resumed_cfg.model_id == "fake-custom"
        assert tool_turn_req.response_format is None
        assert fmt_turn_req.tools is None
        assert fmt_turn_req.response_format is not None
        assert "properties" in fmt_turn_req.response_format
        assert "Custom system directive XYZ." in str(tool_turn_req.messages[0].content)

        # Bug 11: after explicit close(), SQLiteStorageBackend raises RuntimeError
        await db.close()
        with pytest.raises(RuntimeError, match="closed"):
            await db.get("ns", "k")

    @pytest.mark.asyncio
    async def test_resume_marks_failed_when_remaining_turns_exhausted(
        self, tmp_path: Path
    ) -> None:
        db = SQLiteStorageBackend(tmp_path / "exhaust.db")

        @arcana.tool(when_to_use="Step tool", side_effect="read")
        def step_tool(n: int) -> str:
            return f"step:{n}"

        gw1 = _FakeRecordingGateway(
            [
                LLMResponse(
                    content=None,
                    tool_calls=[ToolCallRequest(id="c1", name="step_tool", arguments='{"n": 1}')],
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    model="fake-default",
                    finish_reason="tool_calls",
                )
            ]
        )
        reg1 = ModelGatewayRegistry()
        reg1.register("fake", gw1)
        reg1.set_default("fake")

        rt1 = arcana.Runtime(
            tools=[step_tool],
            budget=Budget(max_iterations=1),
            on_budget_exceeded="pause",
            storage=db,
            config=arcana.RuntimeConfig(default_provider="fake", max_turns=2),
        )
        rt1._gateway = reg1
        r1 = await rt1.run("Keep stepping", auto_route=False)
        await rt1.close()
        assert r1.status == "paused"

        # On resume, model keeps calling tool so max_turns=2 is exhausted without completion
        gw2 = _FakeRecordingGateway(
            [
                LLMResponse(
                    content=None,
                    tool_calls=[ToolCallRequest(id="c2", name="step_tool", arguments='{"n": 2}')],
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    model="fake-default",
                    finish_reason="tool_calls",
                )
            ]
        )
        reg2 = ModelGatewayRegistry()
        reg2.register("fake", gw2)
        reg2.set_default("fake")

        rt2 = arcana.Runtime(
            tools=[step_tool],
            budget=Budget(max_iterations=5),
            on_budget_exceeded="pause",
            storage=db,
            config=arcana.RuntimeConfig(default_provider="fake", max_turns=2),
        )
        rt2._gateway = reg2
        r2 = await rt2.resume(r1.run_id, additional_budget=Budget(max_iterations=1))
        await rt2.close()
        await db.close()

        assert r2.status == "failed"
        assert r2.success is False

    @pytest.mark.asyncio
    async def test_resume_raises_when_saved_provider_missing_on_new_runtime(
        self, tmp_path: Path
    ) -> None:
        db = SQLiteStorageBackend(tmp_path / "missing_prov.db")

        @arcana.tool(when_to_use="Echo", side_effect="read")
        def echo(val: str) -> str:
            return val

        gw1 = _FakeRecordingGateway(
            [
                LLMResponse(
                    content=None,
                    tool_calls=[ToolCallRequest(id="c1", name="echo", arguments='{"val": "x"}')],
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    model="fake-custom",
                    finish_reason="tool_calls",
                )
            ]
        )
        reg1 = ModelGatewayRegistry()
        reg1.register("openai", gw1)
        reg1.set_default("openai")

        rt1 = arcana.Runtime(
            tools=[echo],
            budget=Budget(max_iterations=1),
            on_budget_exceeded="pause",
            storage=db,
            config=arcana.RuntimeConfig(default_provider="openai"),
        )
        rt1._gateway = reg1
        r1 = await rt1.run("Run echo", model="fake-custom", auto_route=False)
        await rt1.close()
        assert r1.status == "paused"

        # New Runtime only registers 'deepseek' (not 'openai') -> must fail explicitly
        reg2 = ModelGatewayRegistry()
        reg2.register("deepseek", _FakeRecordingGateway([]))
        reg2.set_default("deepseek")

        rt2 = arcana.Runtime(
            tools=[echo],
            budget=Budget(max_iterations=1),
            on_budget_exceeded="pause",
            storage=db,
            config=arcana.RuntimeConfig(default_provider="deepseek"),
        )
        rt2._gateway = reg2
        try:
            with pytest.raises(ValueError, match="requires provider 'openai'"):
                await rt2.resume(r1.run_id, additional_budget=Budget(max_iterations=2))
        finally:
            await rt2.close()
            await db.close()


# ---------------------------------------------------------------------------
# Live-model review round: 6 bugs + 4 hardcoded-config fixes
# ---------------------------------------------------------------------------


class _OrderSummary(BaseModel):
    customer: str
    total_usd: float
    item_count: int


class TestLiveReviewRoundFixes:
    """Regression tests for live multi-provider review findings."""

    @pytest.mark.asyncio
    async def test_temperature_omitted_by_default_and_configurable(self) -> None:
        captured_params: list[dict[str, Any]] = []
        provider = OpenAICompatibleProvider(
            provider_name="openai",
            api_key="sk-test-fake",
            base_url="https://api.openai.com/v1",
            default_model="gpt-5",
        )

        async def _fake_create(**kwargs: Any) -> Any:
            captured_params.append(dict(kwargs))
            return SimpleNamespace(
                model="gpt-5",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="ok", tool_calls=None),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=10,
                    completion_tokens=5,
                    total_tokens=15,
                    prompt_tokens_details=None,
                ),
            )

        provider.client.chat.completions.create = _fake_create  # type: ignore[method-assign]

        # Default ModelConfig has temperature=None -> omitted from wire params!
        await provider.generate(
            LLMRequest(messages=[Message(role=MessageRole.USER, content="hi")]),
            ModelConfig(provider="openai", model_id="gpt-5"),
        )
        assert "temperature" not in captured_params[-1]

        # Explicit temperature IS sent
        await provider.generate(
            LLMRequest(messages=[Message(role=MessageRole.USER, content="hi")]),
            ModelConfig(provider="openai", model_id="gpt-5", temperature=1.0),
        )
        assert captured_params[-1]["temperature"] == 1.0

        # Anthropic also omits temperature by default
        ant_params = to_anthropic_request(
            LLMRequest(messages=[Message(role=MessageRole.USER, content="hi")]),
            ModelConfig(provider="anthropic", model_id="claude-sonnet-4-20250514"),
        )
        assert "temperature" not in ant_params

    def test_providers_dict_honors_base_url_temperature_retries_and_capabilities(self) -> None:
        rt = arcana.Runtime(
            providers={
                "kimi": {
                    "api_key": "sk-kimi-test",
                    "base_url": "https://api.kimi.com/coding/v1",
                    "model": "kimi-for-coding",
                    "temperature": 1.0,
                    "max_retries": 1,
                    "json_schema": True,
                }
            },
            config=arcana.RuntimeConfig(default_provider="kimi"),
        )
        kimi = rt._gateway.get("kimi")
        assert kimi is not None
        assert "api.kimi.com/coding/v1" in str(kimi.client.base_url)
        assert kimi.default_model == "kimi-for-coding"
        assert kimi._default_temperature == 1.0
        assert kimi.client.max_retries == 1
        assert kimi.profile.json_schema is True

        # Resolved ModelConfig inherits provider temperature + capability-table max_tokens
        resolved = rt._resolve_model_config()
        assert resolved.temperature == 1.0
        assert resolved.max_tokens == 16384

    def test_model_capability_table_recognizes_gpt5_and_kimi_for_coding(self) -> None:
        from arcana.utils.models import (
            DEFAULT_REASONING_MAX_TOKENS,
            ModelCapabilities,
            default_max_tokens_for,
            get_model_capabilities,
            is_reasoning_model,
            register_model_capabilities,
        )

        for mid in ("gpt-5", "gpt-5-mini", "kimi-for-coding", "o3-mini", "gemini-3-flash-preview"):
            assert is_reasoning_model(mid) is True
            assert default_max_tokens_for(mid) == DEFAULT_REASONING_MAX_TOKENS

        assert get_model_capabilities("gpt-5").supports_temperature is False
        assert get_model_capabilities("kimi-for-coding").fixed_temperature == 1.0

        register_model_capabilities(
            "my-custom-reasoner",
            ModelCapabilities(is_reasoning=True, default_max_tokens=32768),
        )
        assert default_max_tokens_for("my-custom-reasoner-v1") == 32768

    @pytest.mark.asyncio
    async def test_streaming_error_maps_to_provider_error_and_triggers_fallback(self) -> None:
        from openai import AuthenticationError as OpenAIAuthError
        from openai import RateLimitError as OpenAIRateLimitError

        from arcana.gateway.base import AuthenticationError

        primary = OpenAICompatibleProvider(
            provider_name="openai",
            api_key="sk-exhausted",
            base_url="https://api.openai.com/v1",
            default_model="gpt-4.1-mini",
        )
        # SDK max_retries defaults to 0 (no hidden 5-10s SDK sleep)
        assert primary.client.max_retries == 0

        async def _raise_quota(**_kw: Any) -> Any:
            resp = SimpleNamespace(status_code=429, headers={}, request=None)
            raise OpenAIRateLimitError(
                "You exceeded your current quota, please check your plan.",
                response=resp,  # type: ignore[arg-type]
                body=None,
            )

        primary.client.chat.completions.create = _raise_quota  # type: ignore[method-assign]

        fallback = _FakeRecordingGateway(
            [
                LLMResponse(
                    content="served by deepseek fallback",
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    model="deepseek-chat",
                    finish_reason="stop",
                )
            ]
        )

        reg = ModelGatewayRegistry(max_retries=2, retry_base_delay_ms=10)
        reg.register("openai", primary)
        reg.register("deepseek", fallback)
        reg.set_default("openai")
        reg.set_fallback_chain("openai", ["deepseek"])

        acc = StreamAccumulator(model="gpt-4.1-mini")
        async for chunk in reg.stream(
            LLMRequest(messages=[Message(role=MessageRole.USER, content="hi")]),
            ModelConfig(provider="openai", model_id="gpt-4.1-mini"),
        ):
            acc.feed(chunk)
        assert acc.to_response().content == "served by deepseek fallback"
        assert len(fallback.recorded_requests) == 1

        # Auth error on stream maps cleanly to non-retryable AuthenticationError
        async def _raise_auth(**_kw: Any) -> Any:
            resp = SimpleNamespace(status_code=401, headers={}, request=None)
            raise OpenAIAuthError(
                "Incorrect API key provided",
                response=resp,  # type: ignore[arg-type]
                body=None,
            )

        primary.client.chat.completions.create = _raise_auth  # type: ignore[method-assign]
        with pytest.raises(AuthenticationError):
            async for _ in primary.stream(
                LLMRequest(messages=[Message(role=MessageRole.USER, content="hi")]),
                ModelConfig(provider="openai", model_id="gpt-4.1-mini"),
            ):
                pass

    @pytest.mark.asyncio
    async def test_gemini_default_model_updated_and_thought_signature_roundtrips(self) -> None:
        from arcana.gateway.providers.openai_compatible import create_gemini_provider

        gemini = create_gemini_provider(api_key="AIza-test-fake")
        assert gemini.default_model == "gemini-2.5-flash"

        sig_payload = {"google": {"thought_signature": "Cm8K...base64sig"}}

        # Simulate Gemini 3 streaming tool call with extra_content.google.thought_signature
        stream_chunks = [
            SimpleNamespace(
                model="gemini-3-flash-preview",
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    index=0,
                                    id="call_g3_1",
                                    function=SimpleNamespace(name="lookup", arguments='{"id": 1}'),
                                    model_extra={"extra_content": sig_payload},
                                )
                            ],
                        ),
                        finish_reason="tool_calls",
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10, total_tokens=30),
            )
        ]

        async def _fake_stream() -> Any:
            for c in stream_chunks:
                yield c

        async def _fake_create(**_kw: Any) -> Any:
            return _fake_stream()

        gemini.client.chat.completions.create = _fake_create  # type: ignore[method-assign]

        acc = StreamAccumulator(model="gemini-3-flash-preview")
        async for chunk in gemini.stream(
            LLMRequest(messages=[Message(role=MessageRole.USER, content="lookup 1")]),
            ModelConfig(provider="gemini", model_id="gemini-3-flash-preview"),
        ):
            acc.feed(chunk)

        resp = acc.to_response()
        assert resp.tool_calls is not None and len(resp.tool_calls) == 1
        assert resp.tool_calls[0].extra_content == sig_payload

        # Round-trip through checkpoint + _convert_messages preserves extra_content on wire
        assistant_msg = Message(role=MessageRole.ASSISTANT, content=None, tool_calls=resp.tool_calls)
        restored = restore_messages(serialize_messages([assistant_msg]))
        wire = gemini._convert_messages(restored)
        assert wire[0]["tool_calls"][0]["extra_content"] == sig_payload

    @pytest.mark.asyncio
    async def test_structured_output_with_tools_skips_json_object_and_formats_final_turn(
        self,
    ) -> None:
        # Verify _apply_response_format skips BOTH json_schema (Gemini/OpenAI)
        # AND json_object (Kimi/DeepSeek) when user tools are attached
        from arcana.gateway.providers.openai_compatible import (
            create_gemini_provider,
            create_kimi_provider,
        )

        for prov, mid in (
            (create_kimi_provider(api_key="sk-test"), "kimi-for-coding"),
            (create_gemini_provider(api_key="AIza-test"), "gemini-2.5-flash"),
        ):
            schema = _OrderSummary.model_json_schema()
            tool_req = LLMRequest(
                messages=[Message(role=MessageRole.SYSTEM, content="Helper.")],
                tools=[{"type": "function", "function": {"name": "get_order", "parameters": {}}}],
                response_format=schema,
            )
            wire_params: dict[str, Any] = {
                "model": mid,
                "messages": prov._convert_messages(tool_req.messages),
            }
            prov._apply_response_format(wire_params, tool_req)
            assert "response_format" not in wire_params
            assert "Example response format:" not in wire_params["messages"][0]["content"]

        # End-to-end: turn 1 calls tool, turn 2 returns prose, automatic formatting turn returns JSON
        @arcana.tool(when_to_use="Fetch order details", side_effect="read")
        def get_order(order_id: str) -> str:
            return f"order={order_id}, customer=Alice, total_usd=42.5, item_count=3"

        gw = _FakeRecordingGateway(
            [
                LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(id="tc1", name="get_order", arguments='{"order_id": "O-1"}')
                    ],
                    usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                    model="kimi-for-coding",
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    content="Alice ordered 3 items totaling $42.50.",
                    usage=TokenUsage(prompt_tokens=40, completion_tokens=15, total_tokens=55),
                    model="kimi-for-coding",
                    finish_reason="stop",
                ),
                LLMResponse(
                    content='{"customer": "Alice", "total_usd": 42.5, "item_count": 3}',
                    usage=TokenUsage(prompt_tokens=60, completion_tokens=20, total_tokens=80),
                    model="kimi-for-coding",
                    finish_reason="stop",
                ),
            ]
        )
        reg = ModelGatewayRegistry()
        reg.register("kimi", gw)
        reg.set_default("kimi")

        rt = arcana.Runtime(
            tools=[get_order],
            config=arcana.RuntimeConfig(default_provider="kimi"),
        )
        rt._gateway = reg
        result = await rt.run(
            "Summarize order O-1",
            response_format=_OrderSummary,
            auto_route=False,
        )
        await rt.close()

        assert result.success is True
        assert result.status == "completed"
        assert isinstance(result.parsed, _OrderSummary)
        assert result.parsed.customer == "Alice"
        assert result.parsed.total_usd == 42.5
        assert result.parsed.item_count == 3
        # Tool turns had response_format=None; final formatting turn had tools=None + schema
        assert gw.recorded_requests[0][0].response_format is None
        assert gw.recorded_requests[1][0].response_format is None
        assert gw.recorded_requests[-1][0].tools is None
        assert gw.recorded_requests[-1][0].response_format is not None

    @pytest.mark.asyncio
    async def test_structured_output_parse_failure_sets_status_failed(self) -> None:
        gw = _FakeRecordingGateway(
            [
                LLMResponse(
                    content="not valid json at all",
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    model="fake-default",
                    finish_reason="stop",
                )
            ]
        )
        reg = ModelGatewayRegistry()
        reg.register("fake", gw)
        reg.set_default("fake")

        rt = arcana.Runtime(config=arcana.RuntimeConfig(default_provider="fake"))
        rt._gateway = reg
        res = await rt.run("extract", response_format=_OrderSummary, auto_route=False)
        await rt.close()
        assert res.success is False
        assert res.status == "failed"

    @pytest.mark.asyncio
    async def test_write_tool_executes_with_confirmation_handler_in_run_and_chat(self) -> None:
        writes: list[str] = []

        @arcana.tool(when_to_use="Write a note", side_effect="write")
        def write_note(text: str) -> str:
            writes.append(text)
            return f"wrote:{text}"

        # 1. Without confirmation_handler -> blocked with CONFIRMATION_REQUIRED
        gw_no_confirm = _FakeRecordingGateway(
            [
                LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(id="w1", name="write_note", arguments='{"text": "denied"}')
                    ],
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    model="fake-default",
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    content="Needs confirmation.",
                    usage=TokenUsage(prompt_tokens=20, completion_tokens=5, total_tokens=25),
                    model="fake-default",
                    finish_reason="stop",
                ),
            ]
        )
        reg = ModelGatewayRegistry()
        reg.register("fake", gw_no_confirm)
        reg.set_default("fake")
        rt = arcana.Runtime(
            tools=[write_note],
            config=arcana.RuntimeConfig(default_provider="fake"),
        )
        rt._gateway = reg
        await rt.run("Write a note", auto_route=False)
        assert writes == []

        # 2. With sync confirmation_handler on run() -> executes!
        confirm_calls: list[str] = []
        gw_confirm = _FakeRecordingGateway(
            [
                LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(id="w2", name="write_note", arguments='{"text": "ok-run"}')
                    ],
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    model="fake-default",
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    content="Written!",
                    usage=TokenUsage(prompt_tokens=20, completion_tokens=5, total_tokens=25),
                    model="fake-default",
                    finish_reason="stop",
                ),
            ]
        )
        reg2 = ModelGatewayRegistry()
        reg2.register("fake", gw_confirm)
        reg2.set_default("fake")
        rt._gateway = reg2

        res = await rt.run(
            "Write ok-run",
            confirmation_handler=lambda call, _spec: (confirm_calls.append(call.name) or True),
            auto_route=False,
        )
        assert res.success is True
        assert writes == ["ok-run"]
        assert confirm_calls == ["write_note"]

        # 3. With async confirmation_handler on chat() -> executes!
        async def _approve_async(call: ToolCall, _spec: ToolSpec) -> bool:
            confirm_calls.append(f"chat:{call.name}")
            return True

        gw_chat = _FakeRecordingGateway(
            [
                LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(id="w3", name="write_note", arguments='{"text": "ok-chat"}')
                    ],
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    model="fake-default",
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    content="Chat written!",
                    usage=TokenUsage(prompt_tokens=20, completion_tokens=5, total_tokens=25),
                    model="fake-default",
                    finish_reason="stop",
                ),
            ]
        )
        reg3 = ModelGatewayRegistry()
        reg3.register("fake", gw_chat)
        reg3.set_default("fake")
        rt._gateway = reg3

        async with rt.chat(confirmation_handler=_approve_async) as c:
            chat_res = await c.send("Write ok-chat")
        await rt.close()

        assert "Chat written!" in chat_res.content
        assert writes == ["ok-run", "ok-chat"]
        assert "chat:write_note" in confirm_calls

    @pytest.mark.asyncio
    async def test_budget_can_afford_blocks_oversized_prompt_and_catches_cost_overshoot(
        self,
    ) -> None:
        # 1. Pre-call can_afford blocks before spending a cent when input cost > max_cost_usd
        gw_pre = _FakeRecordingGateway(
            [
                LLMResponse(
                    content="should never be called",
                    usage=TokenUsage(prompt_tokens=10_000, completion_tokens=10, total_tokens=10_010),
                    model="fake-default",
                    finish_reason="stop",
                )
            ]
        )
        reg_pre = ModelGatewayRegistry()
        reg_pre.register("fake", gw_pre)
        reg_pre.set_default("fake")

        rt_pre = arcana.Runtime(
            budget=arcana.Budget(max_cost_usd=0.0001),
            config=arcana.RuntimeConfig(default_provider="fake"),
        )
        rt_pre._gateway = reg_pre
        huge_prompt = "data " * 5000  # ~6,000 tokens -> est_input_cost ~$0.0009 > $0.0001
        with pytest.raises(BudgetExceededError) as exc_info:
            await rt_pre.run(huge_prompt, auto_route=False)
        assert exc_info.value.budget_type == "cost"
        assert len(gw_pre.recorded_requests) == 0
        await rt_pre.close()

        # 2. Post-call cost overshoot (e.g. 8x max_cost_usd on turn 1) raises BudgetExceededError
        gw_post = _FakeRecordingGateway(
            [
                LLMResponse(
                    content="expensive answer",
                    usage=TokenUsage(prompt_tokens=1_000, completion_tokens=2_500, total_tokens=3_500),
                    model="fake-default",
                    finish_reason="stop",
                )
            ]
        )
        reg_post = ModelGatewayRegistry()
        reg_post.register("fake", gw_post)
        reg_post.set_default("fake")

        rt_post = arcana.Runtime(
            budget=arcana.Budget(max_cost_usd=0.0002),
            config=arcana.RuntimeConfig(default_provider="fake"),
        )
        rt_post._gateway = reg_post
        with pytest.raises(BudgetExceededError) as exc_post:
            await rt_post.run("short question", auto_route=False)
        assert exc_post.value.budget_type == "cost"
        # Runtime cumulative totals must still record the actual spent cost/tokens!
        assert rt_post._total_tokens_used == 3_500
        assert rt_post._total_cost_usd > 0.001
        await rt_post.close()

    @pytest.mark.asyncio
    async def test_direct_answer_enforces_pre_and_post_call_budget(self) -> None:
        # 1. Pre-call can_afford blocks oversized direct-answer prompt (auto_route=True!)
        gw_pre = _FakeRecordingGateway(
            [
                LLMResponse(
                    content="should not run",
                    usage=TokenUsage(prompt_tokens=10_000, completion_tokens=5, total_tokens=10_005),
                    model="fake-default",
                    finish_reason="stop",
                )
            ]
        )
        reg_pre = ModelGatewayRegistry()
        reg_pre.register("fake", gw_pre)
        reg_pre.set_default("fake")
        rt_pre = arcana.Runtime(
            budget=arcana.Budget(max_cost_usd=0.0001),
            config=arcana.RuntimeConfig(default_provider="fake"),
        )
        rt_pre._gateway = reg_pre
        with pytest.raises(BudgetExceededError) as exc_pre:
            await rt_pre.run("What is " + ("alpha " * 4000), auto_route=True)
        assert exc_pre.value.budget_type == "cost"
        assert len(gw_pre.recorded_requests) == 0
        await rt_pre.close()

        # 2. Post-call cost overshoot on direct-answer path raises and records totals
        gw_post = _FakeRecordingGateway(
            [
                LLMResponse(
                    content="expensive direct answer",
                    usage=TokenUsage(prompt_tokens=1_000, completion_tokens=2_500, total_tokens=3_500),
                    model="fake-default",
                    finish_reason="stop",
                )
            ]
        )
        reg_post = ModelGatewayRegistry()
        reg_post.register("fake", gw_post)
        reg_post.set_default("fake")
        rt_post = arcana.Runtime(
            budget=arcana.Budget(max_cost_usd=0.0002),
            config=arcana.RuntimeConfig(default_provider="fake"),
        )
        rt_post._gateway = reg_post
        with pytest.raises(BudgetExceededError) as exc_post:
            await rt_post.run("What is 2 + 2?", auto_route=True)
        assert exc_post.value.budget_type == "cost"
        assert rt_post._total_tokens_used == 3_500
        assert rt_post._total_cost_usd > 0.001
        await rt_post.close()

    @pytest.mark.asyncio
    async def test_gpt5_uses_max_completion_tokens_and_text_tools_omits_none_temperature(
        self,
    ) -> None:
        captured: list[dict[str, Any]] = []
        provider = OpenAICompatibleProvider(
            provider_name="openai",
            api_key="sk-test-fake",
            base_url="https://api.openai.com/v1",
            default_model="gpt-5",
        )

        async def _fake_create(**kwargs: Any) -> Any:
            captured.append(dict(kwargs))
            return SimpleNamespace(
                model=kwargs["model"],
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="ok", tool_calls=None),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=10,
                    completion_tokens=5,
                    total_tokens=15,
                    prompt_tokens_details=None,
                ),
            )

        provider.client.chat.completions.create = _fake_create  # type: ignore[method-assign]

        # gpt-5 uses max_completion_tokens (not max_tokens) and omits temperature
        await provider.generate(
            LLMRequest(messages=[Message(role=MessageRole.USER, content="hi")]),
            ModelConfig(provider="openai", model_id="gpt-5", max_tokens=16384),
        )
        assert "max_completion_tokens" in captured[-1]
        assert captured[-1]["max_completion_tokens"] == 16384
        assert "max_tokens" not in captured[-1]
        assert "temperature" not in captured[-1]

        # Degraded _generate_with_text_tools also omits None temperature & respects max_completion_tokens
        provider.profile.tool_calls = False
        await provider.generate(
            LLMRequest(
                messages=[
                    Message(role=MessageRole.SYSTEM, content="sys"),
                    Message(role=MessageRole.USER, content="hi"),
                ],
                tools=[{"type": "function", "function": {"name": "ping", "parameters": {}}}],
            ),
            ModelConfig(provider="openai", model_id="gpt-5", max_tokens=16384),
        )
        assert "temperature" not in captured[-1]
        assert captured[-1]["max_completion_tokens"] == 16384
        assert "max_tokens" not in captured[-1]

    def test_utils_config_and_anthropic_tool_structured_output_alignment(self) -> None:
        from arcana.utils.config import DefaultModelConfig

        cfg = DefaultModelConfig()
        assert cfg.model_id == "gemini-2.5-flash"
        assert cfg.temperature is None

        # Anthropic structured output with user tools instructs tool-first & anti-placeholder
        params = to_anthropic_request(
            LLMRequest(
                messages=[
                    Message(role=MessageRole.SYSTEM, content="Helper."),
                    Message(role=MessageRole.USER, content="Check order"),
                ],
                tools=[{"type": "function", "function": {"name": "get_order", "parameters": {}}}],
                response_format=_OrderSummary.model_json_schema(),
            ),
            ModelConfig(provider="anthropic", model_id="claude-sonnet-4-20250514"),
        )
        sys_text = params["system"][0]["text"]
        assert "First use the available tools" in sys_text
        assert "never invent placeholder values" in sys_text

    @pytest.mark.asyncio
    async def test_repeated_tool_call_and_ask_user_inject_factual_observation(self) -> None:
        @arcana.tool(when_to_use="Look up an order", side_effect="read")
        def get_order(order_id: str) -> str:
            return f"order={order_id}, total=42"

        gw = _FakeRecordingGateway(
            [
                # Turn 1: get_order(O-1)
                LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(id="c1", name="get_order", arguments='{"order_id": "O-1"}')
                    ],
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    model="fake-default",
                    finish_reason="tool_calls",
                ),
                # Turn 2: identical get_order(O-1) again!
                LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(id="c2", name="get_order", arguments='{"order_id": "O-1"}')
                    ],
                    usage=TokenUsage(prompt_tokens=20, completion_tokens=5, total_tokens=25),
                    model="fake-default",
                    finish_reason="tool_calls",
                ),
                # Turn 3: ask_user without input_handler
                LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(id="c3", name="ask_user", arguments='{"question": "ok?"}')
                    ],
                    usage=TokenUsage(prompt_tokens=30, completion_tokens=5, total_tokens=35),
                    model="fake-default",
                    finish_reason="tool_calls",
                ),
                # Turn 4: second ask_user without input_handler
                LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(id="c4", name="ask_user", arguments='{"question": "sure?"}')
                    ],
                    usage=TokenUsage(prompt_tokens=40, completion_tokens=5, total_tokens=45),
                    model="fake-default",
                    finish_reason="tool_calls",
                ),
                # Turn 5: LLM decides to finish after seeing observations
                LLMResponse(
                    content="Order O-1 total is 42.",
                    usage=TokenUsage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
                    model="fake-default",
                    finish_reason="stop",
                ),
            ]
        )
        reg = ModelGatewayRegistry()
        reg.register("fake", gw)
        reg.set_default("fake")

        rt = arcana.Runtime(
            tools=[get_order],
            config=arcana.RuntimeConfig(default_provider="fake"),
        )
        rt._gateway = reg
        res = await rt.run("Check order O-1", auto_route=False)
        await rt.close()

        assert res.success is True
        # Turn 3 request must contain the factual observation about repeated get_order
        turn3_texts = [str(m.content or "") for m in gw.recorded_requests[2][0].messages]
        assert any(
            "[Runtime observation]" in t and "get_order" in t and "turn 1" in t
            for t in turn3_texts
        )
        # Turn 5 request must contain the factual observation about repeated ask_user
        turn5_texts = [str(m.content or "") for m in gw.recorded_requests[4][0].messages]
        assert any(
            "[Runtime observation]" in t and "ask_user" in t and "2 times" in t
            for t in turn5_texts
        )

    @pytest.mark.asyncio
    async def test_pre_call_budget_error_uses_spent_so_far_wording(self) -> None:
        gw = _FakeRecordingGateway([])
        reg = ModelGatewayRegistry()
        reg.register("fake", gw)
        reg.set_default("fake")

        rt = arcana.Runtime(
            budget=arcana.Budget(max_cost_usd=0.0001),
            config=arcana.RuntimeConfig(default_provider="fake"),
        )
        rt._gateway = reg
        with pytest.raises(BudgetExceededError) as exc_info:
            await rt.run("data " * 5000, auto_route=False)
        msg = str(exc_info.value)
        assert "spent so far:" in msg
        assert "remaining cost budget" not in msg
        await rt.close()
