"""Regression tests for provider round-trip bugs found in live testing.

1. Gemini 3 ``extra_content.google.thought_signature`` must survive the
   conversation loop's re-assembly of the assistant tool_call message and be
   echoed back on the wire; otherwise Gemini rejects the next turn (HTTP 400
   "Function call is missing a thought_signature").
2. Anthropic reports prompt-cache traffic outside ``input_tokens``. Streaming
   usage must include ``cache_read_input_tokens`` /
   ``cache_creation_input_tokens`` so budgets and costs are not under-counted.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from arcana.contracts.llm import (
    LLMRequest,
    Message,
    MessageRole,
    ModelConfig,
    ToolCallRequest,
)
from arcana.contracts.tool import ToolResult
from arcana.contracts.turn import TurnFacts
from arcana.gateway.providers.anthropic import ANTHROPIC_AVAILABLE, AnthropicProvider
from arcana.gateway.providers.openai_compatible import OpenAICompatibleProvider
from arcana.runtime._conversation_checkpoint import restore_messages, serialize_messages
from arcana.runtime.conversation import ConversationAgent
from arcana.runtime.stream_accumulator import StreamAccumulator

_SIG = {"google": {"thought_signature": "EqQBCqEBAVjVB3vCL-test-signature"}}


def _make_agent() -> ConversationAgent:
    gateway = MagicMock()
    gateway.default_provider = "gemini"
    gateway.get = MagicMock(return_value=None)
    return ConversationAgent(
        gateway=gateway,
        model_config=ModelConfig(provider="gemini", model_id="gemini-2.5-flash"),
        max_turns=1,
    )


class TestGeminiThoughtSignatureRoundTrip:
    def _messages_after_tool_turn(self) -> list[Message]:
        agent = _make_agent()
        facts = TurnFacts(
            assistant_text=None,
            tool_calls=[
                ToolCallRequest(
                    id="call_1",
                    name="c2f",
                    arguments='{"c": 37.5}',
                    extra_content=_SIG,
                )
            ],
        )
        results = [
            ToolResult(tool_call_id="call_1", name="c2f", success=True, output="99.5")
        ]
        return agent._add_tool_messages(
            [Message(role=MessageRole.USER, content="convert")], facts, results
        )

    def test_add_tool_messages_preserves_extra_content(self) -> None:
        messages = self._messages_after_tool_turn()
        assistant = messages[1]
        assert assistant.tool_calls is not None
        assert assistant.tool_calls[0].extra_content == _SIG

    def test_extra_content_is_echoed_on_openai_wire(self) -> None:
        messages = self._messages_after_tool_turn()
        provider = OpenAICompatibleProvider(
            provider_name="gemini", api_key="test", base_url="http://localhost"
        )
        wire = provider._convert_messages(messages)
        assistant_wire = next(m for m in wire if m.get("tool_calls"))
        assert assistant_wire["tool_calls"][0]["extra_content"] == _SIG

    def test_extra_content_survives_checkpoint_roundtrip(self) -> None:
        messages = self._messages_after_tool_turn()
        restored = restore_messages(serialize_messages(messages))
        assert restored[1].tool_calls is not None
        assert restored[1].tool_calls[0].extra_content == _SIG

    def test_streamed_extra_content_reaches_turn_facts(self) -> None:
        """Gemini streams tool_call deltas with ``index=None``; the signature
        arrives on the same delta as the id and must be kept."""
        from arcana.contracts.llm import StreamChunk

        acc = StreamAccumulator(model="gemini-2.5-flash")
        acc.feed(
            StreamChunk(
                type="tool_call_delta",
                tool_call_id="call_1",
                tool_name="c2f",
                arguments_delta='{"c": 37.5}',
                extra_content=_SIG,
            )
        )
        resp = acc.to_response()
        agent = _make_agent()
        facts = agent._parse_turn(resp)
        assert facts.tool_calls[0].extra_content == _SIG


def _fake_anthropic_stream(provider: AnthropicProvider, events: list[Any]) -> None:
    class _Ctx:
        async def __aenter__(self) -> _Ctx:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        def __aiter__(self) -> Any:
            async def _gen() -> Any:
                for ev in events:
                    yield ev

            return _gen()

    provider._client.messages.stream = lambda **_kw: _Ctx()  # type: ignore[method-assign]


async def _collect_usage(provider: AnthropicProvider) -> Any:
    acc = StreamAccumulator(model="m")
    async for chunk in provider.stream(
        LLMRequest(messages=[Message(role=MessageRole.USER, content="hi")]),
        ModelConfig(provider="anthropic", model_id="m"),
    ):
        acc.feed(chunk)
    return acc.to_response().usage


@pytest.mark.skipif(not ANTHROPIC_AVAILABLE, reason="anthropic SDK not installed")
class TestAnthropicStreamingCacheUsage:
    @pytest.mark.asyncio
    async def test_cache_tokens_from_message_start_are_counted(self) -> None:
        """Anthropic API shape: input + cache counts on message_start,
        output on message_delta."""
        provider = AnthropicProvider(api_key="sk-ant-test")
        _fake_anthropic_stream(
            provider,
            [
                SimpleNamespace(
                    type="message_start",
                    message=SimpleNamespace(
                        model="m",
                        usage=SimpleNamespace(
                            input_tokens=10,
                            cache_creation_input_tokens=50,
                            cache_read_input_tokens=300,
                        ),
                    ),
                ),
                SimpleNamespace(
                    type="content_block_delta",
                    delta=SimpleNamespace(type="text_delta", text="ok"),
                ),
                SimpleNamespace(type="message_delta", usage=SimpleNamespace(output_tokens=7)),
                SimpleNamespace(type="message_stop"),
            ],
        )
        usage = await _collect_usage(provider)
        assert usage.prompt_tokens == 360
        assert usage.completion_tokens == 7
        assert usage.total_tokens == 367
        assert usage.cache_read_input_tokens == 300
        assert usage.cache_creation_input_tokens == 50

    @pytest.mark.asyncio
    async def test_cumulative_repeat_on_message_delta_is_not_double_counted(
        self,
    ) -> None:
        """Kimi-style shape observed live: message_delta repeats the cache
        counts cumulatively (with input_tokens=0)."""
        provider = AnthropicProvider(api_key="sk-ant-test")
        _fake_anthropic_stream(
            provider,
            [
                SimpleNamespace(
                    type="message_start",
                    message=SimpleNamespace(
                        model="m",
                        usage=SimpleNamespace(
                            input_tokens=0,
                            cache_creation_input_tokens=0,
                            cache_read_input_tokens=303,
                        ),
                    ),
                ),
                SimpleNamespace(
                    type="message_delta",
                    usage=SimpleNamespace(
                        input_tokens=0,
                        cache_creation_input_tokens=0,
                        cache_read_input_tokens=303,
                        output_tokens=39,
                    ),
                ),
                SimpleNamespace(type="message_stop"),
            ],
        )
        usage = await _collect_usage(provider)
        assert usage.prompt_tokens == 303
        assert usage.completion_tokens == 39
        assert usage.total_tokens == 342
        assert usage.cache_read_input_tokens == 303


# ---------------------------------------------------------------------------
# 3. ToolExecutionError(retryable=True) must reach the gateway retry loop.
#    _FunctionToolProvider previously swallowed every exception as UNEXPECTED,
#    so the documented opt-in retry never fired (observed live).
# ---------------------------------------------------------------------------


def _subprocess_flaky_retryable() -> str:
    """Module-level so SubprocessBackend can import it in the child."""
    from arcana.tool_gateway.base import ToolExecutionError

    raise ToolExecutionError("upstream 503", tool_name="flaky", retryable=True, error_code="HTTP_503")


def _make_flaky(*, retryable: bool, side_effect: str = "read", fail_times: int = 1) -> Any:
    import arcana
    from arcana.tool_gateway.base import ToolExecutionError

    calls = {"n": 0}

    @arcana.tool(when_to_use="flaky upstream", side_effect=side_effect)
    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] <= fail_times:
            raise ToolExecutionError("upstream 503", tool_name="flaky", retryable=retryable)
        return "ok"

    return flaky, calls


def _gateway_for(func: Any) -> Any:
    from arcana.sdk import _FunctionToolProvider
    from arcana.tool_gateway.gateway import ToolGateway
    from arcana.tool_gateway.registry import ToolRegistry

    spec = func._arcana_tool_spec.model_copy(update={"retry_delay_ms": 1})
    registry = ToolRegistry()
    registry.register(_FunctionToolProvider(spec=spec, func=func))
    return ToolGateway(registry=registry, confirmation_callback=_always_yes)


async def _always_yes(_tc: Any, _spec: Any) -> bool:
    return True


class TestToolExecutionErrorRetry:
    @pytest.mark.asyncio
    async def test_retryable_error_is_retried_by_gateway(self) -> None:
        from arcana.contracts.tool import ToolCall

        func, calls = _make_flaky(retryable=True)
        result = await _gateway_for(func).call(ToolCall(id="c1", name="flaky", arguments={}))
        assert result.success is True
        assert result.output == "ok"
        assert calls["n"] == 2
        assert result.retry_count == 1

    @pytest.mark.asyncio
    async def test_non_retryable_error_is_not_retried_and_is_logic(self) -> None:
        from arcana.contracts.tool import ToolCall, ToolErrorCategory

        func, calls = _make_flaky(retryable=False)
        result = await _gateway_for(func).call(ToolCall(id="c1", name="flaky", arguments={}))
        assert result.success is False
        assert calls["n"] == 1
        assert result.error is not None
        assert result.error.category == ToolErrorCategory.LOGIC

    @pytest.mark.asyncio
    async def test_write_tool_is_not_retried_without_idempotency_key(self) -> None:
        from arcana.contracts.tool import ToolCall

        func, calls = _make_flaky(retryable=True, side_effect="write")
        result = await _gateway_for(func).call(ToolCall(id="c1", name="flaky", arguments={}))
        assert result.success is False
        assert calls["n"] == 1

    @pytest.mark.asyncio
    async def test_subprocess_backend_preserves_retryable_signal(self) -> None:
        from arcana.contracts.tool import ToolCall, ToolErrorCategory, ToolSpec
        from arcana.sdk import _FunctionToolProvider
        from arcana.tool_gateway.execution_backend import SubprocessBackend

        backend = SubprocessBackend(timeout_ms=10_000)
        provider = _FunctionToolProvider(
            spec=ToolSpec(name="flaky", description="flaky", input_schema={"type": "object"}),
            func=_subprocess_flaky_retryable,
        )
        try:
            res = await backend.execute(provider, ToolCall(id="c1", name="flaky", arguments={}))
        finally:
            await backend.cleanup()
        assert res.success is False
        assert res.error is not None
        assert res.error.category == ToolErrorCategory.TRANSPORT
        assert res.error.is_retryable
        assert res.error.code == "HTTP_503"
