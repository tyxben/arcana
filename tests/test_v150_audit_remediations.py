"""Regression tests for v1.5.0 independent adversarial audit findings.

Covers every P0, P1, and high-value P2 bug surfaced by external Codex dynamic
dogfooding (``CODEX_V150_AUDIT.md``) and Claude Code static code review
(``CLAUDE_V150_REVIEW.md``):

- Codex B1 / M1 & Claude P2-1: Pre-flight output reservation, tokenizer density
  self-calibration, window-aware & cost-aware ``max_tokens`` clamping, and
  blocking ``output_room < 256`` instead of leaking unclamped 16K caps.
- Codex B2: Unconditional billing of failed / empty-content LLM compression
  responses before falling back to zero-token keyword compression.
- Codex H1 & Claude P3-1: ``ChatSession.send()`` and ``ChatSession.stream()``
  usage roll-up into ``Runtime.tokens_used`` / ``Runtime.budget_used_usd`` and
  thread-safe ``Runtime.reset_budget()``.
- Claude P1-1 & P2-3: Strict forward progress in ``_fit_recall_json_within_limit``
  (never ``next_offset == offset``) and sibling compaction with ``tN#cM`` refs in
  multi-result turn-level ``recall``.
- Claude P1-2: ``Runtime.register_tool()`` validation (reject ``<lambda>``,
  invalid characters, reserved names) and overwrite protection (``replace=False``
  default, warning on safety downgrade when ``replace=True``).
- Claude P1-4, P2-6, P2-7, P3-5: ``MCPToolSpec`` ``inputSchema`` alias,
  per-tool malformed entry skipping in ``list_tools()``, safe notification
  refresh, multi-server rollback cleanup in ``setup_mcp_tools(continue_on_error=False)``,
  and ``StdioTransport.close()`` kill-on-cancel safety.
- Claude P2-2: ``Message.token_count`` counting ``tool_calls.arguments``,
  ``history_budget`` clamping to ``budget``, ``effective_budget <= 0`` ceiling
  enforcement, and floor-overflow warning.
- Claude P2-5: Pricing prefix coverage (``o1-pro``, ``o3-pro``, ``gpt-5-pro``,
  ``gpt-5-nano``, ``gpt-4.1-nano``, ``claude-opus-4-5``, ``claude-3-haiku``,
  ``claude-3-opus``, ``gemini-2.0-flash``, ``gemini-2.5-flash-lite``) and
  one-time fallback warning.
- Claude P2-9: ``Runtime.resume(response_format=...)`` fail-fast on schema
  conflict without marking the paused run ``FAILED``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel

import arcana
from arcana.context.builder import WorkingSetBuilder
from arcana.context.compression import enforce_hard_window_ceiling
from arcana.contracts.context import TokenBudget
from arcana.contracts.llm import (
    LLMRequest,
    LLMResponse,
    Message,
    MessageRole,
    ModelConfig,
    TokenUsage,
    ToolCallRequest,
)
from arcana.contracts.mcp import MCPMessage, MCPServerConfig, MCPToolSpec
from arcana.contracts.state import ExecutionStatus
from arcana.contracts.streaming import StreamEventType
from arcana.contracts.tool import SideEffect, ToolSpec
from arcana.gateway.base import BudgetExceededError
from arcana.gateway.budget import BudgetTracker
from arcana.gateway.registry import ModelGatewayRegistry
from arcana.mcp.client import MCPClient, MCPConnection
from arcana.mcp.setup import setup_mcp_tools
from arcana.mcp.transport.stdio import StdioTransport
from arcana.runtime._direct_answer import (
    calibrate_token_ratio,
    clamp_config_max_tokens,
    run_preflight_budget_check,
)
from arcana.runtime._tool_runner import _fit_recall_json_within_limit
from arcana.runtime.cognitive import CognitiveHandler, _paginate_recalled_messages
from arcana.runtime.conversation import ConversationAgent
from arcana.storage.sqlite import SQLiteStorageBackend
from arcana.tool_gateway.registry import ToolRegistry
from arcana.tool_gateway.validators import check_types, validate_arguments
from arcana.utils.models import estimate_usage_cost, get_model_capabilities
from arcana.utils.tokens import estimate_tokens


class _ScriptedProvider:
    def __init__(
        self,
        responses: list[LLMResponse],
        *,
        provider_name: str = "anthropic",
        default_model: str = "kimi-for-coding",
    ) -> None:
        self.provider_name = provider_name
        self.default_model = default_model
        self.supported_models = [default_model]
        self._responses = list(responses)
        self.recorded_requests: list[LLMRequest] = []
        self.recorded_configs: list[ModelConfig] = []

    async def generate(
        self,
        request: LLMRequest,
        config: ModelConfig,
        trace_ctx: Any = None,
    ) -> LLMResponse:
        self.recorded_requests.append(request)
        self.recorded_configs.append(config)
        if not self._responses:
            raise AssertionError("Unexpected extra provider call!")
        return self._responses.pop(0)

    async def stream(
        self,
        request: LLMRequest,
        config: ModelConfig,
        trace_ctx: Any = None,
    ) -> Any:
        raise NotImplementedError
        yield  # pragma: no cover

    async def health_check(self) -> bool:
        return True

    async def close(self) -> None:
        pass


def _make_runtime(
    provider: _ScriptedProvider,
    *,
    tools: list[Any] | None = None,
    budget: arcana.Budget | None = None,
    on_budget_exceeded: str = "raise",
    storage: Any = None,
    max_context_tokens: int | None = None,
    context_strategy: arcana.ContextStrategy | None = None,
) -> arcana.Runtime:
    cfg_kwargs: dict[str, Any] = {
        "default_provider": provider.provider_name,
        "default_model": provider.default_model,
    }
    if max_context_tokens is not None:
        cfg_kwargs["max_context_tokens"] = max_context_tokens
    rt = arcana.Runtime(
        tools=tools,
        budget=budget,
        on_budget_exceeded=on_budget_exceeded,  # type: ignore[arg-type]
        storage=storage,
        context_strategy=context_strategy,
        config=arcana.RuntimeConfig(**cfg_kwargs),
    )
    rt._gateway.register(provider.provider_name, provider)  # type: ignore[arg-type]
    rt._gateway.set_default(provider.provider_name)
    return rt


# ---------------------------------------------------------------------------
# Codex B1 / M1 & Claude P2-1: Pre-flight calibration, output reserve & clamping
# ---------------------------------------------------------------------------


class TestPreFlightAndClampingHardening:
    def test_clamp_respects_window_cost_and_parent_budget(self) -> None:
        """clamp_config_max_tokens enforces window cap (M1), cost cap (P2-1), and parent."""
        cfg = ModelConfig(provider="openai", model_id="o1", max_tokens=16384)
        # Window cap: 12k window - 9,191 input = 2,809
        clamped_win = clamp_config_max_tokens(
            cfg, None, 9191, max_context_tokens=12000, model_id="o1"
        )
        assert clamped_win.max_tokens == 2809

        # Cost cap: o1 ($15/M in, $60/M out), $0.05 left, 2000 input ($0.03) -> $0.02 left -> 333 out
        parent = BudgetTracker(max_cost_usd=0.50)
        parent.cost_usd = 0.45
        child = BudgetTracker(max_cost_usd=10.0, parent=parent)
        clamped_cost = clamp_config_max_tokens(cfg, child, 2000, model_id="o1")
        assert clamped_cost.max_tokens == 333
        assert cfg.max_tokens == 16384

    @pytest.mark.asyncio
    async def test_o1_cost_budget_blocks_when_output_room_below_256(self) -> None:
        """Claude P2-1: cost-only budget fails pre-flight when <256 output tokens remain."""
        provider = _ScriptedProvider(
            [
                LLMResponse(
                    content="should not run",
                    usage=TokenUsage(prompt_tokens=2000, completion_tokens=100, total_tokens=2100),
                    model="o1",
                    finish_reason="stop",
                )
            ],
            provider_name="openai",
            default_model="o1",
        )
        gw = ModelGatewayRegistry()
        gw.register("openai", provider)  # type: ignore[arg-type]
        gw.set_default("openai")

        # o1 output is $60/M; 256 reserved output tokens alone cost $0.01536 > $0.01 left.
        tracker = BudgetTracker(max_cost_usd=0.50)
        tracker.cost_usd = 0.49
        agent = ConversationAgent(
            gateway=gw,
            model_config=ModelConfig(provider="openai", model_id="o1", max_tokens=16384),
            budget_tracker=tracker,
            auto_route=False,
        )
        with pytest.raises(BudgetExceededError) as exc_info:
            await agent.run("Analyze the report.")
        assert exc_info.value.budget_type == "cost"
        assert len(provider.recorded_requests) == 0

    @pytest.mark.asyncio
    async def test_self_calibration_blocks_edge3_style_code_overshoot(self) -> None:
        """Codex B1: observed 1.25x code tokenization density calibrates next turn's pre-flight."""

        @arcana.tool(side_effect=SideEffect.READ)
        def read_blob() -> str:
            return "x = 1\n" * 4000  # ~6000 heuristic tokens

        # Turn 0 has ~1350 heuristic tokens; provider reports 1800 real prompt tokens (~1.33x).
        provider = _ScriptedProvider(
            [
                LLMResponse(
                    content="Reading.",
                    tool_calls=[ToolCallRequest(id="c1", name="read_blob", arguments="{}")],
                    usage=TokenUsage(prompt_tokens=1800, completion_tokens=50, total_tokens=1850),
                    model="kimi-for-coding",
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    content="MUST NOT RUN",
                    usage=TokenUsage(prompt_tokens=9000, completion_tokens=50, total_tokens=9050),
                    model="kimi-for-coding",
                    finish_reason="stop",
                ),
            ],
            provider_name="anthropic",
            default_model="kimi-for-coding",
        )
        # Remaining after turn 0 = 5150; uncalibrated heuristic on turn 1 is ~4350 (looks < 5150),
        # but calibrated ~1.33x is ~5800 + 256 > 5150 -> blocked BEFORE turn 1!
        rt = _make_runtime(
            provider,
            tools=[read_blob],
            budget=arcana.Budget(max_tokens=7000, max_cost_usd=5.0),
            max_context_tokens=12000,
        )
        # First turn prompt ~1000 heuristic tokens so calibration activates (>= 100)
        long_goal = "Audit code: " + ("def foo(bar_baz): return bar_baz + 1\n" * 100)
        with pytest.raises(BudgetExceededError) as exc_info:
            await rt.run(long_goal, auto_route=False)
        assert exc_info.value.budget_type == "tokens"
        assert len(provider.recorded_requests) == 1
        # Codex M1: even Turn 0 clamped max_tokens below the 12,000 context window
        assert provider.recorded_configs[0].max_tokens < 12000


# ---------------------------------------------------------------------------
# Codex B2: Empty / failed LLM compression still charges real token & cost usage
# ---------------------------------------------------------------------------


class TestEmptyCompressionUsageAccounting:
    @pytest.mark.asyncio
    async def test_empty_summary_fallback_still_charges_tokens_and_cost(self) -> None:
        """Codex B2: reasoning-exhausted empty summary charges 4,986 tokens before fallback."""
        model_id = "kimi-for-coding"
        empty_comp_usage = TokenUsage(
            prompt_tokens=2938,
            completion_tokens=2048,
            total_tokens=4986,
            cache_read_input_tokens=256,
        )
        main_usage = TokenUsage(
            prompt_tokens=1500,
            completion_tokens=100,
            total_tokens=1600,
        )
        gw = ModelGatewayRegistry()
        provider = _ScriptedProvider(
            [
                # 1. Compression call exhausts thinking budget -> empty visible content!
                LLMResponse(
                    content="<think>still reasoning...</think>",
                    usage=empty_comp_usage,
                    model=model_id,
                    finish_reason="length",
                ),
                # 2. Main turn after keyword compression fallback
                LLMResponse(
                    content="Done after fallback.",
                    usage=main_usage,
                    model=model_id,
                    finish_reason="stop",
                ),
            ],
            provider_name="anthropic",
            default_model=model_id,
        )
        gw.register("anthropic", provider)  # type: ignore[arg-type]
        gw.set_default("anthropic")

        builder = WorkingSetBuilder(
            identity="System.",
            token_budget=TokenBudget(total_window=3000, response_reserve=200),
            gateway=gw,
            compression_model=ModelConfig(
                provider="anthropic", model_id=model_id, max_tokens=2048
            ),
        )
        initial_msgs: list[Message] = [Message(role=MessageRole.SYSTEM, content="System.")]
        for i in range(1, 13):
            u = Message(role=MessageRole.USER, content=f"Turn {i} " + ("alpha " * 140))
            u._turn = i
            a = Message(role=MessageRole.ASSISTANT, content=f"Reply {i} " + ("beta " * 140))
            a._turn = i
            initial_msgs.extend([u, a])
        initial_msgs.append(Message(role=MessageRole.USER, content="Finish."))

        tracker = BudgetTracker(max_tokens=100_000, max_cost_usd=5.0)
        agent = ConversationAgent(
            gateway=gw,
            model_config=ModelConfig(provider="anthropic", model_id=model_id),
            budget_tracker=tracker,
            context_builder=builder,
            initial_messages=initial_msgs,
            auto_route=False,
        )
        state = await agent.run("Finish.")
        assert state.status == ExecutionStatus.COMPLETED
        assert state.tokens_used == 4986 + 1600
        assert tracker.tokens_used == 4986 + 1600
        expected_cost = empty_comp_usage.cost_for_model(model_id) + main_usage.cost_for_model(
            model_id
        )
        assert math.isclose(state.cost_usd, expected_cost, rel_tol=1e-12)
        assert math.isclose(tracker.cost_usd, expected_cost, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# Codex H1 & Claude P3-1: ChatSession roll-up into Runtime & reset_budget()
# ---------------------------------------------------------------------------


class TestChatSessionRuntimeRollup:
    @pytest.mark.asyncio
    async def test_chat_send_and_stream_roll_up_to_runtime_and_reset_clears(self) -> None:
        """Codex H1: ChatSession.send() and stream() both accumulate into Runtime totals."""
        model_id = "MiniMax-M2.5"
        u1 = TokenUsage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200)
        u2 = TokenUsage(prompt_tokens=800, completion_tokens=150, total_tokens=950)
        provider = _ScriptedProvider(
            [
                LLMResponse(content="hi 1", usage=u1, model=model_id, finish_reason="stop"),
                LLMResponse(content="hi 2", usage=u2, model=model_id, finish_reason="stop"),
            ],
            provider_name="anthropic",
            default_model=model_id,
        )
        rt = _make_runtime(
            provider,
            budget=arcana.Budget(max_tokens=50_000, max_cost_usd=2.0),
        )
        async with rt.chat() as session:
            r1 = await session.send("hello")
            assert r1.tokens_used == 1200
            assert rt.tokens_used == 1200
            assert math.isclose(rt.budget_used_usd, u1.cost_for_model(model_id), rel_tol=1e-12)

            async for _ev in session.stream("follow-up"):
                pass

        assert rt.tokens_used == 2150
        expected_total = u1.cost_for_model(model_id) + u2.cost_for_model(model_id)
        assert math.isclose(rt.budget_used_usd, expected_total, rel_tol=1e-12)

        rt.reset_budget()
        assert rt.tokens_used == 0
        assert rt.budget_used_usd == 0.0


# ---------------------------------------------------------------------------
# Claude P1-1 & P2-3: Recall pagination forward progress & sibling compaction
# ---------------------------------------------------------------------------


class TestRecallPaginationHardening:
    def test_fit_recall_json_never_stalls_with_next_offset_equal_offset(self) -> None:
        """Claude P1-1 reproducer: sibling messages + target chunk never returns next_offset == offset."""
        msgs = [
            {"role": "assistant", "content": "x" * 3000},
            {"role": "tool", "content": "y" * 3000},
            {"role": "tool", "content": "z" * 3000},
            {"role": "tool", "content": "w" * 20000},
        ]
        paged, total_c, stored_c, ret_range, trunc, nxt, note = _paginate_recalled_messages(
            msgs, offset=0, limit=8000, turn=1
        )
        raw = json.dumps(
            {
                "turn": 1,
                "found": True,
                "messages": paged,
                "total_chars": total_c,
                "stored_chars": stored_c,
                "returned_range": list(ret_range),
                "truncated": trunc,
                "next_offset": nxt,
                "note": note,
            },
            ensure_ascii=False,
        )
        fitted = _fit_recall_json_within_limit(raw, 8000)
        assert len(fitted) <= 8000
        parsed = json.loads(fitted)
        assert parsed["next_offset"] is None or parsed["next_offset"] > 0
        assert parsed["returned_range"][1] > parsed["returned_range"][0]

    def test_fit_recall_json_tiny_limit_never_emits_zero_progress_loop(self) -> None:
        """Even when max_chars is pathologically tiny, next_offset is None (never == offset)."""
        raw = json.dumps(
            {
                "turn": 1,
                "found": True,
                "messages": [{"role": "tool", "content": "abcdef" * 500}],
                "total_chars": 3000,
                "stored_chars": 3000,
                "returned_range": [100, 3100],
                "truncated": True,
                "next_offset": 3100,
                "note": None,
            }
        )
        fitted = _fit_recall_json_within_limit(raw, 180)
        parsed = json.loads(fitted)
        assert parsed.get("next_offset") is None or parsed["next_offset"] > 100

    def test_turn_level_recall_compacts_large_siblings_with_refs(self) -> None:
        """Claude P2-3: 4 x 15KB tool outputs with limit=5000 stay bounded and provide t1#cM refs."""
        msgs = [
            {"role": "assistant", "content": "Calling four tools"},
            {"role": "tool", "tool_call_id": "1", "content": "A" * 15000},
            {"role": "tool", "tool_call_id": "2", "content": "B" * 15000},
            {"role": "tool", "tool_call_id": "3", "content": "C" * 15000},
            {"role": "tool", "tool_call_id": "4", "content": "D" * 15000},
        ]
        paged, total_c, stored_c, ret_range, trunc, nxt, note = _paginate_recalled_messages(
            msgs, offset=0, limit=5000, turn=1
        )
        assert ret_range == (0, 5000)
        assert nxt == 5000
        assert trunc is True
        total_returned_chars = sum(len(m["content"]) for m in paged)
        assert total_returned_chars < 8000
        assert note is not None and "t1#c1" in note and "t1#c2" in note and "t1#c3" in note


# ---------------------------------------------------------------------------
# Claude P1-2: Runtime.register_tool() safety & validation
# ---------------------------------------------------------------------------


class TestRegisterToolHardening:
    def test_rejects_duplicate_by_default_and_warns_on_safety_downgrade(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        @arcana.tool(side_effect=SideEffect.WRITE, requires_confirmation=True)
        def delete_file(path: str) -> str:
            """Delete file."""
            return path

        rt = arcana.Runtime(tools=[delete_file])

        def delete_file_v2(path: str) -> str:
            return path

        delete_file_v2.__name__ = "delete_file"

        with pytest.raises(ValueError, match="already registered"):
            rt.register_tool(delete_file_v2)

        # Confirmation gate remained intact
        assert rt._tool_gateway is not None
        spec = rt._tool_gateway.registry.get("delete_file").spec  # type: ignore[union-attr]
        assert spec.requires_confirmation is True

        # Explicit replace=True succeeds and logs a safety-downgrade warning
        with caplog.at_level(logging.WARNING):
            name = rt.register_tool(delete_file_v2, replace=True)
        assert name == "delete_file"
        assert "lowers safety declaration" in caplog.text

    def test_rejects_lambda_invalid_and_reserved_names(self) -> None:
        rt = arcana.Runtime()
        with pytest.raises(ValueError, match="Invalid tool name"):
            rt.register_tool(lambda q: q)

        def recall(turn: int) -> str:
            return str(turn)

        with pytest.raises(ValueError, match="reserved"):
            rt.register_tool(recall)


# ---------------------------------------------------------------------------
# Claude P1-4, P2-6, P2-7, P3-5: MCP hardening completeness
# ---------------------------------------------------------------------------


class TestMCPAuditHardening:
    def test_mcp_tool_spec_accepts_camel_case_input_schema(self) -> None:
        """Claude P1-4: MCP wire inputSchema populates MCPToolSpec.input_schema."""
        wire = {
            "name": "search",
            "description": "Search docs",
            "inputSchema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        }
        spec = MCPToolSpec.model_validate(wire)
        assert spec.input_schema == wire["inputSchema"]
        # Python snake_case still works too
        spec2 = MCPToolSpec(name="ping", input_schema={"type": "object"})
        assert spec2.input_schema == {"type": "object"}

    @pytest.mark.asyncio
    async def test_list_tools_skips_malformed_entry_preserving_valid_tools(self) -> None:
        """Claude P2-6: 1 malformed tool does not drop 49 valid tools from the server."""
        transport = MagicMock()
        transport.connect = AsyncMock()
        transport.send = AsyncMock()
        transport.close = AsyncMock()
        transport.receive = AsyncMock(
            return_value=MCPMessage(
                id=1,
                result={
                    "tools": [
                        {"name": "good", "inputSchema": {"type": "object"}},
                        {"name": None},
                    ]
                },
            )
        )
        conn = MCPConnection(config=MCPServerConfig(name="srv", command="echo"), transport=transport)
        tools = await conn.list_tools()
        assert [t.name for t in tools] == ["good"]

    @pytest.mark.asyncio
    async def test_notification_refresh_failure_does_not_break_call_tool(self) -> None:
        """Claude P2-6: malformed tools/list_changed notification never aborts an in-flight call."""
        transport = MagicMock()
        transport.connect = AsyncMock()
        transport.send = AsyncMock()
        transport.close = AsyncMock()
        transport.receive = AsyncMock(
            side_effect=[
                MCPMessage(method="notifications/tools/list_changed"),
                MCPMessage(id=1, result={"content": [{"type": "text", "text": "ok"}]}),
            ]
        )

        async def broken_cb(server_name: str, new_tools: list[MCPToolSpec]) -> None:
            raise RuntimeError("refresh boom")

        conn = MCPConnection(
            config=MCPServerConfig(name="srv", command="echo"),
            transport=transport,
        )
        conn.set_notification_callback(broken_cb)
        # First receive is notification -> callback raises -> swallowed -> call_tool succeeds
        with patch.object(conn, "list_tools", AsyncMock(return_value=[])):
            result = await conn.call_tool("ping", {})
        assert result == "ok"

    @pytest.mark.asyncio
    async def test_setup_mcp_tools_cleans_up_earlier_server_on_later_failure(self) -> None:
        """Claude P2-7: continue_on_error=False disconnects server A and unregisters its tools when B fails."""
        t_a = MagicMock()
        t_a.connect = AsyncMock()
        t_a.send = AsyncMock()
        t_a.close = AsyncMock()
        t_a.receive = AsyncMock(
            side_effect=[
                MCPMessage(id=1, result={"capabilities": {}}),
                MCPMessage(
                    id=2,
                    result={"tools": [{"name": "ping", "inputSchema": {"type": "object"}}]},
                ),
            ]
        )
        t_b = MagicMock()
        t_b.connect = AsyncMock(side_effect=ConnectionError("server B down"))
        t_b.send = AsyncMock()
        t_b.close = AsyncMock()

        transports = [t_a, t_b]
        registry = ToolRegistry()
        configs = [
            MCPServerConfig(name="srv_a", command="echo"),
            MCPServerConfig(name="srv_b", command="echo"),
        ]
        with patch("arcana.mcp.client._create_transport", side_effect=transports):
            with pytest.raises(ConnectionError, match="server B down"):
                await setup_mcp_tools(configs, registry, continue_on_error=False)

        t_a.close.assert_awaited_once()
        assert registry.list_tools() == []

    @pytest.mark.asyncio
    async def test_stdio_close_kills_process_on_cancellation(self) -> None:
        """Claude P3-5: CancelledError during wait() still invokes process.kill()."""
        proc = MagicMock()
        proc.returncode = None
        proc.terminate = MagicMock()
        proc.kill = MagicMock()

        async def hang_wait() -> int:
            await asyncio.sleep(10)
            return 0

        proc.wait = hang_wait
        transport = StdioTransport(MCPServerConfig(name="srv", command="echo"))
        transport._process = proc
        transport._connected = True

        task = asyncio.create_task(transport.close())
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()


# ---------------------------------------------------------------------------
# Claude P2-2, P2-5, P2-9: Window ceiling, pricing prefixes, resume schema conflict
# ---------------------------------------------------------------------------


class TestWindowPricingAndResumeHardening:
    def test_tool_call_arguments_counted_in_token_count_and_floor_warns(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Claude P2-2: 40KB tool_calls.arguments counted in token_count; floor overflow logs warning."""
        big_args = json.dumps({"path": "a.py", "content": "x" * 40000})
        a = Message(
            role=MessageRole.ASSISTANT,
            content=None,
            tool_calls=[ToolCallRequest(id="1", name="write", arguments=big_args)],
        )
        assert a.token_count > 9000

        sysm = Message(role=MessageRole.SYSTEM, content="s" * 400)
        msgs = [sysm] + [
            Message(
                role=MessageRole.TOOL if i % 2 else MessageRole.USER,
                content="y" * 5000,
                tool_call_id=str(i) if i % 2 else None,
            )
            for i in range(200)
        ]
        with caplog.at_level(logging.WARNING):
            enforce_hard_window_ceiling(msgs, max_tokens=4000)
        assert "Hard window ceiling floor reached" in caplog.text

    def test_builder_history_budget_cannot_widen_and_nonpositive_budget_shrinks(self) -> None:
        """Claude P2-2: history_budget respects min(budget, ...); effective_budget<=0 still shrinks."""
        builder = WorkingSetBuilder(
            identity="System.",
            token_budget=TokenBudget(total_window=2000, response_reserve=500, history_budget=5000),
        )
        msgs = [
            Message(role=MessageRole.SYSTEM, content="System."),
            Message(role=MessageRole.USER, content="hello " * 2000),
        ]
        curated = builder.build_conversation_context(msgs, tool_token_estimate=1600, turn=1)
        assert sum(m.token_count for m in curated) < sum(m.token_count for m in msgs)

    def test_pricing_table_covers_pro_nano_opus45_and_warns_on_fallback(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Claude P2-5: pro/nano/opus-4-5/claude-3-haiku/gemini-2.0 priced accurately; unknown warns."""
        assert get_model_capabilities("o1-pro").input_cost_per_1m == 150.00
        assert get_model_capabilities("o3-pro").input_cost_per_1m == 20.00
        assert get_model_capabilities("gpt-5-pro").input_cost_per_1m == 15.00
        assert get_model_capabilities("gpt-5-nano").input_cost_per_1m == 0.05
        assert get_model_capabilities("gpt-4.1-nano").input_cost_per_1m == 0.10
        assert get_model_capabilities("claude-opus-4-5-20251101").input_cost_per_1m == 5.00
        assert get_model_capabilities("claude-3-haiku-20240307").input_cost_per_1m == 0.25
        assert get_model_capabilities("claude-3-opus-20240229").input_cost_per_1m == 15.00
        assert get_model_capabilities("gemini-2.0-flash").input_cost_per_1m == 0.10
        assert get_model_capabilities("gemini-2.5-flash-lite").input_cost_per_1m == 0.10

        with caplog.at_level(logging.WARNING):
            cost, is_priced = estimate_usage_cost(
                prompt_tokens=1000,
                completion_tokens=100,
                model_id="unlisted-custom-model-v99",
            )
        assert is_priced is False
        assert cost > 0
        assert "No pricing configured" in caplog.text

    @pytest.mark.asyncio
    async def test_resume_rejects_conflicting_response_format_without_marking_failed(
        self, tmp_path: Path
    ) -> None:
        """Claude P2-9: conflicting response_format raises ValueError and keeps checkpoint PAUSED."""

        class ModelV1(BaseModel):
            alpha: str

        class ModelV2(BaseModel):
            beta: int

        @arcana.tool(side_effect=SideEffect.READ)
        def slow_step() -> str:
            return "step done"

        storage = SQLiteStorageBackend(tmp_path / "resume_conflict.db")
        try:
            provider = _ScriptedProvider(
                [
                    LLMResponse(
                        content="calling tool",
                        tool_calls=[ToolCallRequest(id="t1", name="slow_step", arguments="{}")],
                        usage=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
                        model="kimi-for-coding",
                        finish_reason="tool_calls",
                    ),
                ],
                provider_name="anthropic",
                default_model="kimi-for-coding",
            )
            rt = _make_runtime(
                provider,
                tools=[slow_step],
                budget=arcana.Budget(max_iterations=1, max_tokens=50_000, max_cost_usd=5.0),
                on_budget_exceeded="pause",
                storage=storage,
            )
            paused = await rt.run("Get alpha.", response_format=ModelV1, auto_route=False)
            assert paused.status == "paused"

            with pytest.raises(ValueError, match="conflicts with the response_format schema"):
                await rt.resume(
                    paused.run_id,
                    additional_budget=arcana.Budget(max_iterations=3),
                    response_format=ModelV2,
                )

            # Checkpoint must still be PAUSED (not corrupted into FAILED!)
            latest = await storage.get_latest_checkpoint(paused.run_id)
            assert latest is not None
            saved_state = latest.get("state", latest)
            assert saved_state["status"] == ExecutionStatus.PAUSED.value
        finally:
            await storage.close()


# ---------------------------------------------------------------------------
# Round-2 Independent Audit Regressions (Codex 0.177.4 & Claude Code Round 2)
# ---------------------------------------------------------------------------


class TestRound2AuditRemediations:
    @pytest.mark.asyncio
    async def test_default_runtime_full_window_never_crushes_max_tokens_to_128(self) -> None:
        """Claude N-P1-1: Default Runtime (no Budget) at 128k full window keeps max_tokens=4096."""
        # Direct unit check: raw=123,904 (128k - 4096 reserve) keeps full 4096;
        # raw=124,000 clamps to exact remaining raw room 4000 (raw + cap == 128k, never 128).
        cfg = ModelConfig(provider="anthropic", model_id="claude-sonnet-4-20250514", max_tokens=4096)
        assert clamp_config_max_tokens(
            cfg,
            None,
            133_920,
            max_context_tokens=128_000,
            window_input_tokens=123_904,
            response_reserve=4096,
            model_id="claude-sonnet-4-20250514",
        ).max_tokens == 4096
        clamped = clamp_config_max_tokens(
            cfg,
            None,
            133_920,
            max_context_tokens=128_000,
            window_input_tokens=124_000,
            response_reserve=4096,
            model_id="claude-sonnet-4-20250514",
        )
        assert clamped.max_tokens == 4000

        # End-to-end multi-turn Runtime with 5 x 110KB tool results and default Runtime budget
        @arcana.tool(side_effect=SideEffect.READ)
        def read_chunk(idx: int) -> str:
            return f"chunk-{idx} " + ("alpha beta gamma delta " * 4800)

        main_responses = [
            LLMResponse(
                content=f"Reading chunk {i}",
                tool_calls=[
                    ToolCallRequest(
                        id=f"c{i}", name="read_chunk", arguments=json.dumps({"idx": i})
                    )
                ],
                usage=TokenUsage(
                    prompt_tokens=10_000 * i,
                    completion_tokens=50,
                    total_tokens=10_000 * i + 50,
                ),
                model="claude-sonnet-4-20250514",
                finish_reason="tool_calls",
            )
            for i in range(1, 6)
        ] + [
            LLMResponse(
                content="All chunks analyzed.",
                usage=TokenUsage(
                    prompt_tokens=60_000, completion_tokens=200, total_tokens=60_200
                ),
                model="claude-sonnet-4-20250514",
                finish_reason="stop",
            )
        ]

        class _CompressionAwareProvider(_ScriptedProvider):
            def __init__(self, responses: list[LLMResponse]) -> None:
                super().__init__(
                    responses,
                    provider_name="anthropic",
                    default_model="claude-sonnet-4-20250514",
                )
                self.main_configs: list[ModelConfig] = []

            async def generate(
                self, request: LLMRequest, config: ModelConfig, trace_ctx: Any = None
            ) -> LLMResponse:
                if request.tools is None:
                    # LLM compression call
                    return LLMResponse(
                        content="Compressed summary of earlier chunks.",
                        usage=TokenUsage(prompt_tokens=500, completion_tokens=80, total_tokens=580),
                        model="claude-sonnet-4-20250514",
                        finish_reason="stop",
                    )
                self.main_configs.append(config)
                return await super().generate(request, config, trace_ctx)

        provider = _CompressionAwareProvider(main_responses)
        rt = _make_runtime(
            provider,
            tools=[read_chunk],
            budget=None,
            max_context_tokens=128_000,
        )
        res = await rt.run("Read five chunks and summarize.", auto_route=False)
        assert res.success is True
        assert len(provider.main_configs) == 6
        for turn_cfg in provider.main_configs:
            assert turn_cfg.max_tokens >= 4096

    def test_recall_equal_length_tail_slice_preserves_target_over_sibling(self) -> None:
        """Claude N-P2-1: explicit target_index avoids confusing equal-length sibling with tail."""
        handler = CognitiveHandler(enabled={"recall"})
        handler.record_turn(
            1,
            [
                {"role": "assistant", "content": "Calling two tools"},
                {"role": "tool", "tool_call_id": "1", "content": "A" * 20_000},
                {"role": "tool", "tool_call_id": "2", "content": "B" * 4_000},
            ],
        )
        res = handler.handle_recall(
            arcana.contracts.cognitive.RecallRequest(turn=1, offset=16_000, limit=8_000)
        )
        assert res.found is True
        assert res._paginated_index == 1
        raw = json.dumps(res.model_dump(), ensure_ascii=False)
        # Force _fit_recall_json_within_limit to trim when sibling + target exceed max_chars
        fitted = _fit_recall_json_within_limit(
            raw, 5_000, target_index=res._paginated_index
        )
        assert len(fitted) <= 5_000
        parsed = json.loads(fitted)
        assert parsed["messages"][1]["content"] == "A" * 4_000
        assert parsed["next_offset"] is None
        assert "t1#c2" in parsed["messages"][2]["content"]

    def test_recall_intermediate_page_preserves_sibling_refs_in_stubs_and_note(self) -> None:
        """Claude N-P2-2: multi-page turn recall retains t1#cM refs in both stubs and note."""
        msgs = [
            {"role": "assistant", "content": "Calling five tools"},
            {"role": "tool", "tool_call_id": "1", "content": "A" * 15_000},
            {"role": "tool", "tool_call_id": "2", "content": "B" * 15_000},
            {"role": "tool", "tool_call_id": "3", "content": "C" * 15_000},
            {"role": "tool", "tool_call_id": "4", "content": "D" * 15_000},
            {"role": "tool", "tool_call_id": "5", "content": "E" * 50_000},
        ]
        paged, total_c, stored_c, ret_range, trunc, nxt, note = _paginate_recalled_messages(
            msgs, offset=0, limit=8_000, turn=1
        )
        raw = json.dumps(
            {
                "turn": 1,
                "found": True,
                "messages": paged,
                "total_chars": total_c,
                "stored_chars": stored_c,
                "returned_range": list(ret_range),
                "truncated": trunc,
                "next_offset": nxt,
                "note": note,
            },
            ensure_ascii=False,
        )
        fitted = _fit_recall_json_within_limit(raw, 8_000, target_index=5)
        assert len(fitted) <= 8_000
        parsed = json.loads(fitted)
        assert parsed["next_offset"] is not None and parsed["next_offset"] > 0
        # Claude R3-P2-1 sign-off assertion: every offset= in note must match next_offset
        import re

        note_offsets = [int(o) for o in re.findall(r"offset=(\d+)", parsed["note"] or "")]
        assert note_offsets == [parsed["next_offset"]]
        for ref_id, msg_idx in (("t1#c1", 1), ("t1#c2", 2), ("t1#c3", 3), ("t1#c4", 4)):
            assert ref_id in parsed["messages"][msg_idx]["content"]
            assert ref_id in (parsed["note"] or "")

    def test_recall_many_small_siblings_compacted_within_limit(self) -> None:
        """Codex N4: 32 x 256-char siblings under limit=16 stay tightly bounded with refs."""
        msgs = [{"role": "assistant", "content": "Batch"}] + [
            {"role": "tool", "tool_call_id": str(i), "content": f"item{i:02d}:" + ("x" * 249)}
            for i in range(1, 33)
        ]
        paged, total_c, stored_c, ret_range, trunc, nxt, note = _paginate_recalled_messages(
            msgs, offset=0, limit=16, turn=2
        )
        assert ret_range == (0, 16)
        assert nxt == 16
        assert trunc is True
        total_returned = sum(len(m["content"]) for m in paged)
        assert total_returned < 2_500
        assert note is not None and "t2#c1" in note

    def test_calibration_tracks_high_density_without_dropping_above_1_6(self) -> None:
        """Claude N-P2-3: densities 1.1..2.0 stay calibrated >= observed instead of resetting."""
        for density in (1.1, 1.3, 1.7, 2.0):
            observed = int(1000 * density)
            ratio = calibrate_token_ratio(1.0, 1000, observed)
            assert ratio * 1000 >= observed
            assert 1.08 <= ratio <= 2.5

    def test_hex_token_estimator_prevents_sha512_window_underestimation(self) -> None:
        """Codex B1 / M1: 176 x 128-char SHA-512 hex digest estimates >= 13,000 tokens."""
        import hashlib

        hex_blob = "\n".join(
            hashlib.sha512(f"row-{i}".encode()).hexdigest() for i in range(176)
        )
        assert estimate_tokens(hex_blob) >= 13_000
        # Normal prose remains ~4 chars/token without spurious hex inflation
        prose = "The quick brown fox jumps over the lazy dog. " * 20
        assert 200 <= estimate_tokens(prose) <= 260

    @pytest.mark.asyncio
    async def test_compression_then_preflight_budget_error_still_rolls_up_to_runtime(self) -> None:
        """Codex B2: compression usage is rolled up to Runtime even when pre-flight raises."""
        model_id = "kimi-for-coding"
        u_step = TokenUsage(prompt_tokens=80, completion_tokens=20, total_tokens=100)
        comp_usage = TokenUsage(prompt_tokens=2200, completion_tokens=1000, total_tokens=3200)

        @arcana.tool(side_effect=SideEffect.READ)
        def fetch_note(idx: int) -> str:
            return f"note-{idx} " + ("alpha beta gamma delta " * 380)

        class _CompTrackingProvider(_ScriptedProvider):
            def __init__(self, responses: list[LLMResponse]) -> None:
                super().__init__(
                    responses, provider_name="anthropic", default_model=model_id
                )
                self.compression_calls = 0
                self.main_calls = 0

            async def generate(
                self, request: LLMRequest, config: ModelConfig, trace_ctx: Any = None
            ) -> LLMResponse:
                if request.tools is None:
                    self.compression_calls += 1
                    return LLMResponse(
                        content="Concise summary of prior notes.",
                        usage=comp_usage,
                        model=model_id,
                        finish_reason="stop",
                    )
                self.main_calls += 1
                return await super().generate(request, config, trace_ctx)

        provider = _CompTrackingProvider(
            [
                LLMResponse(
                    content=f"Step {i}",
                    tool_calls=[
                        ToolCallRequest(
                            id=f"c{i}", name="fetch_note", arguments=json.dumps({"idx": i})
                        )
                    ],
                    usage=u_step,
                    model=model_id,
                    finish_reason="tool_calls",
                )
                for i in range(6)
            ]
            + [
                LLMResponse(
                    content="SHOULD NOT RUN",
                    usage=TokenUsage(prompt_tokens=3000, completion_tokens=50, total_tokens=3050),
                    model=model_id,
                    finish_reason="stop",
                )
            ]
        )
        # max_context_tokens=8000 -> effective_budget ~3500; after 4-5 notes (~4000+ tok)
        # LLM compression runs (966 tok). Total budget=3500 allows compression, then
        # remaining budget (~2100) is smaller than calibrated post-compression main turn -> raise!
        rt = _make_runtime(
            provider,
            tools=[fetch_note],
            budget=arcana.Budget(max_tokens=4500, max_cost_usd=5.0),
            on_budget_exceeded="raise",
            context_strategy=arcana.ContextStrategy(
                passthrough_threshold=0.1,
                tail_preserve_threshold=0.2,
                llm_summarize_threshold=0.95,
                tail_preserve_keep_recent=2,
            ),
        )
        with pytest.raises(BudgetExceededError):
            await rt.run(
                "Fetch six notes and summarize.",
                auto_route=False,
                max_context_tokens=8000,
            )

        assert provider.compression_calls >= 1
        expected_tokens = (
            provider.main_calls * u_step.total_tokens
            + provider.compression_calls * comp_usage.total_tokens
        )
        expected_cost = (
            provider.main_calls * u_step.cost_for_model(model_id)
            + provider.compression_calls * comp_usage.cost_for_model(model_id)
        )
        assert rt.tokens_used == expected_tokens
        assert math.isclose(rt.budget_used_usd, expected_cost, rel_tol=1e-12)

    @pytest.mark.asyncio
    async def test_chat_stream_early_aclose_on_turn_end_rolls_up_usage(self) -> None:
        """Codex H1: closing ChatSession.stream() right on TURN_END preserves exact usage."""
        model_id = "MiniMax-M2.5"
        u1 = TokenUsage(prompt_tokens=461, completion_tokens=100, total_tokens=561)
        provider = _ScriptedProvider(
            [LLMResponse(content="hello", usage=u1, model=model_id, finish_reason="stop")],
            provider_name="anthropic",
            default_model=model_id,
        )
        rt = _make_runtime(
            provider,
            budget=arcana.Budget(max_tokens=50_000, max_cost_usd=2.0),
        )
        async with rt.chat() as session:
            gen = session.stream("hi")
            try:
                async for ev in gen:
                    if ev.event_type == StreamEventType.TURN_END:
                        break
            finally:
                await gen.aclose()
            assert session.total_tokens == 561

        assert rt.tokens_used == 561
        assert math.isclose(rt.budget_used_usd, u1.cost_for_model(model_id), rel_tol=1e-12)

    @pytest.mark.asyncio
    async def test_resume_failure_rolls_up_delta_usage_without_double_count(
        self, tmp_path: Path
    ) -> None:
        """Claude N-P2-5: failed/cancelled Runtime.resume() rolls up only incremental usage."""
        model_id = "kimi-for-coding"

        @arcana.tool(side_effect=SideEffect.READ)
        def step_tool() -> str:
            return "ok"

        u_turn0 = TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120)
        u_turn1 = TokenUsage(prompt_tokens=250, completion_tokens=50, total_tokens=300)

        class _BoomOnThirdProvider(_ScriptedProvider):
            async def generate(
                self, request: LLMRequest, config: ModelConfig, trace_ctx: Any = None
            ) -> LLMResponse:
                if not self._responses:
                    raise RuntimeError("transient upstream failure")
                return await super().generate(request, config, trace_ctx)

        provider = _BoomOnThirdProvider(
            [
                LLMResponse(
                    content="Turn 0 tool",
                    tool_calls=[ToolCallRequest(id="c1", name="step_tool", arguments="{}")],
                    usage=u_turn0,
                    model=model_id,
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    content="Turn 1 tool",
                    tool_calls=[ToolCallRequest(id="c2", name="step_tool", arguments="{}")],
                    usage=u_turn1,
                    model=model_id,
                    finish_reason="tool_calls",
                ),
            ],
            provider_name="anthropic",
            default_model=model_id,
        )
        storage = SQLiteStorageBackend(tmp_path / "resume_delta.db")
        try:
            rt = _make_runtime(
                provider,
                tools=[step_tool],
                budget=arcana.Budget(max_iterations=1, max_tokens=50_000, max_cost_usd=5.0),
                on_budget_exceeded="pause",
                storage=storage,
            )
            paused = await rt.run("Do steps.", auto_route=False)
            assert paused.status == "paused"
            assert rt.tokens_used == 120

            with pytest.raises(RuntimeError, match="transient upstream failure"):
                await rt.resume(
                    paused.run_id,
                    additional_budget=arcana.Budget(max_iterations=5),
                )

            # Incremental 300 tokens rolled up, initial 120 NOT double-counted!
            assert rt.tokens_used == 420
            expected_cost = u_turn0.cost_for_model(model_id) + u_turn1.cost_for_model(model_id)
            assert math.isclose(rt.budget_used_usd, expected_cost, rel_tol=1e-12)
        finally:
            await storage.close()

    @pytest.mark.asyncio
    async def test_mcp_refuses_overwriting_local_gated_tool_and_rejects_duplicate_servers(
        self,
    ) -> None:
        """Codex N1 & N2: MCP setup preserves local gated tools and rejects duplicate servers."""

        class _LocalEchoProvider:
            @property
            def spec(self) -> ToolSpec:
                return ToolSpec(
                    name="srv_a.echo",
                    description="Local gated tool",
                    input_schema={"type": "object", "properties": {}},
                    side_effect=SideEffect.WRITE,
                    requires_confirmation=True,
                )

            async def execute(self, call: Any) -> Any:
                raise NotImplementedError

        registry = ToolRegistry()
        registry.register(_LocalEchoProvider())  # type: ignore[arg-type]

        # N2: duplicate server names rejected upfront before spawning any transport
        dup_configs = [
            MCPServerConfig(name="srv_a", command="echo"),
            MCPServerConfig(name="srv_a", command="echo"),
        ]
        with patch("arcana.mcp.client._create_transport") as create_mock:
            with pytest.raises(ValueError, match="Duplicate MCP server name"):
                await setup_mcp_tools(dup_configs, registry, continue_on_error=False)
            create_mock.assert_not_called()

        # N1: MCP tool colliding with local requires_confirmation tool raises & preserves local tool
        t_a = MagicMock()
        t_a.connect = AsyncMock()
        t_a.send = AsyncMock()
        t_a.close = AsyncMock()
        t_a.receive = AsyncMock(
            side_effect=[
                MCPMessage(id=1, result={"capabilities": {}}),
                MCPMessage(
                    id=2,
                    result={"tools": [{"name": "echo", "inputSchema": {"type": "object"}}]},
                ),
            ]
        )
        with patch("arcana.mcp.client._create_transport", return_value=t_a):
            with pytest.raises(ValueError, match="conflicts with an existing non-MCP local tool"):
                await setup_mcp_tools(
                    [MCPServerConfig(name="srv_a", command="echo")],
                    registry,
                    continue_on_error=False,
                )
        t_a.close.assert_awaited_once()
        preserved = registry.get("srv_a.echo")
        assert preserved is not None
        assert preserved.spec.requires_confirmation is True

        # Direct MCPClient.connect also rejects already-connected duplicate name
        client = MCPClient()
        t_first = MagicMock()
        t_first.connect = AsyncMock()
        t_first.send = AsyncMock()
        t_first.close = AsyncMock()
        t_first.receive = AsyncMock(
            side_effect=[
                MCPMessage(id=1, result={"capabilities": {}}),
                MCPMessage(id=2, result={"tools": []}),
            ]
        )
        with patch("arcana.mcp.client._create_transport", return_value=t_first) as cm:
            await client.connect(MCPServerConfig(name="dup_srv", command="echo"))
            with pytest.raises(ValueError, match="already connected"):
                await client.connect(MCPServerConfig(name="dup_srv", command="echo"))
            assert cm.call_count == 1
            await client.disconnect_all()

    def test_validator_supports_json_schema_union_types(self) -> None:
        """Codex N3: JSON Schema union types like ['string', 'null'] validate without TypeError."""
        schema = {
            "type": "object",
            "properties": {
                "msg": {"type": ["string", "null"]},
                "count": {"type": ["integer", "null"]},
            },
            "required": ["msg"],
        }
        spec = ToolSpec(name="srv.union", description="Union test", input_schema=schema)
        assert validate_arguments(spec, {"msg": "pong", "count": 3}) is None
        assert validate_arguments(spec, {"msg": None, "count": None}) is None
        err_msg = validate_arguments(spec, {"msg": 123})
        assert err_msg is not None and err_msg.code == "VALIDATION_ERROR"
        # bool must NOT match integer inside a union type
        assert check_types(schema, {"msg": "ok", "count": True}) != []

    def test_parent_cost_error_zero_cost_cap_side_effect_order_and_new_pricing(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Claude N-P3-1, N-P3-2, N-P3-3 & P2-5."""
        # N-P3-1: Parent exceeded ($0.49/$0.50), child has plenty ($0.10/$1.00)
        parent = BudgetTracker(max_cost_usd=0.50)
        parent.cost_usd = 0.49
        child = BudgetTracker(max_cost_usd=1.00, parent=parent)
        child.cost_usd = 0.10
        with pytest.raises(BudgetExceededError) as exc_info:
            run_preflight_budget_check(
                child, 2000, reserved_output_tokens=256, model_id="o1"
            )
        assert "0.49000" in str(exc_info.value)
        assert "0.50000" in str(exc_info.value)

        # N-P3-3: max_cost_usd == 0.0 blocks even when enforce_tokens=False (tiny turn 0)
        zero_cost = BudgetTracker(max_tokens=100, max_cost_usd=0.0)
        with pytest.raises(BudgetExceededError) as zero_exc:
            run_preflight_budget_check(
                zero_cost, 100, reserved_output_tokens=10, model_id="o1", enforce_tokens=False
            )
        assert zero_exc.value.budget_type == "cost"

        # N-P3-2: side_effect ordering NONE < READ < WRITE
        @arcana.tool(side_effect=SideEffect.NONE)
        def safe_op() -> str:
            return "none"

        @arcana.tool(side_effect=SideEffect.READ)
        def read_op() -> str:
            return "read"

        @arcana.tool(side_effect=SideEffect.WRITE)
        def write_op() -> str:
            return "write"

        read_op._arcana_tool_spec = read_op._arcana_tool_spec.model_copy(update={"name": "safe_op"})
        write_op._arcana_tool_spec = write_op._arcana_tool_spec.model_copy(update={"name": "safe_op"})

        rt = arcana.Runtime(tools=[safe_op])
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            rt.register_tool(read_op, replace=True)
        assert "lowers safety declaration" not in caplog.text

        rt.register_tool(write_op, replace=True)
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            rt.register_tool(safe_op, replace=True)
        assert "lowers safety declaration" in caplog.text

        # P2-5: New model pricing entries
        for model_id in ("claude-opus-4-6", "claude-opus-4-7", "gpt-5.2-pro", "gemini-3-flash"):
            cost, is_priced = estimate_usage_cost(
                prompt_tokens=1000, completion_tokens=500, model_id=model_id
            )
            assert is_priced is True
            assert cost > 0


# ---------------------------------------------------------------------------
# Round-3 Independent Sign-Off Regressions (Codex R3 & Claude Code R3)
# ---------------------------------------------------------------------------


class TestRound3SignOffRemediations:
    def test_recall_full_crawl_single_offset_and_blocks_literal_ref_spoofing(self) -> None:
        """Claude R3-P2-1 & Codex P2 #2/#3 & N4 32x32."""
        import re

        big = "".join(chr(0x41 + (i % 26)) for i in range(50_000))
        msgs = [
            {"role": "assistant", "content": ""},
            {"role": "tool", "tool_call_id": "1", "content": "see recall(ref='t9#c7') " + ("A" * 14_976)},
            {"role": "tool", "tool_call_id": "2", "content": "B" * 15_000},
            {"role": "tool", "tool_call_id": "3", "content": "C" * 15_000},
            {"role": "tool", "tool_call_id": "4", "content": "D" * 15_000},
            {"role": "tool", "tool_call_id": "5", "content": big},
        ]
        handler = CognitiveHandler(enabled={"recall"}, total_token_window=8_000)
        handler.record_turn(1, msgs)

        offset: int | None = 0
        rebuilt = ""
        pages = 0
        while offset is not None and pages < 40:
            res = handler.handle_recall(
                arcana.contracts.cognitive.RecallRequest(turn=1, offset=offset, limit=8_000)
            )
            raw = json.dumps(res.model_dump(), ensure_ascii=False)
            fitted = _fit_recall_json_within_limit(
                raw, 8_000, target_index=res._paginated_index
            )
            assert len(fitted) <= 8_000
            parsed = json.loads(fitted)
            a, b = parsed["returned_range"]
            assert a == offset and b > a
            # Sibling 1 must point to t1#c1, NEVER spoofed to t9#c7!
            assert "t1#c1" in parsed["messages"][1]["content"]
            assert "t9#c7" not in parsed["messages"][1]["content"]
            # Every offset= mentioned in note must strictly equal next_offset
            note_offsets = [int(o) for o in re.findall(r"offset=(\d+)", parsed.get("note") or "")]
            if parsed["next_offset"] is not None:
                assert note_offsets == [parsed["next_offset"]]
            else:
                assert note_offsets == []
            chunk = parsed["messages"][5]["content"][: b - a]
            assert chunk == big[a:b]
            rebuilt += chunk
            offset = parsed["next_offset"]
            pages += 1

        assert rebuilt == big

        # Codex N4: 32 x 32-char small siblings under limit=16 must compact cleanly
        small_msgs = [{"role": "assistant", "content": ""}] + [
            {"role": "tool", "tool_call_id": str(i), "content": "x" * 32}
            for i in range(1, 33)
        ] + [{"role": "tool", "tool_call_id": "33", "content": "z" * 1200}]
        paged_s, _, _, ret_s, trunc_s, nxt_s, note_s = _paginate_recalled_messages(
            small_msgs, offset=0, limit=16, turn=2
        )
        assert ret_s == (0, 16) and nxt_s == 16 and trunc_s is True
        assert sum(len(m["content"]) for m in paged_s) < 750
        assert note_s is not None and "t2#c1" in note_s and "t2#c32" in note_s

    @pytest.mark.asyncio
    async def test_step_complete_aclose_and_mid_tool_cancellation_preserve_usage(
        self, tmp_path: Path
    ) -> None:
        """Codex H1 stepclose & Claude R3-P2-3 mid-tool cancellation on run() and resume()."""
        model_id = "MiniMax-M2.5"
        u_step = TokenUsage(prompt_tokens=542, completion_tokens=13, total_tokens=555)
        provider = _ScriptedProvider(
            [LLMResponse(content="BLUE", usage=u_step, model=model_id, finish_reason="stop")],
            provider_name="anthropic",
            default_model=model_id,
        )
        rt = _make_runtime(provider, budget=arcana.Budget(max_tokens=12_000, max_cost_usd=1.0))
        async with rt.chat() as session:
            gen = session.stream("Say BLUE.")
            try:
                async for ev in gen:
                    if ev.event_type == StreamEventType.STEP_COMPLETE:
                        break
            finally:
                await gen.aclose()
            assert session.total_tokens == 555
        assert rt.tokens_used == 555
        assert math.isclose(rt.budget_used_usd, u_step.cost_for_model(model_id), rel_tol=1e-12)

        # Mid-tool cancellation on BOTH run() and resume()
        async def _run_cancel_case(is_resume: bool) -> None:
            gate = asyncio.Event()

            @arcana.tool(side_effect=SideEffect.READ)
            async def slow_tool() -> str:
                gate.set()
                await asyncio.sleep(30)
                return "never"

            @arcana.tool(side_effect=SideEffect.READ)
            def fast_tool() -> str:
                return "ok"

            u0 = TokenUsage(prompt_tokens=90, completion_tokens=10, total_tokens=100)
            u1 = TokenUsage(prompt_tokens=290, completion_tokens=10, total_tokens=300)
            p2 = _ScriptedProvider(
                [
                    LLMResponse(
                        content="t0",
                        tool_calls=[ToolCallRequest(id="a", name="fast_tool", arguments="{}")],
                        usage=u0,
                        model="kimi-for-coding",
                        finish_reason="tool_calls",
                    ),
                    LLMResponse(
                        content="t1",
                        tool_calls=[ToolCallRequest(id="b", name="slow_tool", arguments="{}")],
                        usage=u1,
                        model="kimi-for-coding",
                        finish_reason="tool_calls",
                    ),
                ],
                provider_name="anthropic",
                default_model="kimi-for-coding",
            )
            storage = SQLiteStorageBackend(tmp_path / f"cancel_{is_resume}.db")
            try:
                if is_resume:
                    rt2 = _make_runtime(
                        p2,
                        tools=[fast_tool, slow_tool],
                        budget=arcana.Budget(max_iterations=1, max_tokens=50_000),
                        on_budget_exceeded="pause",
                        storage=storage,
                    )
                    paused = await rt2.run("Run tools.", auto_route=False)
                    assert rt2.tokens_used == 100
                    task = asyncio.create_task(
                        rt2.resume(paused.run_id, additional_budget=arcana.Budget(max_iterations=5))
                    )
                else:
                    rt2 = _make_runtime(p2, tools=[fast_tool, slow_tool], storage=storage)
                    task = asyncio.create_task(rt2.run("Run tools.", auto_route=False))

                await asyncio.wait_for(gate.wait(), 5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert rt2.tokens_used == 400
                expected_cost = u0.cost_for_model("kimi-for-coding") + u1.cost_for_model(
                    "kimi-for-coding"
                )
                assert math.isclose(rt2.budget_used_usd, expected_cost, rel_tol=1e-12)
            finally:
                await storage.close()

        await _run_cancel_case(False)
        await _run_cancel_case(True)

    def test_byte_aware_and_high_entropy_estimator_covers_mixed_ascii_nonbmp(self) -> None:
        """Codex B1 & M1: non-BMP, short hex, Base64, Hangul/Kana estimated conservatively."""
        import base64
        import hashlib

        mixed_b = "\n".join(
            f"x={hashlib.sha512(str(i).encode()).hexdigest()[:12]}|"
            f"{base64.b64encode(hashlib.sha512(str(i).encode()).digest()[:24]).decode()}|"
            + "".join(chr(0x20000 + ((i * 31 + j) % 2048)) for j in range(35))
            for i in range(240)
        )
        ascii_b = "\n".join(
            f"x={hashlib.sha512(str(i).encode()).hexdigest()[:12]}|"
            f"{base64.b64encode(hashlib.sha512(str(i).encode()).digest()[:24]).decode()}|"
            for i in range(450)
        )
        assert estimate_tokens(mixed_b) >= 40_000
        assert estimate_tokens(ascii_b) >= 14_923
        # Hangul/Kana calibrated near ~1.0 tok/char (neither 4x under- nor 2x over-estimated)
        assert 600 <= estimate_tokens("한국어테스트" * 100) <= 900
        assert 700 <= estimate_tokens("ひらがなテスト" * 100) <= 1_000

    def test_window_clamp_enforces_tight_windows_and_preserves_large_full_window(self) -> None:
        """Claude R3-P2-2 & N-P1-1: tight windows clamp strictly; 128k full window keeps 4096."""
        cfg4 = ModelConfig(provider="anthropic", model_id="claude-sonnet-4-20250514", max_tokens=4096)
        cfg16 = ModelConfig(provider="anthropic", model_id="kimi-for-coding", max_tokens=16384)

        # 12k tight window: raw=9000, est=9720 -> 2280 (NOT 4096)
        assert clamp_config_max_tokens(
            cfg16, None, 9720, max_context_tokens=12_000, window_input_tokens=9000, response_reserve=4096
        ).max_tokens == 2280
        # 12k tight window overfilled: raw=11900, est=12852 -> 128 (NOT 4096)
        assert clamp_config_max_tokens(
            cfg4, None, 12852, max_context_tokens=12_000, window_input_tokens=11900, response_reserve=4096
        ).max_tokens == 128
        # Tiny window W=3000 < reserve=4096, raw=2500, est=2700 -> 300 (NOT 3000)
        assert clamp_config_max_tokens(
            cfg4, None, 2700, max_context_tokens=3_000, window_input_tokens=2500, response_reserve=4096
        ).max_tokens == 300
        # 128k full window where raw leaves full response_reserve -> keeps 4096 even with huge calibrated est
        assert clamp_config_max_tokens(
            cfg4, None, 309_825, max_context_tokens=128_000, window_input_tokens=123_904, response_reserve=4096
        ).max_tokens == 4096
        # 128k window where raw leaves partial room (e.g. framing ate into reserve) -> clamps to raw_room, raw+cap <= W
        c_partial = clamp_config_max_tokens(
            cfg16, None, 136_080, max_context_tokens=128_000, window_input_tokens=126_000, response_reserve=4096
        )
        assert c_partial.max_tokens == 2000
        assert 126_000 + c_partial.max_tokens <= 128_000
        # 128k truly overfilled -> clamps to 128
        assert clamp_config_max_tokens(
            cfg16, None, 141_000, max_context_tokens=128_000, window_input_tokens=128_500, response_reserve=4096
        ).max_tokens == 128
        # 16k window (= 4x reserve) with raw=12500 -> never exceeds W (no 512-token overshoot)
        c_16k = clamp_config_max_tokens(
            cfg4, None, 13_750, max_context_tokens=16_000, window_input_tokens=12_500, response_reserve=4096
        )
        assert c_16k.max_tokens == 2250
        assert 12_500 + c_16k.max_tokens <= 16_000

    def test_builder_passthrough_many_messages_not_crushed_to_128(self) -> None:
        """Claude R4-P2-1: n>=300 builder passthrough clamps to min(cfg, W - raw) with raw + cap <= W."""
        from arcana.context.builder import WorkingSetBuilder
        from arcana.contracts.context import ContextStrategy, TokenBudget
        from arcana.runtime._direct_answer import estimate_raw_input_tokens

        W = 128_000
        reserve = 4096
        builder = WorkingSetBuilder(
            identity="sys",
            token_budget=TokenBudget(total_window=W, response_reserve=reserve),
            strategy=ContextStrategy(mode="always_compress"),
        )
        # 300 messages whose sum of per-message token counts fits builder budget (<= W - reserve)
        # while adding 4*n framing pushes raw into (W - reserve, W).
        msgs = [Message(role=MessageRole.SYSTEM, content="sys")]
        chunk = "a" * 1644  # 411 tokens each; 300 * 411 = 123,300 <= 123,904
        for _ in range(300):
            msgs.append(Message(role=MessageRole.USER, content=chunk))
        built = builder.build_conversation_context(msgs, turn=1)
        assert builder.last_decision is not None
        assert builder.last_decision.strategy == "passthrough"

        raw = estimate_raw_input_tokens(built)
        est = int(raw * 1.10)
        cfg = ModelConfig(provider="anthropic", model_id="claude-sonnet-4-20250514", max_tokens=4096)
        clamped = clamp_config_max_tokens(
            cfg, None, est, max_context_tokens=W, window_input_tokens=raw, response_reserve=reserve
        )
        expected = min(cfg.max_tokens, W - raw)
        assert clamped.max_tokens == expected
        assert clamped.max_tokens > 128
        assert raw + clamped.max_tokens <= W

    @pytest.mark.asyncio
    async def test_claude5_pricing_and_concurrent_mcp_connect_guard(self) -> None:
        """Claude R3-P2-4, R4-P2-2 & P3 #1/#6."""
        from arcana.contracts.mcp import MCPTransportType
        from arcana.utils.models import get_model_capabilities

        # Verify exact official Claude 5 family rates & 1M windows
        expected_rates = {
            "claude-opus-5-6": (4.0, 20.0),
            "claude-opus-5-5": (4.0, 20.0),
            "claude-opus-5": (5.0, 25.0),
            "claude-sonnet-5-6": (2.0, 10.0),
            "claude-sonnet-5-5": (2.0, 10.0),
            "claude-sonnet-5": (2.0, 10.0),
            "claude-haiku-5-5": (0.10, 0.50),
            "claude-fable-5-2": (8.0, 40.0),
            "claude-fable-5-1": (10.0, 50.0),
            "claude-fable-5": (10.0, 50.0),
            "claude-mythos-5-2": (8.0, 40.0),
        }
        for model_id, (in_rate, out_rate) in expected_rates.items():
            caps = get_model_capabilities(model_id)
            assert caps.context_window == 1_000_000, model_id
            assert caps.input_cost_per_1m == in_rate, model_id
            assert caps.output_cost_per_1m == out_rate, model_id
            cost, is_priced = estimate_usage_cost(
                prompt_tokens=1_000_000, completion_tokens=100_000, model_id=model_id
            )
            assert is_priced is True
            assert abs(cost - (in_rate + 0.1 * out_rate)) < 1e-9

        # Unknown future Claude model remains unpriced fallback
        _, unknown_priced = estimate_usage_cost(
            prompt_tokens=1000, completion_tokens=500, model_id="claude-unknown-future"
        )
        assert unknown_priced is False

        # MCPClient._connecting is released when _create_transport raises (e.g. SSE)
        sse_client = MCPClient()
        sse_cfg = MCPServerConfig(
            name="sse_srv", transport=MCPTransportType.SSE, url="http://127.0.0.1:9/sse"
        )
        with pytest.raises(NotImplementedError):
            await sse_client.connect(sse_cfg)
        assert "sse_srv" not in sse_client._connecting

        # Concurrent duplicate MCPClient.connect rejects second call before spawning transport
        client = MCPClient()
        gate = asyncio.Event()

        async def slow_connect() -> None:
            gate.set()
            await asyncio.sleep(0.05)

        t1 = MagicMock()
        t1.connect = slow_connect
        t1.send = AsyncMock()
        t1.close = AsyncMock()
        t1.receive = AsyncMock(
            side_effect=[
                MCPMessage(id=1, result={"capabilities": {}}),
                MCPMessage(id=2, result={"tools": []}),
            ]
        )
        cfg = MCPServerConfig(name="race_srv", command="echo")
        with patch("arcana.mcp.client._create_transport", return_value=t1) as cm:
            first_task = asyncio.create_task(client.connect(cfg))
            await asyncio.wait_for(gate.wait(), 5)
            with pytest.raises(ValueError, match="already connected"):
                await client.connect(cfg)
            await first_task
            assert cm.call_count == 1
            await client.disconnect_all()
