"""End-to-end and unit tests for Arcana v1.5.0 budget & context window hard gates.

Covers Wave 2 deliverables:
1. Model-aware pricing wired across ``ConversationAgent`` (main turns, compression
   summarization, structured-output finalizer) and ``_direct_answer`` — verifying
   Anthropic / Kimi cache-read usage (76,416 cached tokens) bills at the
   discounted model rate and stays consistent across ``RunResult.cost_usd``,
   ``BudgetTracker.cost_usd``, and ``TurnEndEvent.turn_cost_usd``.
2. Pre-flight token & cost budget gates BEFORE invoking the provider:
   - Blocks outgoing turns when ``tokens_used + estimated_input_tokens > max_tokens``
     with zero extra provider calls under BOTH ``on_budget_exceeded="raise"``
     and ``on_budget_exceeded="pause"`` (with verified SQLite checkpoint + resume).
   - Allows small prompts under small budgets (e.g. ``Budget(max_tokens=512)``)
     while clamping per-call ``ModelConfig.max_tokens`` to remaining window,
     token, and USD output headroom (reserving at least 128 output tokens on
     main/direct calls and 256 on compression calls).
3. Compression LLM pre-flight gate in ``WorkingSetBuilder`` / ``compression.py``:
   - Skips LLM summarization (logging warning and falling back to zero-token
     keyword compression) when remaining token or cost budget cannot afford it,
     ensuring ``gateway.generate`` is never called for summarization and total
     spend stays within budget.
4. Hard context window ceiling enforcement (``enforce_hard_window_ceiling``):
   - Reproduces Codex's ``max_context_tokens=12_000`` overrun (``12,302 / 6,612``)
     with oversized recent tool results.
   - Guarantees ``sum(m.token_count for m in curated) <= effective_budget`` and
     truthful ``ContextDecision.budget_used <= budget_total``.
   - Preserves atomic ``assistant(tool_calls)`` / ``tool(tool_call_id)`` pairs,
     keeps pinned system messages intact, preserves head + tail with
     ``[arcana:window-truncated N chars to fit context limit]``, and never
     mutates caller-owned ``Message`` instances.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

import arcana
from arcana.context.builder import WorkingSetBuilder
from arcana.context.compression import enforce_hard_window_ceiling
from arcana.contracts.cognitive import PinEntry, PinState
from arcana.contracts.context import ContextStrategy, TokenBudget
from arcana.contracts.llm import (
    ContentBlock,
    ImageSource,
    LLMRequest,
    LLMResponse,
    Message,
    MessageRole,
    ModelConfig,
    TokenUsage,
    ToolCallRequest,
)
from arcana.contracts.state import ExecutionStatus
from arcana.contracts.tool import SideEffect
from arcana.gateway.base import BudgetExceededError
from arcana.gateway.budget import BudgetTracker
from arcana.gateway.registry import ModelGatewayRegistry
from arcana.runtime.conversation import ConversationAgent
from arcana.storage.sqlite import SQLiteStorageBackend
from arcana.utils.tokens import _content_text


class _ScriptedProvider:
    """Minimal BaseProvider-compatible test double recording requests and configs."""

    def __init__(
        self,
        responses: list[LLMResponse],
        *,
        provider_name: str = "anthropic",
        default_model: str = "claude-sonnet-4-20250514",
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


def _make_runtime_with_provider(
    provider: _ScriptedProvider,
    *,
    tools: list[Any] | None = None,
    budget: arcana.Budget | None = None,
    on_budget_exceeded: str = "raise",
    storage: Any = None,
    max_context_tokens: int | None = None,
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
        config=arcana.RuntimeConfig(**cfg_kwargs),
    )
    rt._gateway.register(provider.provider_name, provider)  # type: ignore[arg-type]
    rt._gateway.set_default(provider.provider_name)
    return rt


# ---------------------------------------------------------------------------
# 1. Model-aware cache-read pricing wired end-to-end
# ---------------------------------------------------------------------------


class TestModelAwarePricingEndToEnd:
    """Verify Anthropic / Kimi cache-read usage bills at discounted model rates."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model_id", "input_rate", "cache_read_rate", "output_rate"),
        [
            ("claude-sonnet-4-20250514", 3.00, 0.30, 15.00),
            ("kimi-for-coding", 0.60, 0.06, 2.50),
        ],
    )
    async def test_runtime_run_bills_76416_cache_reads_at_discounted_model_rate(
        self,
        model_id: str,
        input_rate: float,
        cache_read_rate: float,
        output_rate: float,
    ) -> None:
        prompt_tokens = 80_000
        cache_read = 76_416
        uncached_prompt = prompt_tokens - cache_read
        completion_tokens = 1_200

        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cache_read_input_tokens=cache_read,
        )
        expected_cached_cost = (
            uncached_prompt * input_rate
            + cache_read * cache_read_rate
            + completion_tokens * output_rate
        ) / 1_000_000
        expected_uncached_cost = (
            prompt_tokens * input_rate + completion_tokens * output_rate
        ) / 1_000_000

        provider = _ScriptedProvider(
            [
                LLMResponse(
                    content="Audit complete with warm prompt cache.",
                    usage=usage,
                    model=model_id,
                    finish_reason="stop",
                )
            ],
            provider_name="anthropic",
            default_model=model_id,
        )
        rt = _make_runtime_with_provider(
            provider,
            budget=arcana.Budget(max_tokens=200_000, max_cost_usd=5.0),
        )

        turn_costs: list[float] = []
        rt.on("turn_end", lambda **kw: turn_costs.append(kw["event"].turn_cost_usd))

        # Test both loop path (auto_route=False) and direct-answer fast path (auto_route=True)
        result = await rt.run("Summarize the cached audit.", auto_route=False)
        assert result.success is True
        assert math.isclose(result.cost_usd, expected_cached_cost, rel_tol=1e-12)
        assert result.cost_usd < expected_uncached_cost
        assert len(turn_costs) == 1
        assert math.isclose(turn_costs[0], expected_cached_cost, rel_tol=1e-12)

        # Direct-answer fast path must also apply identical model- and cache-aware pricing
        provider_direct = _ScriptedProvider(
            [
                LLMResponse(
                    content="Direct cached answer.",
                    usage=usage,
                    model=model_id,
                    finish_reason="stop",
                )
            ],
            provider_name="anthropic",
            default_model=model_id,
        )
        rt_direct = _make_runtime_with_provider(
            provider_direct,
            budget=arcana.Budget(max_tokens=200_000, max_cost_usd=5.0),
        )
        direct_res = await rt_direct.run("What is 2 + 2?", auto_route=True)
        assert direct_res.success is True
        assert math.isclose(direct_res.cost_usd, expected_cached_cost, rel_tol=1e-12)
        assert direct_res.cost_usd < expected_uncached_cost

    @pytest.mark.asyncio
    async def test_compression_and_structured_finalizer_use_model_aware_pricing(
        self,
    ) -> None:
        """Compression summarization and structured-output formatting bill at model rate."""

        class _Report(BaseModel):
            verdict: str

        comp_usage = TokenUsage(
            prompt_tokens=10_000,
            completion_tokens=400,
            total_tokens=10_400,
            cache_read_input_tokens=8_000,
        )
        main_usage = TokenUsage(
            prompt_tokens=2_000,
            completion_tokens=200,
            total_tokens=2_200,
        )
        fmt_usage = TokenUsage(
            prompt_tokens=1_500,
            completion_tokens=100,
            total_tokens=1_600,
        )
        model_id = "claude-sonnet-4-20250514"

        # 1. Compression call via WorkingSetBuilder records last_compression_model_id
        gw = ModelGatewayRegistry()
        comp_provider = _ScriptedProvider(
            [
                LLMResponse(
                    content="- Summarized finding (t1)",
                    usage=comp_usage,
                    model=model_id,
                    finish_reason="stop",
                ),
                LLMResponse(
                    content="All checks passed cleanly.",
                    usage=main_usage,
                    model=model_id,
                    finish_reason="stop",
                ),
                LLMResponse(
                    content='{"verdict": "ok"}',
                    usage=fmt_usage,
                    model=model_id,
                    finish_reason="stop",
                ),
            ],
            provider_name="anthropic",
            default_model=model_id,
        )
        gw.register("anthropic", comp_provider)  # type: ignore[arg-type]
        gw.set_default("anthropic")

        builder = WorkingSetBuilder(
            identity="System.",
            token_budget=TokenBudget(total_window=3000, response_reserve=200),
            gateway=gw,
            compression_model=ModelConfig(
                provider="anthropic", model_id=model_id, max_tokens=2048
            ),
        )
        # Long initial history (> 2000 middle tokens) triggers LLM compression on turn 0
        initial_msgs: list[Message] = [Message(role=MessageRole.SYSTEM, content="System.")]
        for i in range(1, 13):
            u = Message(role=MessageRole.USER, content=f"Turn {i} " + ("alpha " * 140))
            u._turn = i
            a = Message(role=MessageRole.ASSISTANT, content=f"Reply {i} " + ("beta " * 140))
            a._turn = i
            initial_msgs.extend([u, a])
        initial_msgs.append(Message(role=MessageRole.USER, content="Produce verdict."))

        from arcana.contracts.tool import ToolSpec
        from arcana.tool_gateway.gateway import ToolGateway
        from arcana.tool_gateway.registry import ToolRegistry

        class _NoopTool:
            @property
            def spec(self) -> ToolSpec:
                return ToolSpec(
                    name="noop",
                    description="noop tool",
                    input_schema={"type": "object", "properties": {}},
                    side_effect=SideEffect.NONE,
                )

            async def execute(self, call: Any) -> Any:
                raise AssertionError("noop should not be invoked")

        reg = ToolRegistry()
        reg.register(_NoopTool())  # type: ignore[arg-type]
        tool_gw = ToolGateway(registry=reg)

        tracker = BudgetTracker(max_tokens=200_000, max_cost_usd=5.0)
        agent = ConversationAgent(
            gateway=gw,
            model_config=ModelConfig(provider="anthropic", model_id=model_id),
            tool_gateway=tool_gw,
            budget_tracker=tracker,
            context_builder=builder,
            initial_messages=initial_msgs,
            response_format_schema=_Report.model_json_schema(),
            auto_route=False,
        )
        state = await agent.run("Produce verdict.")

        assert state.status == ExecutionStatus.COMPLETED
        assert builder.last_compression_model_id == model_id
        assert tracker.has_estimated_fallback_cost is False

        expected_total_cost = (
            comp_usage.cost_for_model(model_id)
            + main_usage.cost_for_model(model_id)
            + fmt_usage.cost_for_model(model_id)
        )
        assert math.isclose(tracker.cost_usd, expected_total_cost, rel_tol=1e-12)
        assert math.isclose(state.cost_usd, expected_total_cost, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# 2. Pre-flight token budget gate (raise + pause w/ SQLite) & output clamping
# ---------------------------------------------------------------------------


class TestPreFlightBudgetGateAndOutputClamping:
    """Verify outgoing turns are blocked BEFORE provider dispatch when over budget."""

    @pytest.mark.asyncio
    async def test_preflight_blocks_turn_before_provider_under_raise_mode(self) -> None:
        """Turn 1 spends 32,000 / 40,000; Turn 2 (~14,000 input tokens) raises with 0 extra calls."""

        @arcana.tool(side_effect=SideEffect.READ)
        def read_chunk(name: str) -> str:
            # ~14,000 tokens (~56,000 ASCII chars)
            return f"CHUNK:{name}\n" + ("payload-token " * 4_000)

        provider = _ScriptedProvider(
            [
                LLMResponse(
                    content="Reading chunk now.",
                    tool_calls=[
                        ToolCallRequest(
                            id="tc_big",
                            name="read_chunk",
                            arguments='{"name": "audit.log"}',
                        )
                    ],
                    usage=TokenUsage(
                        prompt_tokens=30_000,
                        completion_tokens=2_000,
                        total_tokens=32_000,
                    ),
                    model="claude-sonnet-4-20250514",
                    finish_reason="tool_calls",
                ),
                # Must NEVER be reached — pre-flight blocks turn 2!
                LLMResponse(
                    content="SHOULD NEVER BE CALLED",
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    model="claude-sonnet-4-20250514",
                    finish_reason="stop",
                ),
            ],
            provider_name="anthropic",
            default_model="claude-sonnet-4-20250514",
        )
        rt = _make_runtime_with_provider(
            provider,
            tools=[read_chunk],
            budget=arcana.Budget(max_tokens=40_000, max_cost_usd=5.0),
            on_budget_exceeded="raise",
            max_context_tokens=128_000,
        )

        with pytest.raises(BudgetExceededError) as exc_info:
            await rt.run("Read audit.log and summarize.", auto_route=False)

        assert exc_info.value.budget_type == "tokens"
        assert "Pre-flight token budget exceeded" in str(exc_info.value)
        # Exactly 1 provider call (turn 1); turn 2 was blocked BEFORE calling provider!
        assert len(provider.recorded_requests) == 1

    @pytest.mark.asyncio
    async def test_preflight_pauses_cleanly_with_sqlite_checkpoint_and_zero_extra_calls(
        self, tmp_path: Path
    ) -> None:
        """Under on_budget_exceeded='pause', pre-flight block saves SQLite PAUSED checkpoint."""

        @arcana.tool(side_effect=SideEffect.READ)
        def read_chunk(name: str) -> str:
            return f"CHUNK:{name}\n" + ("payload-token " * 4_000)

        db_path = tmp_path / "preflight_pause.db"
        storage = SQLiteStorageBackend(db_path)
        try:
            provider1 = _ScriptedProvider(
                [
                    LLMResponse(
                        content="Fetched audit chunk, preparing synthesis.",
                        tool_calls=[
                            ToolCallRequest(
                                id="tc_big",
                                name="read_chunk",
                                arguments='{"name": "audit.log"}',
                            )
                        ],
                        usage=TokenUsage(
                            prompt_tokens=30_000,
                            completion_tokens=2_000,
                            total_tokens=32_000,
                        ),
                        model="claude-sonnet-4-20250514",
                        finish_reason="tool_calls",
                    ),
                ],
                provider_name="anthropic",
                default_model="claude-sonnet-4-20250514",
            )
            rt1 = _make_runtime_with_provider(
                provider1,
                tools=[read_chunk],
                budget=arcana.Budget(max_tokens=40_000, max_cost_usd=5.0),
                on_budget_exceeded="pause",
                storage=storage,
                max_context_tokens=128_000,
            )

            paused = await rt1.run("Read audit.log and summarize.", auto_route=False)
            assert paused.status == "paused"
            assert paused.success is False
            assert paused.tokens_used == 32_000
            # Zero extra provider calls!
            assert len(provider1.recorded_requests) == 1

            # Verify verified PAUSED checkpoint persisted to SQLite
            latest = await storage.get_latest_checkpoint(paused.run_id)
            assert latest is not None
            saved_state = latest.get("state", latest)
            assert saved_state["status"] == ExecutionStatus.PAUSED.value
            assert "Pre-flight token budget exceeded" in (saved_state.get("last_error") or "")

            # Resume cleanly once sufficient additional token budget is granted
            provider2 = _ScriptedProvider(
                [
                    LLMResponse(
                        content="Resumed synthesis complete.",
                        usage=TokenUsage(
                            prompt_tokens=14_000,
                            completion_tokens=200,
                            total_tokens=14_200,
                        ),
                        model="claude-sonnet-4-20250514",
                        finish_reason="stop",
                    ),
                ],
                provider_name="anthropic",
                default_model="claude-sonnet-4-20250514",
            )
            rt2 = _make_runtime_with_provider(
                provider2,
                tools=[read_chunk],
                budget=arcana.Budget(max_tokens=40_000, max_cost_usd=5.0),
                on_budget_exceeded="pause",
                storage=storage,
                max_context_tokens=128_000,
            )
            resumed = await rt2.resume(
                paused.run_id,
                additional_budget=arcana.Budget(max_tokens=30_000, max_cost_usd=5.0),
            )
            assert resumed.status == "completed"
            assert resumed.success is True
            assert resumed.output == "Resumed synthesis complete."
            assert len(provider2.recorded_requests) == 1
        finally:
            await storage.close()

    @pytest.mark.asyncio
    async def test_small_budget_allows_short_prompt_and_clamps_output_max_tokens(
        self,
    ) -> None:
        """20-token prompt under Budget(max_tokens=512) runs AND clamps max_tokens <= output_room."""
        # Reasoning model defaults to 16,384 output tokens; clamping prevents overshoot.
        provider = _ScriptedProvider(
            [
                LLMResponse(
                    content="42",
                    usage=TokenUsage(prompt_tokens=25, completion_tokens=5, total_tokens=30),
                    model="kimi-for-coding",
                    finish_reason="stop",
                )
            ],
            provider_name="anthropic",
            default_model="kimi-for-coding",
        )
        rt = _make_runtime_with_provider(
            provider,
            budget=arcana.Budget(max_tokens=512, max_cost_usd=1.0),
        )
        res = await rt.run("What is 6 * 7?", auto_route=False)
        assert res.success is True
        assert res.output == "42"
        assert len(provider.recorded_configs) == 1
        sent_max_tokens = provider.recorded_configs[0].max_tokens
        # Clamped strictly below 512 (and below the 16,384 reasoning default) and >= 256
        assert 256 <= sent_max_tokens < 512

    @pytest.mark.asyncio
    async def test_output_room_below_256_fails_preflight_and_preserves_orig_config(
        self,
    ) -> None:
        """When remaining token room after input is < 256, pre-flight rejects instead of leaking 4096."""
        gw = ModelGatewayRegistry()
        provider = _ScriptedProvider(
            [
                LLMResponse(
                    content="should never be sent",
                    usage=TokenUsage(prompt_tokens=20, completion_tokens=5, total_tokens=25),
                    model="claude-sonnet-4-20250514",
                    finish_reason="stop",
                )
            ],
            provider_name="anthropic",
            default_model="claude-sonnet-4-20250514",
        )
        gw.register("anthropic", provider)  # type: ignore[arg-type]
        gw.set_default("anthropic")

        orig_cfg = ModelConfig(
            provider="anthropic",
            model_id="claude-sonnet-4-20250514",
            max_tokens=4096,
        )
        # Remaining tokens = 300, est_input ~200 + reserved_output 128 > 300 -> pre-flight rejects!
        tracker = BudgetTracker(max_tokens=300)
        agent = ConversationAgent(
            gateway=gw,
            model_config=orig_cfg,
            budget_tracker=tracker,
            auto_route=False,
        )
        with pytest.raises(BudgetExceededError) as exc_info:
            await agent.run("summarize " * 80)
        assert exc_info.value.budget_type == "tokens"
        assert len(provider.recorded_configs) == 0
        assert orig_cfg.max_tokens == 4096


# ---------------------------------------------------------------------------
# 3. Compression LLM pre-flight gate
# ---------------------------------------------------------------------------


class TestCompressionLLMPreFlightGate:
    """Verify LLM summarization is skipped when remaining budget cannot afford it."""

    @staticmethod
    def _make_long_history(num_turns: int = 16) -> list[Message]:
        msgs: list[Message] = [Message(role=MessageRole.SYSTEM, content="System prompt.")]
        for t in range(1, num_turns + 1):
            u = Message(role=MessageRole.USER, content=f"Turn {t}: " + ("alpha " * 140))
            u._turn = t
            a = Message(role=MessageRole.ASSISTANT, content=f"Reply {t}: " + ("beta " * 140))
            a._turn = t
            msgs.extend([u, a])
        for t in range(num_turns + 1, num_turns + 4):
            u = Message(role=MessageRole.USER, content=f"Recent {t}: short")
            u._turn = t
            a = Message(role=MessageRole.ASSISTANT, content=f"Recent reply {t}: short")
            a._turn = t
            msgs.extend([u, a])
        return msgs

    @pytest.mark.asyncio
    async def test_skips_llm_compression_when_token_budget_cannot_afford_it(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        gateway = MagicMock()
        gateway.default_provider = "anthropic"
        gateway.list_providers.return_value = ["anthropic"]
        mock_provider = MagicMock()
        mock_provider.default_model = "claude-sonnet-4-20250514"
        gateway.get.return_value = mock_provider
        gateway.generate = AsyncMock(
            return_value=LLMResponse(
                content="Should not be called",
                usage=TokenUsage(prompt_tokens=4000, completion_tokens=200, total_tokens=4200),
                model="claude-sonnet-4-20250514",
                finish_reason="stop",
            )
        )

        builder = WorkingSetBuilder(
            identity="System prompt.",
            token_budget=TokenBudget(total_window=3000, response_reserve=200),
            goal="summarize findings",
            gateway=gateway,
        )
        msgs = self._make_long_history()

        # Remaining budget is only 500 tokens — far less than the ~4,000-token summary prompt.
        tracker = BudgetTracker(max_tokens=10_000, tokens_used=9_500)

        with caplog.at_level(logging.WARNING, logger="arcana.context.compression"):
            out = await builder.abuild_conversation_context(
                msgs, turn=20, budget_tracker=tracker
            )

        assert out
        # Summarization LLM call MUST NOT be issued!
        gateway.generate.assert_not_called()
        # Zero compression tokens spent; budget untouched!
        assert builder.consume_compression_usage() is None
        assert tracker.tokens_used == 9_500
        # Fell back cleanly to keyword fidelity compression
        assert builder.last_decision is not None
        assert builder.last_decision.strategy != "llm_summarize"
        assert builder.last_decision.history_compressed is True
        assert any(
            "Skipping LLM compression: insufficient remaining budget" in rec.message
            for rec in caplog.records
        )

    @pytest.mark.asyncio
    async def test_skips_llm_compression_when_cost_budget_cannot_afford_it(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        gateway = MagicMock()
        gateway.default_provider = "anthropic"
        gateway.list_providers.return_value = ["anthropic"]
        mock_provider = MagicMock()
        mock_provider.default_model = "claude-opus-4-20250514"
        gateway.get.return_value = mock_provider
        gateway.generate = AsyncMock()

        builder = WorkingSetBuilder(
            identity="System prompt.",
            token_budget=TokenBudget(total_window=3000, response_reserve=200),
            gateway=gateway,
        )
        msgs = self._make_long_history()

        # Generous token budget, but tiny remaining cost cap ($0.001 vs ~$0.06 Opus input)
        tracker = BudgetTracker(
            max_tokens=500_000,
            max_cost_usd=0.01,
            cost_usd=0.0095,
        )

        with caplog.at_level(logging.WARNING, logger="arcana.context.compression"):
            out = await builder.abuild_conversation_context(
                msgs, turn=20, budget_tracker=tracker
            )

        assert out
        gateway.generate.assert_not_called()
        assert builder.consume_compression_usage() is None
        assert any(
            "Skipping LLM compression: insufficient remaining budget" in rec.message
            for rec in caplog.records
        )

    @pytest.mark.asyncio
    async def test_end_to_end_agent_skips_unaffordable_compression_and_stays_in_budget(
        self,
    ) -> None:
        """Agent with tight remaining token cap skips LLM compression and finishes in budget."""
        gw = ModelGatewayRegistry()
        provider = _ScriptedProvider(
            [
                # Only ONE call expected: the main turn (NO LLM compression call!)
                LLMResponse(
                    content="Finished within tight token budget.",
                    usage=TokenUsage(prompt_tokens=800, completion_tokens=50, total_tokens=850),
                    model="claude-sonnet-4-20250514",
                    finish_reason="stop",
                )
            ],
            provider_name="anthropic",
            default_model="claude-sonnet-4-20250514",
        )
        gw.register("anthropic", provider)  # type: ignore[arg-type]
        gw.set_default("anthropic")

        # Window=3000 forces compression; remaining token budget=2500 can afford the
        # compressed main turn (~1,000 tokens) but CANNOT afford a ~5,000-token LLM summary!
        builder = WorkingSetBuilder(
            identity="System prompt.",
            token_budget=TokenBudget(total_window=3000, response_reserve=200),
            gateway=gw,
        )
        tracker = BudgetTracker(max_tokens=10_000, tokens_used=7_500)
        initial_msgs = self._make_long_history(num_turns=16)

        agent = ConversationAgent(
            gateway=gw,
            model_config=ModelConfig(
                provider="anthropic",
                model_id="claude-sonnet-4-20250514",
            ),
            budget_tracker=tracker,
            context_builder=builder,
            initial_messages=initial_msgs,
            auto_route=False,
        )
        state = await agent.run("Give final answer.")

        assert state.status == ExecutionStatus.COMPLETED
        # Exactly 1 provider call (main turn only — zero summarization calls!)
        assert len(provider.recorded_requests) == 1
        assert tracker.tokens_used <= 10_000


# ---------------------------------------------------------------------------
# 4. Hard context window ceiling enforcement
# ---------------------------------------------------------------------------


class TestHardContextWindowCeiling:
    """Reproduce Codex's 12,000-window overrun (12,302 / 6,612) and verify invariants."""

    @staticmethod
    def _assert_atomic_tool_pairs(messages: list[Message]) -> None:
        seen_calls: set[str] = set()
        replied_calls: set[str] = set()
        for msg in messages:
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    seen_calls.add(tc.id)
            if msg.role == MessageRole.TOOL:
                assert msg.tool_call_id is not None
                assert msg.tool_call_id in seen_calls, (
                    f"Orphaned tool message {msg.tool_call_id!r}"
                )
                replied_calls.add(msg.tool_call_id)
        assert seen_calls == replied_calls, (
            f"Dangling tool calls without matching tool results: {seen_calls - replied_calls}"
        )

    def test_codex_12000_window_overrun_clamped_within_effective_budget(self) -> None:
        """Under max_context_tokens=12_000 with huge recent tool result, output <= effective_budget."""
        # Reproduce Codex's exact numbers:
        # total_window=12_000, response_reserve=4_096, tool_token_estimate=1_292
        # -> budget = 12_000 - 4_096 - 1_292 = 6_612 (minus pin tokens)
        pin_text = "CRITICAL PINNED INVARIANT: never lose auth key K-9981."
        pins = PinState(
            entries=[
                PinEntry(
                    pin_id="p_pin00001",
                    content=pin_text,
                    label="auth_invariant",
                    token_count=20,
                    created_turn=1,
                    content_hash="abc123",
                )
            ]
        )

        builder = WorkingSetBuilder(
            identity="You are a thorough code auditor.",
            token_budget=TokenBudget(total_window=12_000, response_reserve=4_096),
            strategy=ContextStrategy(
                mode="adaptive",
                aggressive_keep_turns=2,
            ),
        )
        builder.set_pin_state(pins)

        huge_head = "HEAD_MARKER_ALPHA_001: beginning of giant file output\n"
        huge_tail = "\nTAIL_MARKER_OMEGA_999: end of giant file output"
        huge_tool_output = huge_head + ("line_of_source_code_padding " * 1_800) + huge_tail

        messages: list[Message] = [
            Message(role=MessageRole.SYSTEM, content="You are a thorough code auditor."),
            Message(role=MessageRole.USER, content="Inspect module A."),
            Message(
                role=MessageRole.ASSISTANT,
                content=None,
                tool_calls=[
                    ToolCallRequest(id="tc_old", name="read_file", arguments='{"path":"a.py"}')
                ],
            ),
            Message(
                role=MessageRole.TOOL,
                content="old output " * 300,
                tool_call_id="tc_old",
            ),
            Message(role=MessageRole.USER, content="Now inspect giant file B."),
            Message(
                role=MessageRole.ASSISTANT,
                content=None,
                tool_calls=[
                    ToolCallRequest(id="tc_huge", name="read_file", arguments='{"path":"b.py"}')
                ],
            ),
            Message(
                role=MessageRole.TOOL,
                content=huge_tool_output,
                tool_call_id="tc_huge",
            ),
            Message(role=MessageRole.USER, content="Summarize findings from B."),
        ]

        # Snapshot originals to verify strict immutability
        orig_contents = [m.content for m in messages]
        orig_tokens = [m.token_count for m in messages]
        assert sum(orig_tokens) > 12_000  # Triggers aggressive_truncate (> 90% utilization)

        out = builder.build_conversation_context(
            messages,
            tool_token_estimate=1_292,
            turn=5,
        )

        # 1. Original input Message objects are strictly unmutated
        assert [m.content for m in messages] == orig_contents
        assert [m.token_count for m in messages] == orig_tokens

        # 2. Hard ceiling respected: non-pinned curated messages <= effective_budget,
        #    and total out + tool_token_estimate + response_reserve <= total_window (12,000)!
        assert builder.last_decision is not None
        assert builder.last_decision.strategy == "aggressive_truncate"
        non_pin_out = [m for m in out if not getattr(m, "_pinned", False)]
        effective_budget = builder.last_decision.budget_total
        assert sum(m.token_count for m in non_pin_out) <= effective_budget
        assert sum(m.token_count for m in out) + 1_292 + 4_096 <= 12_000

        # 3. ContextDecision.budget_used is truthful (accounts for hard ceiling trim)
        assert builder.last_decision.budget_used == sum(m.token_count for m in out)
        # Non-pin portion strictly fits inside budget_total (pin tokens were pre-reserved)
        pin_tokens = sum(m.token_count for m in out if getattr(m, "_pinned", False))
        assert builder.last_decision.budget_used - pin_tokens <= builder.last_decision.budget_total

        # 4. Atomic tool_use / tool_result pairs stay intact
        self._assert_atomic_tool_pairs(out)

        # 5. System prompt and pinned system message survive completely intact
        assert out[0].role == MessageRole.SYSTEM
        assert out[0].content == "You are a thorough code auditor."
        pinned_msgs = [m for m in out if getattr(m, "_pinned", False)]
        assert len(pinned_msgs) == 1
        assert pin_text in _content_text(pinned_msgs[0].content)

        # 6. Oversized tool message kept head + marker + tail
        tool_msgs = [m for m in out if m.role == MessageRole.TOOL and m.tool_call_id == "tc_huge"]
        assert len(tool_msgs) == 1
        shrunk_text = _content_text(tool_msgs[0].content)
        assert huge_head[:40] in shrunk_text
        assert huge_tail[-30:] in shrunk_text
        assert "[arcana:window-truncated " in shrunk_text
        assert "chars to fit context limit]" in shrunk_text

    def test_tail_preserve_path_also_enforces_hard_window_ceiling(self) -> None:
        """Even under tail_preserve (utilization < 90%), oversized tail respects effective_budget."""
        builder = WorkingSetBuilder(
            identity="Sys.",
            token_budget=TokenBudget(total_window=10_000, response_reserve=4_096),
            strategy=ContextStrategy(
                mode="adaptive",
                passthrough_threshold=0.40,
                tail_preserve_threshold=0.95,
                llm_summarize_threshold=0.98,
            ),
        )
        # Total ~7,500 tokens (75% utilization -> tail_preserve), while effective_budget = 5,904
        messages = [
            Message(role=MessageRole.SYSTEM, content="Sys."),
            Message(role=MessageRole.USER, content="Start."),
            Message(
                role=MessageRole.ASSISTANT,
                content=None,
                tool_calls=[ToolCallRequest(id="c1", name="dump", arguments="{}")],
            ),
            Message(role=MessageRole.TOOL, content="x" * 29_000, tool_call_id="c1"),
        ]
        orig_tool_content = messages[3].content

        out = builder.build_conversation_context(messages, turn=2)
        assert messages[3].content == orig_tool_content
        assert builder.last_decision is not None
        assert builder.last_decision.strategy == "tail_preserve"
        assert sum(m.token_count for m in out) <= builder.last_decision.budget_total
        assert builder.last_decision.budget_used <= builder.last_decision.budget_total
        self._assert_atomic_tool_pairs(out)

    def test_enforce_hard_window_ceiling_protects_system_and_handles_multimodal_and_cjk(
        self,
    ) -> None:
        """Direct unit tests for system protection, multimodal blocks, and mixed CJK convergence."""
        sys_msg = Message(role=MessageRole.SYSTEM, content="System prompt " * 30)
        pinned_sys = Message(role=MessageRole.SYSTEM, content="[pinned: k1]\nKeep verbatim.")
        pinned_sys._pinned = True  # type: ignore[attr-defined]
        mm_msg = Message(
            role=MessageRole.USER,
            content=[
                ContentBlock(
                    type="image",
                    source=ImageSource(type="url", url="https://example.com/chart.png"),
                ),
                ContentBlock(type="text", text="中文内容混合ASCII数据 " * 800),
            ],
        )
        orig_mm_text = mm_msg.content[1].text  # type: ignore[index]

        out = enforce_hard_window_ceiling([sys_msg, pinned_sys, mm_msg], max_tokens=600)

        # System & pinned messages are strictly untouched because system_tokens <= 600
        assert out[0].content == sys_msg.content
        assert out[1].content == pinned_sys.content
        assert sum(m.token_count for m in out) <= 600
        # Multimodal image block preserved; text block shrunk; original unmutated
        assert isinstance(out[2].content, list)
        assert out[2].content[0].type == "image"
        assert out[2].content[1].text != orig_mm_text
        assert "[arcana:window-truncated " in (out[2].content[1].text or "")
        # Single clean marker (never nested across refinement passes)
        assert (out[2].content[1].text or "").count("[arcana:window-truncated ") == 1
        assert mm_msg.content[1].text == orig_mm_text  # type: ignore[index]

    def test_enforce_hard_window_ceiling_never_drops_pinned_even_when_system_exceeds_limit(
        self,
    ) -> None:
        """When system messages alone exceed max_tokens, pinned messages still survive."""
        big_sys = Message(role=MessageRole.SYSTEM, content="System instructions " * 400)
        pinned_sys = Message(role=MessageRole.SYSTEM, content="[pinned: key]\n" + ("P" * 400))
        pinned_sys._pinned = True  # type: ignore[attr-defined]
        user_msg = Message(role=MessageRole.USER, content="hi")

        out = enforce_hard_window_ceiling([big_sys, pinned_sys, user_msg], max_tokens=300)

        assert len(out) == 3
        assert out[0].role == MessageRole.SYSTEM
        assert getattr(out[1], "_pinned", False) is True
        assert sum(m.token_count for m in out) <= 300
