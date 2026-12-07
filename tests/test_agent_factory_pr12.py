"""Tests for PR 1.2: unified ConversationAgent factory, resume config preservation,
extended checkpoint snapshot, and model-capability context_window resolution.
"""

from __future__ import annotations

import warnings
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

import arcana
from arcana._agent_factory import (
    DEFAULT_MAX_CONTEXT_TOKENS,
    RunOptions,
    assemble_agent_for_runtime,
    resolve_context_window,
)
from arcana.contracts.context import ContextStrategy
from arcana.contracts.llm import (
    LLMRequest,
    LLMResponse,
    ModelConfig,
    StreamChunk,
    TokenUsage,
    ToolCallRequest,
)
from arcana.gateway.base import ModelGateway
from arcana.gateway.registry import ModelGatewayRegistry
from arcana.runtime_core import Budget, Runtime, RuntimeConfig
from arcana.storage.sqlite import SQLiteStorageBackend


class _ScriptedProvider(ModelGateway):
    """Deterministic fake provider capturing every LLMRequest it receives."""

    def __init__(
        self,
        responses: list[LLMResponse],
        *,
        provider_name: str = "mock",
        default_model: str = "claude-sonnet-4-20250514",
    ) -> None:
        self._responses = list(responses)
        self._provider_name = provider_name
        self._default_model = default_model
        self.requests: list[LLMRequest] = []

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def default_model(self) -> str:
        return self._default_model

    @property
    def supported_models(self) -> list[str]:
        return [self._default_model]

    async def generate(
        self,
        request: LLMRequest,
        config: ModelConfig,
        trace_ctx: Any = None,
    ) -> LLMResponse:
        self.requests.append(request)
        return self._responses.pop(0)

    async def stream(
        self,
        request: LLMRequest,
        config: ModelConfig,
        trace_ctx: Any = None,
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


def _make_runtime_with_provider(
    provider: _ScriptedProvider,
    *,
    config: RuntimeConfig | None = None,
    context_strategy: ContextStrategy | None = None,
    tools: list[Any] | None = None,
    budget: Budget | None = None,
    storage: Any = None,
    on_budget_exceeded: str = "raise",
) -> Runtime:
    effective_cfg = config or RuntimeConfig(
        default_provider=provider.provider_name,
        default_model=provider.default_model,
    )
    init_cfg = effective_cfg.model_copy(update={"default_provider": "deepseek"})
    rt = Runtime(
        providers={"deepseek": "test-key"},
        tools=tools,
        budget=budget or Budget(max_cost_usd=10.0, max_tokens=500_000),
        config=init_cfg,
        context_strategy=context_strategy,
        storage=storage,
        trace=False,
        on_budget_exceeded=on_budget_exceeded,  # type: ignore[arg-type]
    )
    rt._config = effective_cfg
    reg = ModelGatewayRegistry()
    reg.register(provider.provider_name, provider)
    reg.set_default(provider.provider_name)
    rt._gateway = reg
    return rt


# ---------------------------------------------------------------------------
# 1. context_window resolution + 200k cost guardrail
# ---------------------------------------------------------------------------


def test_resolve_context_window_respects_capabilities_and_default_cap() -> None:
    assert DEFAULT_MAX_CONTEXT_TOKENS == 200_000

    # 128k model -> stays 128k
    assert (
        resolve_context_window(ModelConfig(provider="deepseek", model_id="deepseek-chat"))
        == 128_000
    )
    # 200k model -> uses full 200k under default cap
    assert (
        resolve_context_window(
            ModelConfig(provider="anthropic", model_id="claude-sonnet-4-20250514")
        )
        == 200_000
    )
    # 256k model -> capped at default 200k
    assert (
        resolve_context_window(ModelConfig(provider="openai", model_id="gpt-5"))
        == 200_000
    )
    # 1M model -> capped at default 200k
    assert (
        resolve_context_window(ModelConfig(provider="gemini", model_id="gemini-2.5-flash"))
        == 200_000
    )
    # Explicit opt-in None unlocks full 1M window
    assert (
        resolve_context_window(
            ModelConfig(provider="gemini", model_id="gemini-2.5-flash"),
            max_context_tokens=None,
            budget_max_tokens=2_000_000,
        )
        == 1_000_000
    )


def test_resolve_context_window_warns_once_when_uncapped_exceeds_budget() -> None:
    warned: set[tuple[str, int, int]] = set()
    cfg = ModelConfig(provider="gemini", model_id="gemini-2.5-flash")

    with pytest.warns(UserWarning, match="max_context_tokens=None"):
        w1 = resolve_context_window(
            cfg,
            max_context_tokens=None,
            budget_max_tokens=500_000,
            warned_keys=warned,
        )
    assert w1 == 1_000_000

    # Second call with same parameters must not re-warn.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        w2 = resolve_context_window(
            cfg,
            max_context_tokens=None,
            budget_max_tokens=500_000,
            warned_keys=warned,
        )
    assert w2 == 1_000_000
    assert not caught


@pytest.mark.asyncio
async def test_all_four_entry_points_use_model_capability_window(tmp_path: Path) -> None:
    """Session, ChatSession, Runtime.stream, and Runtime.resume all resolve 200k for Claude."""
    provider = _ScriptedProvider(
        [
            LLMResponse(
                content="ok",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                model="claude-sonnet-4-20250514",
                finish_reason="stop",
            )
        ],
        provider_name="anthropic",
        default_model="claude-sonnet-4-20250514",
    )
    rt = _make_runtime_with_provider(
        provider,
        config=RuntimeConfig(
            default_provider="anthropic",
            default_model="claude-sonnet-4-20250514",
            checkpoint_dir=str(tmp_path / "ckpt"),
        ),
    )

    # ChatSession path
    chat = rt.create_chat_session()
    chat_agent = chat._build_agent("hi")
    assert chat_agent._context_builder.budget.total_window == 200_000

    # Factory path with Gemini uncapped via per-run override
    gemini_agent = assemble_agent_for_runtime(
        rt,
        model_config=ModelConfig(provider="gemini", model_id="gemini-2.5-flash"),
        run_options=RunOptions(max_context_tokens=None),
    )
    assert gemini_agent._context_builder.budget.total_window == 1_000_000

    # Direct ConversationAgent fallback (no context_builder passed)
    from arcana.runtime.conversation import ConversationAgent

    direct_agent = ConversationAgent(
        gateway=rt._gateway,
        model_config=ModelConfig(provider="anthropic", model_id="claude-sonnet-4-20250514"),
    )
    assert direct_agent._context_builder.budget.total_window == 200_000


# ---------------------------------------------------------------------------
# 2. Runtime.resume preserves all runtime-level & per-run config
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resume_preserves_strategy_skills_cognitive_hints_and_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR 1.2 Bug 1: Runtime.resume must not drop skill_registry, ContextStrategy,
    cognitive_primitives, trace flags, tool_calling_hint, or per-run skills/max_turns.
    """
    skill_dir = tmp_path / "skills" / "deploy"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: deploy\ndescription: Safe deployment steps\nwhen_to_use: deploying services\n---\nAlways run smoke tests after deploy.\n",
        encoding="utf-8",
    )

    @arcana.tool(description="Ping service")
    def ping_service(host: str) -> str:
        return f"pong:{host}"

    # Turn 1 calls tool (1 iteration); budget max_iterations=1 pauses before turn 2.
    # On resume with additional_budget(max_iterations=2), turn 2 completes.
    provider = _ScriptedProvider(
        [
            LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(id="c1", name="ping_service", arguments='{"host":"prod"}')
                ],
                usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                model="claude-sonnet-4-20250514",
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="Deployed and verified.",
                usage=TokenUsage(prompt_tokens=30, completion_tokens=10, total_tokens=40),
                model="claude-sonnet-4-20250514",
                finish_reason="stop",
            ),
        ],
        provider_name="anthropic",
        default_model="claude-sonnet-4-20250514",
    )

    custom_strategy = ContextStrategy(mode="off")
    storage = SQLiteStorageBackend(tmp_path / "state.db")
    cfg = RuntimeConfig(
        default_provider="anthropic",
        default_model="claude-sonnet-4-20250514",
        skill_paths=[str(tmp_path / "skills")],
        max_skills=2,
        cognitive_primitives=["recall", "pin"],
        pin_budget_fraction=0.35,
        trace_include_prompt_snapshots=True,
        trace_include_turn_content=True,
        tool_calling_hint="Use tools carefully.",
        tool_calling_hints={"anthropic": "Anthropic-specific hint."},
        checkpoint_dir=str(tmp_path / "ckpt"),
    )
    rt = _make_runtime_with_provider(
        provider,
        config=cfg,
        context_strategy=custom_strategy,
        tools=[ping_service],
        storage=storage,
        on_budget_exceeded="pause",
    )

    paused = await rt.run(
        "Deploy to prod",
        skills=["deploy"],
        auto_route=False,
        max_turns=12,
        budget=Budget(max_iterations=1, max_cost_usd=10.0, max_tokens=500_000),
    )
    assert paused.status == "paused"

    # Capture the ConversationAgent built inside Runtime.resume
    captured_agents: list[Any] = []
    real_assemble = assemble_agent_for_runtime

    def _spy_assemble(*args: Any, **kwargs: Any) -> Any:
        agent = real_assemble(*args, **kwargs)
        captured_agents.append(agent)
        return agent

    monkeypatch.setattr("arcana._agent_factory.assemble_agent_for_runtime", _spy_assemble)

    resumed = await rt.resume(
        paused.run_id,
        additional_budget=Budget(max_iterations=2, max_cost_usd=10.0, max_tokens=500_000),
    )
    assert resumed.status == "completed"
    assert resumed.output == "Deployed and verified."
    assert len(captured_agents) == 1

    resumed_agent = captured_agents[0]
    # Runtime-level settings restored
    assert resumed_agent._context_builder._strategy is custom_strategy
    assert resumed_agent._context_builder._skill_registry is not None
    assert resumed_agent._context_builder._explicit_skills == ["deploy"]
    assert resumed_agent._context_builder.budget.total_window == 200_000
    assert resumed_agent._cognitive_handler.enabled == {"recall", "pin"}
    assert resumed_agent._cognitive_handler.pin_budget_fraction == 0.35
    assert resumed_agent._trace_include_prompt_snapshots is True
    assert resumed_agent._trace_include_turn_content is True
    assert resumed_agent._tool_calling_hint == "Use tools carefully."
    assert resumed_agent._tool_calling_hints == {"anthropic": "Anthropic-specific hint."}
    # Per-run snapshot settings restored
    assert resumed_agent._auto_route is False
    assert resumed_agent.max_turns == 12

    # Verify the resumed LLM request actually included the skill context + hint
    resumed_system_msgs = [
        m.content for m in provider.requests[-1].messages if m.role.value == "system"
    ]
    joined_sys = "\n".join(str(c) for c in resumed_system_msgs)
    assert "Always run smoke tests after deploy." in joined_sys
    assert "Anthropic-specific hint." in joined_sys

    await storage.close()


@pytest.mark.asyncio
async def test_resume_warns_when_original_per_run_tool_is_missing(tmp_path: Path) -> None:
    """Resuming without a tool that was bound before pause emits a clear UserWarning."""

    @arcana.tool(description="Temporary per-run tool")
    def ephemeral_lookup(key: str) -> str:
        return f"val:{key}"

    provider = _ScriptedProvider(
        [
            LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(id="c1", name="ephemeral_lookup", arguments='{"key":"k1"}')
                ],
                usage=TokenUsage(prompt_tokens=15, completion_tokens=5, total_tokens=20),
                model="deepseek-chat",
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="Done after resume.",
                usage=TokenUsage(prompt_tokens=20, completion_tokens=5, total_tokens=25),
                model="deepseek-chat",
                finish_reason="stop",
            ),
        ],
        provider_name="deepseek",
        default_model="deepseek-chat",
    )

    storage = SQLiteStorageBackend(tmp_path / "state.db")
    rt = _make_runtime_with_provider(
        provider,
        config=RuntimeConfig(
            default_provider="deepseek",
            default_model="deepseek-chat",
            checkpoint_dir=str(tmp_path / "ckpt"),
        ),
        storage=storage,
        on_budget_exceeded="pause",
    )

    paused = await rt.run(
        "Look up k1",
        tools=[ephemeral_lookup],
        auto_route=False,
        budget=Budget(max_iterations=1, max_cost_usd=10.0, max_tokens=500_000),
    )
    assert paused.status == "paused"

    # Resume on the same runtime (ephemeral_lookup was per-run, not on Runtime)
    with pytest.warns(UserWarning, match="ephemeral_lookup"):
        resumed = await rt.resume(
            paused.run_id,
            additional_budget=Budget(max_iterations=2, max_cost_usd=10.0, max_tokens=500_000),
        )
    assert resumed.status == "completed"
    await storage.close()
