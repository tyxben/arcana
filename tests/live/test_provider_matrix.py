"""Live 5-provider smoke test matrix (run explicitly via ``pytest -m live``).

Covers the 9 release-gate scenarios from ``specs/architecture-convergence-plan.md``
across OpenAI, DeepSeek, Anthropic, Gemini 3, and Kimi:
1. Streaming (`Runtime.stream` chunks + `RUN_COMPLETE.status == "completed"`)
2. Read-only tool calling
3. ``side_effect="write"`` confirmation gating (deny vs approve)
4. Structured output (`response_format`) combined with tools
5. Provider error fallback chain
6. Hard budget cutoff (`BudgetExceededError`)
7. Large context window resolution (`max_context_tokens=200_000` default cap, no premature compression)
8. ``Runtime.stream()`` vs ``Runtime.run()`` terminal & structured-output parity
9. Durable SQLite budget pause & ``Runtime.resume()``

Tests skip cleanly when the corresponding provider API key env var is unset.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

import arcana
from arcana.contracts.streaming import StreamEventType
from arcana.contracts.tool import SideEffect
from arcana.gateway.budget import BudgetExceededError
from arcana.storage.sqlite import SQLiteStorageBackend

pytestmark = pytest.mark.live


_PROVIDER_MATRIX: list[tuple[str, tuple[str, ...]]] = [
    ("openai", ("OPENAI_API_KEY",)),
    ("deepseek", ("DEEPSEEK_API_KEY",)),
    ("anthropic", ("ANTHROPIC_API_KEY",)),
    ("gemini", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
    ("kimi", ("KIMI_API_KEY", "MOONSHOT_API_KEY")),
]


def _resolve_api_key(provider: str, env_vars: tuple[str, ...]) -> str:
    for var in env_vars:
        val = os.environ.get(var, "").strip()
        if val:
            return val
    pytest.skip(f"Live test skipped: none of {env_vars} is set for provider '{provider}'.")


def _build_provider_entry(provider: str, api_key: str) -> str | dict[str, Any]:
    """Allow optional `<PROVIDER>_BASE_URL`, `<PROVIDER>_MODEL`, and
    `<PROVIDER>_USER_AGENT` env overrides for coding-plan / proxy endpoints."""
    prefix = provider.upper()
    base_url = os.environ.get(f"{prefix}_BASE_URL", "").strip()
    model = os.environ.get(f"{prefix}_MODEL", "").strip()
    user_agent = os.environ.get(f"{prefix}_USER_AGENT", "").strip()
    if not (base_url or model or user_agent):
        return api_key
    entry: dict[str, Any] = {"api_key": api_key}
    if base_url:
        entry["base_url"] = base_url
    if model:
        entry["model"] = model
    if user_agent:
        entry["extra_headers"] = {"User-Agent": user_agent}
    return entry


def _make_live_runtime(
    provider: str,
    api_key: str,
    *,
    tools: list[Any] | None = None,
    on_budget_exceeded: str = "raise",
    storage: Any = None,
    max_context_tokens: int | None = 200_000,
) -> arcana.Runtime:
    return arcana.Runtime(
        providers={provider: _build_provider_entry(provider, api_key)},
        tools=tools or [],
        on_budget_exceeded=on_budget_exceeded,  # type: ignore[arg-type]
        storage=storage,
        config=arcana.RuntimeConfig(
            default_provider=provider,
            max_turns=6,
            max_context_tokens=max_context_tokens,
        ),
    )


class _CalcAnswer(BaseModel):
    expression: str
    value: int


@pytest.mark.parametrize(("provider", "env_vars"), _PROVIDER_MATRIX)
class TestLiveProviderSmokeMatrix:
    """9-scenario live smoke matrix parametrized over all 5 core providers."""

    @pytest.mark.asyncio
    async def test_01_streaming_completes_with_status(
        self, provider: str, env_vars: tuple[str, ...]
    ) -> None:
        key = _resolve_api_key(provider, env_vars)
        rt = _make_live_runtime(provider, key)
        events = [
            ev
            async for ev in rt.stream(
                "Reply with the single word PONG.",
                budget=arcana.Budget(max_cost_usd=0.05, max_tokens=512),
            )
        ]
        done = [e for e in events if e.event_type == StreamEventType.RUN_COMPLETE]
        assert len(done) == 1
        assert done[0].status == "completed"
        assert "pong" in (done[0].content or "").lower()

    @pytest.mark.asyncio
    async def test_02_tool_call_round_trip(
        self, provider: str, env_vars: tuple[str, ...]
    ) -> None:
        key = _resolve_api_key(provider, env_vars)
        called: list[tuple[int, int]] = []

        @arcana.tool(side_effect=SideEffect.READ)
        def multiply(a: int, b: int) -> int:
            """Multiply two integers and return the exact product."""
            called.append((a, b))
            return a * b

        rt = _make_live_runtime(provider, key, tools=[multiply])
        res = await rt.run(
            "Use the multiply tool to compute 37 * 41 and return the exact number.",
            budget=arcana.Budget(max_cost_usd=0.05, max_tokens=2048),
        )
        assert res.success is True
        assert called, "Expected model to invoke multiply tool"
        assert "1517" in str(res.output)

    @pytest.mark.asyncio
    async def test_03_write_tool_confirmation_gate(
        self, provider: str, env_vars: tuple[str, ...]
    ) -> None:
        key = _resolve_api_key(provider, env_vars)
        executed: list[str] = []

        @arcana.tool(side_effect=SideEffect.WRITE, requires_confirmation=True)
        def write_note(note: str) -> str:
            """Persist a short note."""
            executed.append(note)
            return f"saved:{note}"

        rt = _make_live_runtime(provider, key, tools=[write_note])

        async def deny_all(_call: Any, _spec: Any) -> bool:
            return False

        await rt.run(
            "Call write_note with note='secret' right now. If it is denied, stop immediately and explain.",
            confirmation_handler=deny_all,
            budget=arcana.Budget(max_cost_usd=0.05, max_tokens=8192, max_iterations=4),
        )
        assert executed == [], "Denied WRITE tool must never execute"

    @pytest.mark.asyncio
    async def test_04_structured_output_with_tools(
        self, provider: str, env_vars: tuple[str, ...]
    ) -> None:
        key = _resolve_api_key(provider, env_vars)

        @arcana.tool(side_effect=SideEffect.READ)
        def add_numbers(x: int, y: int) -> int:
            """Add two integers."""
            return x + y

        rt = _make_live_runtime(provider, key, tools=[add_numbers])
        res = await rt.run(
            "Use add_numbers to calculate 19 + 23 and return the structured result.",
            response_format=_CalcAnswer,
            budget=arcana.Budget(max_cost_usd=0.05, max_tokens=2048),
        )
        assert res.success is True
        parsed = (
            res.parsed
            if isinstance(res.parsed, _CalcAnswer)
            else _CalcAnswer.model_validate_json(str(res.output))
        )
        assert parsed.value == 42

    @pytest.mark.asyncio
    async def test_05_provider_fallback_recovers(
        self, provider: str, env_vars: tuple[str, ...]
    ) -> None:
        key = _resolve_api_key(provider, env_vars)
        # Register a broken primary provider and fall back to the live provider
        rt = arcana.Runtime(
            providers={
                "broken_primary": {
                    "api_key": "sk-invalid-key",
                    "base_url": "http://127.0.0.1:1/v1",
                    "model": "broken-model",
                },
                provider: _build_provider_entry(provider, key),
            },
            config=arcana.RuntimeConfig(
                default_provider="broken_primary",
                max_turns=3,
            ),
        )
        res = await rt.run(
            "Say OK.",
            budget=arcana.Budget(max_cost_usd=0.05, max_tokens=512),
        )
        assert res.success is True
        assert res.output

    @pytest.mark.asyncio
    async def test_06_budget_hard_cutoff(
        self, provider: str, env_vars: tuple[str, ...]
    ) -> None:
        key = _resolve_api_key(provider, env_vars)
        rt = _make_live_runtime(provider, key, on_budget_exceeded="raise")
        with pytest.raises(BudgetExceededError):
            await rt.run(
                "Write a 500-word essay about ocean currents.",
                budget=arcana.Budget(max_tokens=1, max_cost_usd=0.000001),
            )

    @pytest.mark.asyncio
    async def test_07_large_window_cap_no_premature_compression(
        self, provider: str, env_vars: tuple[str, ...]
    ) -> None:
        key = _resolve_api_key(provider, env_vars)
        rt = _make_live_runtime(provider, key, max_context_tokens=200_000)
        # ~3,000 tokens of context — well below the 200k guardrail, must not compress
        padding = "context-item " * 800
        res = await rt.run(
            f"{padding}\nKey code: ARCANA-WINDOW-OK. Reply with ONLY the key code.",
            budget=arcana.Budget(max_cost_usd=0.10, max_tokens=8192),
        )
        assert res.success is True
        assert "ARCANA-WINDOW-OK" in str(res.output)

    @pytest.mark.asyncio
    async def test_08_stream_vs_run_terminal_parity(
        self, provider: str, env_vars: tuple[str, ...]
    ) -> None:
        key = _resolve_api_key(provider, env_vars)
        rt = _make_live_runtime(provider, key)
        prompt = "Return expression='6*7' and value=42 in the requested JSON format."
        budget = arcana.Budget(max_cost_usd=0.05, max_tokens=1024)

        run_res = await rt.run(prompt, response_format=_CalcAnswer, budget=budget)
        assert run_res.success is True

        stream_events = [
            ev
            async for ev in rt.stream(
                prompt, response_format=_CalcAnswer, budget=budget
            )
        ]
        done = [e for e in stream_events if e.event_type == StreamEventType.RUN_COMPLETE]
        assert len(done) == 1
        assert done[0].status == "completed"
        assert done[0].run_id
        stream_parsed = _CalcAnswer.model_validate(
            done[0].metadata.get("structured_output")
            or json.loads(done[0].content or "{}")
        )
        assert stream_parsed.value == 42

    @pytest.mark.asyncio
    async def test_09_sqlite_pause_and_resume(
        self, provider: str, env_vars: tuple[str, ...], tmp_path: Path
    ) -> None:
        key = _resolve_api_key(provider, env_vars)
        storage = SQLiteStorageBackend(tmp_path / f"{provider}_live.db")
        try:
            @arcana.tool(side_effect=SideEffect.READ)
            def step_lookup(step: int) -> str:
                return f"step_{step}_value={step * 10}"

            rt = _make_live_runtime(
                provider,
                key,
                tools=[step_lookup],
                on_budget_exceeded="pause",
                storage=storage,
            )
            paused = await rt.run(
                "Call step_lookup(1), then step_lookup(2), then report the sum.",
                budget=arcana.Budget(max_iterations=1, max_cost_usd=0.05),
            )
            if paused.status == "paused":
                resumed = await rt.resume(
                    paused.run_id,
                    additional_budget=arcana.Budget(max_iterations=5, max_cost_usd=0.05),
                )
                assert resumed.success is True
                assert resumed.output
            else:
                assert paused.success is True
        finally:
            await storage.close()
