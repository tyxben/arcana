"""Tests for Step 2B: AgentPool mechanism sink (per-agent permission narrowing,
per-agent budget cap, and source_agent/bundle_id trace tagging).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

import arcana
from arcana.contracts.llm import (
    LLMRequest,
    LLMResponse,
    ModelConfig,
    StreamChunk,
    TokenUsage,
    ToolCallRequest,
)
from arcana.contracts.permission import PermissionAction, PermissionPolicy, PermissionRule
from arcana.gateway.base import BudgetExceededError, ModelGateway
from arcana.gateway.registry import ModelGatewayRegistry
from arcana.runtime_core import Budget, Runtime, RuntimeConfig
from arcana.trace.reader import TraceReader


class _PoolFakeProvider(ModelGateway):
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
            type="done", finish_reason=resp.finish_reason, usage=resp.usage
        )


def _make_rt(tmp_path: Path, responses: list[LLMResponse]) -> Runtime:
    rt = Runtime(
        providers={"deepseek": "test-key"},
        config=RuntimeConfig(
            default_provider="deepseek",
            default_model="deepseek-chat",
            trace_dir=str(tmp_path / "traces"),
        ),
        trace=True,
    )
    reg = ModelGatewayRegistry()
    reg.register("deepseek", _PoolFakeProvider(responses))
    reg.set_default("deepseek")
    rt._gateway = reg
    return rt


@pytest.mark.asyncio
async def test_agent_pool_per_agent_permission_narrowing_and_bundle_trace(
    tmp_path: Path,
) -> None:
    executed: list[str] = []

    @arcana.tool(description="Dangerous op", side_effect="write")
    def delete_file(path: str) -> str:
        executed.append(path)
        return f"deleted:{path}"

    rt = _make_rt(
        tmp_path,
        [
            LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(
                        id="c1", name="delete_file", arguments='{"path":"/tmp/x"}'
                    )
                ],
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                model="deepseek-chat",
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="Denied, stopped.",
                usage=TokenUsage(prompt_tokens=15, completion_tokens=5, total_tokens=20),
                model="deepseek-chat",
                finish_reason="stop",
            ),
        ],
    )

    allow_all = PermissionPolicy(
        rules=[
            PermissionRule(
                action=PermissionAction.ALLOW,
                tool_pattern="*",
                reason="pool default allow",
            )
        ]
    )
    deny_delete = PermissionPolicy(
        rules=[
            PermissionRule(
                action=PermissionAction.DENY,
                tool_pattern="delete_*",
                reason="read-only worker",
            )
        ]
    )

    async with rt.collaborate(
        bundle_id="pool-b1", permission_policy=allow_all
    ) as pool:
        assert pool.bundle_id == "pool-b1"
        worker = pool.add(
            "worker",
            system="You are a worker.",
            tools=[delete_file],
            permission_policy=deny_delete,
        )
        resp = await worker.send("Delete /tmp/x")
        assert resp.content == "Denied, stopped."
        assert executed == []

    # Trace events must carry both source_agent and bundle_id
    reader = TraceReader(trace_dir=tmp_path / "traces")
    bundle = reader.read_bundle("pool-b1")
    assert bundle is not None
    assert bundle.agents == ["worker"]
    assert len(bundle.runs) == 1
    events = reader.read_events(bundle.runs[0].run_id)
    assert len(events) > 0
    assert all(ev.metadata.get("bundle_id") == "pool-b1" for ev in events)
    assert all(ev.metadata.get("source_agent") == "worker" for ev in events)


@pytest.mark.asyncio
async def test_agent_pool_per_agent_budget_cap(tmp_path: Path) -> None:
    rt = _make_rt(
        tmp_path,
        [
            LLMResponse(
                content="ok",
                usage=TokenUsage(prompt_tokens=500, completion_tokens=500, total_tokens=1000),
                model="deepseek-chat",
                finish_reason="stop",
            ),
            LLMResponse(
                content="never reached",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
                model="deepseek-chat",
                finish_reason="stop",
            ),
        ],
    )

    async with rt.collaborate(budget=Budget(max_tokens=100_000)) as pool:
        tight = pool.add("tight", system="Brief.", budget=Budget(max_tokens=500))
        await tight.send("first")
        with pytest.raises(BudgetExceededError):
            await tight.send("second")
