"""Regression tests for Memory M0 bug fixes (specs/memory-design.md §6):

- G7: Mixed CJK bigram + Latin tokenization in RunMemoryStore.
- G8: Stop storing raw model answer[:300] as facts; narrow user-goal-only
  fact extraction with punctuation boundary, length cap, importance=0.5, and
  metadata["source"] = "user_stated".
- G5: PinState persisted in checkpoints and restored on Runtime.resume().
- G3: Tool-result pruning driven by ToolResult.success (_tool_success) instead
  of brittle substring matching for "error" / "failed".
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from arcana.context.builder import WorkingSetBuilder
from arcana.contracts.context import ContextStrategy, TokenBudget
from arcana.contracts.llm import (
    LLMRequest,
    LLMResponse,
    Message,
    MessageRole,
    ModelConfig,
    StreamChunk,
    TokenUsage,
    ToolCallRequest,
)
from arcana.gateway.base import ModelGateway
from arcana.gateway.registry import ModelGatewayRegistry
from arcana.memory.run_memory import RunMemoryStore
from arcana.runtime._conversation_checkpoint import restore_messages, serialize_messages
from arcana.runtime_core import Budget, Runtime, RuntimeConfig
from arcana.storage.sqlite import SQLiteStorageBackend

# ---------------------------------------------------------------------------
# G7: Chinese + mixed CJK/Latin tokenization & retrieval
# ---------------------------------------------------------------------------


def test_g7_chinese_mixed_tokenization_and_retrieval() -> None:
    store = RunMemoryStore()
    store.store("我喜欢用Python写后端服务", run_id="r1", importance=0.6)
    store.store("今天中午吃了牛肉面", run_id="r2", importance=0.6)

    overlap = store._keyword_overlap(
        "帮我用Python写一个后端接口",
        "我喜欢用Python写后端服务",
    )
    assert overlap > 0.2

    pure_zh_overlap = store._keyword_overlap(
        "帮我写一个后端接口",
        "我喜欢写后端服务",
    )
    assert pure_zh_overlap > 0.0

    retrieved = store.retrieve("帮我用Python写一个后端接口", budget_tokens=40)
    assert "后端服务" in retrieved


# ---------------------------------------------------------------------------
# G8: Stop storing answer[:300]; narrow goal-only extraction
# ---------------------------------------------------------------------------


def test_g8_never_stores_model_answer_as_fact() -> None:
    store = RunMemoryStore()
    store.store_run_result(
        goal="写个二分查找",
        answer="我是一个AI助手，我叫小助手，我喜欢用二分查找，my name is Bot, I prefer C++",
        run_id="r1",
    )
    contents = [f.content for f in store.facts]
    assert not any(c.startswith("Result:") for c in contents)
    assert not any("小助手" in c or "Bot" in c or "C++" in c for c in contents)
    assert any(c == "User asked: 写个二分查找" for c in contents)


@pytest.mark.parametrize(
    ("goal", "expected"),
    [
        ("我叫小明，帮我写个脚本", ["User's name: 小明"]),
        ("我的名字是Alice，请问怎么配置", ["User's name: Alice"]),
        ("My name is Bob, please help me.", ["User's name: Bob"]),
        ("我是想问一下这个函数为什么报错", []),
        ("我用Python写了个脚本但是一直报错，帮我看看", []),
        ("I am happy to help", []),
        ("I like apples and I use vim", []),
        ("我喜欢用Python写后端，帮我看看接口", ["User preference: Python写后端"]),
        ("我习惯用 FastAPI，请给个示例", ["User preference: FastAPI"]),
        ("I prefer TypeScript for frontend work.", ["User preference: TypeScript for frontend work"]),
    ],
)
def test_g8_narrow_goal_fact_extraction(goal: str, expected: list[str]) -> None:
    assert RunMemoryStore._extract_key_facts(goal) == expected


def test_g8_extracted_fact_importance_and_source_metadata() -> None:
    store = RunMemoryStore()
    store.store_run_result(
        goal="我叫小明，我偏好Rust。",
        answer="好的小明，没问题。",
        run_id="r42",
    )
    extracted = [f for f in store.facts if "extracted" in f.tags]
    assert len(extracted) == 2
    for fact in extracted:
        assert fact.importance == 0.5
        assert fact.metadata.get("source") == "user_stated"


# ---------------------------------------------------------------------------
# G3: Structured ToolResult.success pruning (no substring heuristic)
# ---------------------------------------------------------------------------


def test_g3_pruning_uses_structured_tool_success_not_substrings() -> None:
    strategy = ContextStrategy(
        tool_result_staleness_turns=2,
        tool_result_prune_min_utilization=0.0,
    )
    builder = WorkingSetBuilder(
        identity="You are helpful.",
        token_budget=TokenBudget(total_window=128_000),
        strategy=strategy,
    )

    msgs: list[Message] = [Message(role=MessageRole.SYSTEM, content="System.")]
    # Stale turn 1: SUCCESSFUL tool result whose text mentions "error" and "failed"
    msgs.append(Message(role=MessageRole.USER, content="Read error-handling docs"))
    msgs.append(Message(role=MessageRole.ASSISTANT, content="Reading docs"))
    ok_doc = Message(
        role=MessageRole.TOOL,
        content="Guide to error handling and failed login recovery: " + ("x" * 600),
        tool_call_id="ok_err_text",
    )
    ok_doc._tool_success = True
    msgs.append(ok_doc)

    # Stale turn 2: FAILED tool result that does NOT contain "error" or "failed"
    msgs.append(Message(role=MessageRole.USER, content="Call API"))
    msgs.append(Message(role=MessageRole.ASSISTANT, content="Calling API"))
    fail_silent = Message(
        role=MessageRole.TOOL,
        content="HTTP 503 Service Unavailable — upstream timeout " + ("y" * 600),
        tool_call_id="fail_no_word",
    )
    fail_silent._tool_success = False
    msgs.append(fail_silent)

    # Recent turns (protected by staleness window)
    for i in range(3):
        msgs.append(Message(role=MessageRole.USER, content=f"Recent {i}"))
        msgs.append(Message(role=MessageRole.ASSISTANT, content=f"Reply {i}"))
        recent_tool = Message(
            role=MessageRole.TOOL, content="recent ok", tool_call_id=f"rec_{i}"
        )
        recent_tool._tool_success = True
        msgs.append(recent_tool)

    curated = builder.build_conversation_context(msgs, turn=8)
    by_id = {m.tool_call_id: m for m in curated if m.role == MessageRole.TOOL}

    # Successful tool mentioning "error" MUST be pruned
    assert "[arcana:tool-pruned" in str(by_id["ok_err_text"].content)
    # Failed tool WITHOUT "error"/"failed" MUST NOT be pruned
    assert "[arcana:tool-pruned" not in str(by_id["fail_no_word"].content)
    assert "HTTP 503 Service Unavailable" in str(by_id["fail_no_word"].content)


def test_g3_tool_success_survives_checkpoint_round_trip() -> None:
    m_ok = Message(role=MessageRole.TOOL, content="ok", tool_call_id="c1")
    m_ok._tool_success = True
    m_fail = Message(role=MessageRole.TOOL, content="503", tool_call_id="c2")
    m_fail._tool_success = False

    serialized = serialize_messages([m_ok, m_fail])
    restored = restore_messages(serialized)
    assert restored[0]._tool_success is True
    assert restored[1]._tool_success is False


# ---------------------------------------------------------------------------
# G5: PinState persisted in checkpoint and restored on Runtime.resume()
# ---------------------------------------------------------------------------


class _PinScriptedProvider(ModelGateway):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.requests: list[LLMRequest] = []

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


@pytest.mark.asyncio
async def test_g5_pins_survive_budget_pause_and_resume(tmp_path: Path) -> None:
    """Pins created before budget pause must be restored and rendered after resume."""
    provider = _PinScriptedProvider(
        [
            # Turn 1: model calls pin(...) -> pauses after max_iterations=1
            LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(
                        id="p1",
                        name="pin",
                        arguments='{"content": "CRITICAL_INVARIANT: never drop audit logs", "label": "audit-rule"}',
                    )
                ],
                usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                model="deepseek-chat",
                finish_reason="tool_calls",
            ),
            # Turn 2 (after resume): model sees pinned content and completes
            LLMResponse(
                content="Done respecting audit-rule.",
                usage=TokenUsage(prompt_tokens=30, completion_tokens=10, total_tokens=40),
                model="deepseek-chat",
                finish_reason="stop",
            ),
        ]
    )

    storage = SQLiteStorageBackend(tmp_path / "state.db")
    rt = Runtime(
        providers={"deepseek": "test-key"},
        config=RuntimeConfig(
            default_provider="deepseek",
            default_model="deepseek-chat",
            cognitive_primitives=["pin", "recall"],
            checkpoint_dir=str(tmp_path / "ckpt"),
        ),
        storage=storage,
        trace=False,
        on_budget_exceeded="pause",
    )
    reg = ModelGatewayRegistry()
    reg.register("deepseek", provider)
    reg.set_default("deepseek")
    rt._gateway = reg

    paused = await rt.run(
        "Remember the invariant",
        auto_route=False,
        budget=Budget(max_iterations=1, max_cost_usd=10.0, max_tokens=500_000),
    )
    assert paused.status == "paused"

    resumed = await rt.resume(
        paused.run_id,
        additional_budget=Budget(max_iterations=2, max_cost_usd=10.0, max_tokens=500_000),
    )
    assert resumed.status == "completed"
    assert resumed.output == "Done respecting audit-rule."

    # The resumed LLM request must contain the pinned block rendered from restored PinState
    resumed_req_text = "\n".join(str(m.content) for m in provider.requests[-1].messages)
    assert "CRITICAL_INVARIANT: never drop audit logs" in resumed_req_text
    assert "audit-rule" in resumed_req_text

    await storage.close()
