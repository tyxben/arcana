"""Regression & gap tests for v1.4.0 pre-tag review fixes (4 P0s, 5 P1s, 3 gaps)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

import arcana
from arcana.contracts.lifecycle import LLMResponseEvent, TurnEndEvent
from arcana.contracts.llm import (
    LLMResponse,
    MessageRole,
    StreamChunk,
    TokenUsage,
    ToolCallRequest,
)
from arcana.contracts.permission import (
    PermissionAction,
    PermissionMatch,
    PermissionPolicy,
    PermissionRule,
)
from arcana.contracts.state import AgentState, ExecutionStatus
from arcana.contracts.streaming import StreamEventType
from arcana.contracts.tool import SideEffect
from arcana.contracts.trace import TraceContext
from arcana.gateway.budget import BudgetExceededError
from arcana.memory.run_memory import RunMemoryStore
from arcana.runtime.state_manager import StateManager
from arcana.utils.tokens import _content_text


def _wire_scripted_gateway(runtime: Any, handler: Any) -> None:
    """Bind both ``gateway.generate`` and ``gateway.stream`` to ``handler``."""

    async def _gen(
        request: Any, config: Any, trace_ctx: Any = None, **kwargs: Any
    ) -> LLMResponse:
        return await handler(request, config, trace_ctx)

    async def _stream(request: Any, config: Any, trace_ctx: Any = None, **kwargs: Any):
        resp: LLMResponse = await handler(request, config, trace_ctx)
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

    runtime._gateway.generate = _gen
    runtime._gateway.stream = _stream


def _deny_writes() -> PermissionPolicy:
    return PermissionPolicy(
        rules=[
            PermissionRule(
                id="deny-writes",
                action=PermissionAction.DENY,
                reason="Pool prohibits writes",
                match=PermissionMatch(side_effects=[SideEffect.WRITE]),
            )
        ]
    )


def _ask_writes() -> PermissionPolicy:
    return PermissionPolicy(
        rules=[
            PermissionRule(
                id="ask-writes",
                action=PermissionAction.ASK,
                reason="Pool requires approval for writes",
                match=PermissionMatch(side_effects=[SideEffect.WRITE]),
            )
        ]
    )


# ---------------------------------------------------------------------------
# P0-1: AgentPool permission policy monotonically narrows (never widens)
# ---------------------------------------------------------------------------


class TestP01AgentPoolPermissionNarrowing:
    @pytest.mark.asyncio
    async def test_agent_policy_cannot_widen_pool_deny(self) -> None:
        ran = False

        @arcana.tool(side_effect=SideEffect.WRITE)
        def write_file(data: str) -> str:
            nonlocal ran
            ran = True
            return f"wrote:{data}"

        rt = arcana.Runtime(providers={"deepseek": "sk-test"})
        step = 0

        async def handler(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            nonlocal step
            step += 1
            if step == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="tc1", name="write_file", arguments='{"data":"x"}'
                        )
                    ],
                    model="mock",
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    finish_reason="tool_calls",
                )
            return LLMResponse(
                content="Write was blocked.",
                model="mock",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                finish_reason="stop",
            )

        _wire_scripted_gateway(rt, handler)

        async with rt.collaborate(permission_policy=_deny_writes()) as pool:
            # Agent passes allow-all PermissionPolicy() — MUST NOT bypass pool DENY!
            worker = pool.add(
                "worker",
                tools=[write_file],
                permission_policy=PermissionPolicy(),
            )
            await worker.send("Write x to file.")

        assert ran is False, "Per-agent allow-all policy must NEVER widen pool DENY"

    @pytest.mark.asyncio
    async def test_agent_policy_cannot_bypass_pool_ask(self) -> None:
        ran = False

        @arcana.tool(side_effect=SideEffect.WRITE)
        def write_file(data: str) -> str:
            nonlocal ran
            ran = True
            return f"wrote:{data}"

        rt = arcana.Runtime(providers={"deepseek": "sk-test"})
        step = 0

        async def handler(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            nonlocal step
            step += 1
            if step == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="tc1", name="write_file", arguments='{"data":"x"}'
                        )
                    ],
                    model="mock",
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    finish_reason="tool_calls",
                )
            return LLMResponse(
                content="Needs approval.",
                model="mock",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                finish_reason="stop",
            )

        _wire_scripted_gateway(rt, handler)

        # Pool requires ASK and supplies no approval handler -> must not run silently
        async with rt.collaborate(permission_policy=_ask_writes()) as pool:
            worker = pool.add(
                "worker",
                tools=[write_file],
                permission_policy=PermissionPolicy(),
            )
            await worker.send("Write x.")

        assert ran is False


# ---------------------------------------------------------------------------
# P0-2: AgentPool hierarchical budget cannot escape pool cap
# ---------------------------------------------------------------------------


class TestP02AgentPoolHierarchicalBudget:
    @pytest.mark.asyncio
    async def test_per_agent_large_budget_cannot_escape_pool_token_cap(self) -> None:
        rt = arcana.Runtime(providers={"deepseek": "sk-test"})

        async def handler(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            return LLMResponse(
                content="ok",
                model="mock",
                usage=TokenUsage(
                    prompt_tokens=400,
                    completion_tokens=200,
                    total_tokens=600,
                    cost_estimate=0.01,
                ),
                finish_reason="stop",
            )

        _wire_scripted_gateway(rt, handler)

        async with rt.collaborate(budget=arcana.Budget(max_tokens=1_000)) as pool:
            # Give agent a huge 1M token budget — still bounded by pool's 1k cap!
            greedy = pool.add("greedy", budget=arcana.Budget(max_tokens=1_000_000))
            await greedy.send("first")  # 600 tokens -> pool now 600 / 1000
            await greedy.send("second")  # 600 tokens -> pool now 1200 / 1000
            assert pool._budget_tracker is not None
            assert pool._budget_tracker.tokens_used == 1200

            with pytest.raises(BudgetExceededError):
                await greedy.send("third")

    @pytest.mark.asyncio
    async def test_per_agent_stricter_budget_caps_agent_while_sibling_proceeds(
        self,
    ) -> None:
        rt = arcana.Runtime(providers={"deepseek": "sk-test"})

        async def handler(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            return LLMResponse(
                content="ok",
                model="mock",
                usage=TokenUsage(
                    prompt_tokens=300,
                    completion_tokens=300,
                    total_tokens=600,
                    cost_estimate=0.01,
                ),
                finish_reason="stop",
            )

        _wire_scripted_gateway(rt, handler)

        async with rt.collaborate(budget=arcana.Budget(max_tokens=5_000)) as pool:
            tight = pool.add("tight", budget=arcana.Budget(max_tokens=500))
            sibling = pool.add("sibling")

            await tight.send("first")  # 600 > 500 own cap
            with pytest.raises(BudgetExceededError):
                await tight.send("second")

            # Pool only spent 600 / 5000 so sibling can still run
            res = await sibling.send("still ok")
            assert res.content == "ok"


# ---------------------------------------------------------------------------
# P0-3: ChatSession / AgentPool monotonic turns & recall across sends
# ---------------------------------------------------------------------------


class TestP03ChatSessionMonotonicTurnsAndRecall:
    @pytest.mark.asyncio
    async def test_recall_turn_1_in_second_send_returns_first_send_not_second(
        self,
    ) -> None:
        @arcana.tool()
        def lookup(key: str) -> str:
            return f"VALUE_FOR_{key}_ALPHA"

        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            tools=[lookup],
            config=arcana.RuntimeConfig(cognitive_primitives=["recall", "pin"]),
        )

        phase = 0
        recalled_payload: dict[str, Any] = {}

        async def handler(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            nonlocal phase
            phase += 1
            if phase == 1:
                # send #1 turn 1: call lookup + pin a note
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="s1_t1_c1", name="lookup", arguments='{"key":"S1"}'
                        ),
                        ToolCallRequest(
                            id="s1_t1_pin",
                            name="pin",
                            arguments='{"content":"PINNED_IN_SEND_1","label":"note"}',
                        ),
                    ],
                    model="mock",
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    finish_reason="tool_calls",
                )
            if phase == 2:
                # send #1 turn 2: final reply
                return LLMResponse(
                    content="Send 1 complete.",
                    model="mock",
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    finish_reason="stop",
                )
            if phase == 3:
                # send #2: verify pin from send #1 survived, then call recall(turn=1)
                prompt_text = "\n".join(_content_text(m.content) for m in request.messages)
                assert "PINNED_IN_SEND_1" in prompt_text
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="s2_recall",
                            name="recall",
                            arguments='{"turn":1,"include":"tool_calls"}',
                        )
                    ],
                    model="mock",
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    finish_reason="tool_calls",
                )
            # send #2 second turn: inspect recall result
            recall_msgs = [
                _content_text(m.content)
                for m in request.messages
                if m.tool_call_id == "s2_recall"
            ]
            assert recall_msgs
            recalled_payload.update(json.loads(recall_msgs[0]))
            return LLMResponse(
                content="Recalled send 1 successfully.",
                model="mock",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                finish_reason="stop",
            )

        _wire_scripted_gateway(rt, handler)

        async with rt.collaborate(cognitive_primitives=["recall", "pin"]) as pool:
            agent = pool.add("analyst", tools=[lookup], max_history=2)
            r1 = await agent.send("Fetch S1 and pin a note.")
            assert "Send 1" in r1.content

            r2 = await agent.send("Recall turn 1 from our earlier message.")
            assert "Recalled" in r2.content

        assert recalled_payload["found"] is True
        assert recalled_payload["turn"] == 1
        assert any(
            "VALUE_FOR_S1_ALPHA" in str(m.get("content", ""))
            for m in recalled_payload["messages"]
        )
        # Ensure turn numbers on send #2 messages did NOT reset to 1
        send2_turns = [
            m._turn for m in agent._messages if m.tool_call_id == "s2_recall"
        ]
        assert send2_turns and send2_turns[0] is not None and send2_turns[0] >= 3


# ---------------------------------------------------------------------------
# P0-4: Unpinned content must NOT resurrect after resume
# ---------------------------------------------------------------------------


class TestP04UnpinDoesNotResurrect:
    @pytest.mark.asyncio
    async def test_unpinned_entry_does_not_resurrect_after_checkpoint_and_resume(
        self, tmp_path: Path
    ) -> None:
        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            on_budget_exceeded="pause",
            config=arcana.RuntimeConfig(
                checkpoint_dir=str(tmp_path / "ckpts"),
                checkpoint_interval=1,
                cognitive_primitives=["pin"],
                max_turns=10,
            ),
        )

        step = 0
        pinned_id = ""
        resumed_prompt_seen = ""

        async def phase1_handler(
            request: Any, config: Any, trace_ctx: Any = None
        ) -> LLMResponse:
            nonlocal step, pinned_id
            step += 1
            if step == 1:
                # Turn 1: pin content (periodic checkpoint 1 writes _arcana_pins)
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="tc_pin",
                            name="pin",
                            arguments='{"content":"GHOST_SECRET_PIN","label":"temp"}',
                        )
                    ],
                    model="mock",
                    usage=TokenUsage(prompt_tokens=30, completion_tokens=20, total_tokens=50),
                    finish_reason="tool_calls",
                )
            # Extract pin_id from tool result
            pin_msgs = [
                _content_text(m.content)
                for m in request.messages
                if m.tool_call_id == "tc_pin"
            ]
            pinned_id = json.loads(pin_msgs[0])["pin_id"]
            # Turn 2: unpin it (entries becomes empty!), then exceed budget before turn 3
            return LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(
                        id="tc_unpin",
                        name="unpin",
                        arguments=json.dumps({"pin_id": pinned_id}),
                    )
                ],
                model="mock",
                usage=TokenUsage(prompt_tokens=100, completion_tokens=100, total_tokens=200),
                finish_reason="tool_calls",
            )

        _wire_scripted_gateway(rt, phase1_handler)

        paused = await rt.run(
            "Pin then unpin.",
            budget=arcana.Budget(max_iterations=2),
        )
        assert paused.status == "paused"
        assert step == 2, "Both turn 1 (pin) and turn 2 (unpin) must have executed"

        # Verify persisted snapshot cleared _arcana_pins
        sm = StateManager(checkpoint_dir=str(tmp_path / "ckpts"))
        snap = await sm.load_snapshot(paused.run_id)
        assert snap is not None
        assert "_arcana_pins" not in snap.state.working_memory

        async def phase2_handler(
            request: Any, config: Any, trace_ctx: Any = None
        ) -> LLMResponse:
            nonlocal resumed_prompt_seen
            resumed_prompt_seen = "\n".join(
                _content_text(m.content)
                for m in request.messages
                if m.role == MessageRole.SYSTEM or "[pinned:" in _content_text(m.content)
            )
            return LLMResponse(
                content="Finished cleanly without resurrected pin.",
                model="mock",
                usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                finish_reason="stop",
            )

        _wire_scripted_gateway(rt, phase2_handler)
        resumed = await rt.resume(
            paused.run_id,
            additional_budget=arcana.Budget(max_tokens=5000),
        )
        assert resumed.success is True
        assert "[pinned:" not in resumed_prompt_seen
        assert "GHOST_SECRET_PIN" not in resumed_prompt_seen


# ---------------------------------------------------------------------------
# P1-5: Multilingual tokenization (Russian, Korean, Japanese Kana, Chinese)
# ---------------------------------------------------------------------------


class TestP15MultilingualTokenization:
    def test_russian_korean_japanese_kana_retrieve_with_positive_relevance(self) -> None:
        store = RunMemoryStore()
        store.store("Я предпочитаю использовать Python для бэкенда", importance=0.8)
        store.store("파이썬을 선호합니다 데이터베이스 설계", importance=0.8)
        store.store("データベースとひらがなのテスト設定", importance=0.8)
        store.store("我喜欢用异步框架写服务端", importance=0.8)

        # Russian (pure Cyrillic query)
        ru = store.retrieve("предпочитаю бэкенда")
        assert "бэкенда" in ru

        # Korean (stem without particle matches word with particle 파이썬을!)
        ko = store.retrieve("파이썬")
        assert "파이썬을" in ko

        # Japanese Katakana
        ja_kata = store.retrieve("データベース")
        assert "データベース" in ja_kata

        # Japanese Hiragana
        ja_hira = store.retrieve("ひらがな")
        assert "ひらがな" in ja_hira

        # Chinese
        zh = store.retrieve("异步框架")
        assert "异步框架" in zh


# ---------------------------------------------------------------------------
# P1-6 & P1-7: resume() MCP auto-connect & RUNNING crash checkpoint recovery
# ---------------------------------------------------------------------------


class TestP16AndP17ResumeMCPAndCrashRecovery:
    @pytest.mark.asyncio
    async def test_resume_auto_connects_mcp_before_tool_validation(
        self, tmp_path: Path
    ) -> None:
        from arcana.contracts.mcp import MCPServerConfig

        # Pre-populate a paused checkpoint that bound an MCP tool named "mcp_search"
        sm = StateManager(checkpoint_dir=str(tmp_path / "ckpts"))
        state = AgentState(
            run_id="run-mcp-resume",
            goal="Search via MCP",
            status=ExecutionStatus.PAUSED,
            current_step=1,
            max_steps=5,
            messages=[
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Search via MCP"},
            ],
            working_memory={
                "_arcana_run_config": {
                    "provider": "deepseek",
                    "model_id": "deepseek-chat",
                    "tools": ["mcp_search"],
                }
            },
        )
        await sm.checkpoint(state, TraceContext(run_id=state.run_id), reason="budget_paused")

        @arcana.tool()
        def mcp_search(q: str) -> str:
            return f"mcp_hit:{q}"

        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            mcp_servers=[MCPServerConfig(name="fake", command="echo")],
            config=arcana.RuntimeConfig(checkpoint_dir=str(tmp_path / "ckpts")),
        )

        connect_called = False

        async def fake_connect_mcp() -> list[str]:
            nonlocal connect_called
            connect_called = True
            from arcana.tool_gateway.function_tool import _FunctionToolProvider
            from arcana.tool_gateway.gateway import ToolGateway
            from arcana.tool_gateway.registry import ToolRegistry

            rt._tool_registry = ToolRegistry()
            fn = mcp_search._fn if hasattr(mcp_search, "_fn") else mcp_search
            rt._tool_registry.register(
                _FunctionToolProvider(spec=fn._arcana_tool_spec, func=fn)
            )
            rt._tool_gateway = ToolGateway(registry=rt._tool_registry)
            rt._mcp_client = object()  # type: ignore[assignment]
            return ["mcp_search"]

        rt.connect_mcp = fake_connect_mcp  # type: ignore[method-assign]

        async def handler(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            return LLMResponse(
                content="MCP resumed cleanly.",
                model="mock",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                finish_reason="stop",
            )

        _wire_scripted_gateway(rt, handler)

        res = await rt.resume(
            "run-mcp-resume",
            additional_budget=arcana.Budget(max_tokens=1000),
        )
        assert connect_called is True
        assert res.success is True

    @pytest.mark.asyncio
    async def test_resume_accepts_running_periodic_crash_checkpoint(
        self, tmp_path: Path
    ) -> None:
        sm = StateManager(checkpoint_dir=str(tmp_path / "ckpts"))
        crashed_state = AgentState(
            run_id="run-crashed-running",
            goal="Recover after crash",
            status=ExecutionStatus.RUNNING,
            current_step=2,
            max_steps=6,
            messages=[
                {"role": "system", "content": "Sys"},
                {"role": "user", "content": "Recover after crash"},
            ],
            working_memory={
                "_arcana_run_config": {
                    "provider": "deepseek",
                    "model_id": "deepseek-chat",
                    "max_turns": 6,
                }
            },
        )
        await sm.checkpoint(
            crashed_state, TraceContext(run_id=crashed_state.run_id), reason="interval"
        )

        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            config=arcana.RuntimeConfig(checkpoint_dir=str(tmp_path / "ckpts")),
        )

        async def handler(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            return LLMResponse(
                content="Crash recovered!",
                model="mock",
                usage=TokenUsage(prompt_tokens=15, completion_tokens=10, total_tokens=25),
                finish_reason="stop",
            )

        _wire_scripted_gateway(rt, handler)

        res = await rt.resume(
            "run-crashed-running",
            additional_budget=arcana.Budget(max_tokens=1000),
        )
        assert res.success is True
        assert "Crash recovered!" in str(res.output)


# ---------------------------------------------------------------------------
# P1-8: Version 1.4.0 & executable MetricsHook -> Runtime.on(...) snippet
# ---------------------------------------------------------------------------


class TestP18VersionAndMetricsMigrationSnippet:
    def test_version_is_1_4_0(self) -> None:
        assert arcana.__version__ == "1.4.0"

    @pytest.mark.asyncio
    async def test_metrics_hook_migration_snippet_executes_and_collects_metrics(
        self,
    ) -> None:
        metrics = {"turns": 0, "llm_calls": 0, "tokens": 0, "cost_usd": 0.0}

        def on_llm_response(*, event: LLMResponseEvent) -> None:
            metrics["llm_calls"] += 1

        def on_turn_end(*, event: TurnEndEvent) -> None:
            metrics["turns"] += 1
            metrics["tokens"] += event.turn_tokens
            metrics["cost_usd"] += event.turn_cost_usd

        rt = arcana.Runtime(providers={"deepseek": "sk-test"})
        rt.on("llm_response", on_llm_response)
        rt.on("turn_end", on_turn_end)

        async def handler(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            return LLMResponse(
                content="done",
                model="mock",
                usage=TokenUsage(
                    prompt_tokens=40,
                    completion_tokens=10,
                    total_tokens=50,
                    cost_estimate=0.005,
                ),
                finish_reason="stop",
            )

        _wire_scripted_gateway(rt, handler)
        res = await rt.run("Ping", auto_route=False)
        assert res.success is True
        assert metrics["llm_calls"] == 1
        assert metrics["turns"] == 1
        assert metrics["tokens"] == 50
        assert metrics["cost_usd"] > 0.0


# ---------------------------------------------------------------------------
# Test Gaps: legacy checkpoint compat, post-resume new turn then recall,
# and run() vs stream() structured output parity
# ---------------------------------------------------------------------------


class TestV14GapCoverage:
    @pytest.mark.asyncio
    async def test_legacy_pre_m1_checkpoint_resumes_cleanly(
        self, tmp_path: Path
    ) -> None:
        """Checkpoints from v1.3.x without _turn/_origin_index/_tool_success or
        extended _arcana_run_config keys must still resume cleanly."""
        sm = StateManager(checkpoint_dir=str(tmp_path / "ckpts"))
        legacy_state = AgentState(
            run_id="legacy-v13-run",
            goal="Legacy goal",
            status=ExecutionStatus.PAUSED,
            current_step=1,
            max_steps=5,
            messages=[
                {"role": "system", "content": "Sys"},
                {"role": "user", "content": "Legacy goal"},
                {"role": "assistant", "content": "Thinking..."},
            ],
            working_memory={
                "_arcana_run_config": {
                    "provider": "deepseek",
                    "model_id": "deepseek-chat",
                    "system_prompt": "Sys",
                }
            },
        )
        await sm.checkpoint(
            legacy_state, TraceContext(run_id=legacy_state.run_id), reason="budget_paused"
        )

        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            config=arcana.RuntimeConfig(checkpoint_dir=str(tmp_path / "ckpts")),
        )

        async def handler(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            return LLMResponse(
                content="Legacy resumed OK",
                model="mock",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                finish_reason="stop",
            )

        _wire_scripted_gateway(rt, handler)
        res = await rt.resume(
            "legacy-v13-run",
            additional_budget=arcana.Budget(max_tokens=1000),
        )
        assert res.success is True
        assert "Legacy resumed OK" in str(res.output)

    @pytest.mark.asyncio
    async def test_resume_runs_new_turn_first_then_recalls_pre_pause_turn(
        self, tmp_path: Path
    ) -> None:
        """Regression for the max_turn > 0 bypass bug: after resume, run a brand
        new normal turn FIRST (so max_turn advances), THEN call recall(ref='t1')
        with trace_include_prompt_snapshots=False."""
        secret = "PRE-PAUSE-ALPHA-8821"

        @arcana.tool()
        def fetch(slot: str) -> str:
            if slot == "s1":
                return f"PAYLOAD:{secret}"
            return f"other:{slot}"

        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            tools=[fetch],
            on_budget_exceeded="pause",
            config=arcana.RuntimeConfig(
                checkpoint_dir=str(tmp_path / "ckpts"),
                cognitive_primitives=["recall"],
                trace_include_prompt_snapshots=False,
                max_turns=10,
            ),
        )

        p1 = 0

        async def phase1(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            nonlocal p1
            p1 += 1
            return LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(
                        id=f"p1_{p1}", name="fetch", arguments=json.dumps({"slot": f"s{p1}"})
                    )
                ],
                model="mock",
                usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
                finish_reason="tool_calls",
            )

        _wire_scripted_gateway(rt, phase1)
        paused = await rt.run("Fetch and pause", budget=arcana.Budget(max_tokens=200))
        assert paused.status == "paused"

        p2 = 0
        recalled_text = ""

        async def phase2(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            nonlocal p2, recalled_text
            p2 += 1
            if p2 == 1:
                # First post-resume turn executes a NORMAL tool (advancing max_turn!)
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="p2_normal", name="fetch", arguments='{"slot":"s3"}'
                        )
                    ],
                    model="mock",
                    usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                    finish_reason="tool_calls",
                )
            if p2 == 2:
                # Second post-resume turn calls recall(ref="t1") AFTER max_turn grew
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="p2_recall",
                            name="recall",
                            arguments='{"ref":"t1","include":"tool_calls"}',
                        )
                    ],
                    model="mock",
                    usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                    finish_reason="tool_calls",
                )
            recall_msgs = [
                _content_text(m.content)
                for m in request.messages
                if m.tool_call_id == "p2_recall"
            ]
            recalled_text = recall_msgs[0]
            return LLMResponse(
                content=f"Recovered after new turn: {secret}",
                model="mock",
                usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                finish_reason="stop",
            )

        _wire_scripted_gateway(rt, phase2)
        resumed = await rt.resume(
            paused.run_id, additional_budget=arcana.Budget(max_tokens=5000)
        )
        assert resumed.success is True
        payload = json.loads(recalled_text)
        assert payload["found"] is True
        assert payload["turn"] == 1
        assert any(secret in str(m.get("content", "")) for m in payload["messages"])

    @pytest.mark.asyncio
    async def test_run_and_stream_structured_output_parity(self) -> None:
        class _Verdict(BaseModel):
            ok: bool
            score: int

        rt = arcana.Runtime(providers={"deepseek": "sk-test"})

        async def handler(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            return LLMResponse(
                content='{"ok": true, "score": 99}',
                model="mock",
                usage=TokenUsage(prompt_tokens=15, completion_tokens=10, total_tokens=25),
                finish_reason="stop",
            )

        _wire_scripted_gateway(rt, handler)

        run_res = await rt.run(
            "Return verdict", response_format=_Verdict, auto_route=False
        )
        assert run_res.success is True
        assert isinstance(run_res.parsed, _Verdict)

        events = [
            ev
            async for ev in rt.stream(
                "Return verdict", response_format=_Verdict, auto_route=False
            )
        ]
        done = [e for e in events if e.event_type == StreamEventType.RUN_COMPLETE]
        assert len(done) == 1
        assert done[0].status == "completed"
        assert done[0].metadata["structured_output"] == run_res.parsed.model_dump()
        assert json.loads(done[0].content or "{}") == run_res.parsed.model_dump()
