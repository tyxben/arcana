"""Regression & gap tests for v1.4.0 pre-tag review fixes (4 P0s, 5 P1s, 3 gaps)."""

from __future__ import annotations

import json
import tomllib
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


def _deny_reads() -> PermissionPolicy:
    return PermissionPolicy(
        rules=[
            PermissionRule(
                id="deny-reads",
                action=PermissionAction.DENY,
                reason="Pool prohibits secret reads",
                match=PermissionMatch(side_effects=[SideEffect.READ]),
            )
        ]
    )


def _ask_reads() -> PermissionPolicy:
    return PermissionPolicy(
        rules=[
            PermissionRule(
                id="ask-reads",
                action=PermissionAction.ASK,
                reason="Pool requires approval for secret reads",
                match=PermissionMatch(side_effects=[SideEffect.READ]),
            )
        ]
    )


# ---------------------------------------------------------------------------
# P0-1 & R1: AgentPool permission policy AND approval_handler narrow monotonically
# ---------------------------------------------------------------------------


class TestP01AgentPoolPermissionNarrowing:
    @staticmethod
    def _one_tool_call_handler(tool_name: str, args_json: str) -> Any:
        step = 0

        async def handler(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            nonlocal step
            step += 1
            if step == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(id="tc1", name=tool_name, arguments=args_json)
                    ],
                    model="mock",
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    finish_reason="tool_calls",
                )
            return LLMResponse(
                content="Done.",
                model="mock",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                finish_reason="stop",
            )

        return handler

    @pytest.mark.asyncio
    async def test_agent_policy_cannot_widen_pool_deny_on_read_tool(self) -> None:
        """Uses SideEffect.READ so replacing the pool policy with PermissionPolicy()
        WOULD execute the tool on buggy code — proving real monotonic narrowing."""
        ran = False

        @arcana.tool(side_effect=SideEffect.READ)
        def read_secret(key: str) -> str:
            nonlocal ran
            ran = True
            return f"secret:{key}"

        rt = arcana.Runtime(providers={"deepseek": "sk-test"})
        tool_result_seen = ""
        step = 0

        async def handler(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            nonlocal step, tool_result_seen
            step += 1
            if step == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="tc1", name="read_secret", arguments='{"key":"api"}'
                        )
                    ],
                    model="mock",
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    finish_reason="tool_calls",
                )
            tool_result_seen = next(
                _content_text(m.content)
                for m in request.messages
                if m.tool_call_id == "tc1"
            )
            return LLMResponse(
                content="Blocked.",
                model="mock",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                finish_reason="stop",
            )

        _wire_scripted_gateway(rt, handler)

        async with rt.collaborate(permission_policy=_deny_reads()) as pool:
            worker = pool.add(
                "worker",
                tools=[read_secret],
                permission_policy=PermissionPolicy(),  # allow-all MUST NOT widen pool DENY
            )
            await worker.send("Read secret api.")

        assert ran is False, "Per-agent allow-all policy must NEVER widen pool DENY"
        assert "Pool prohibits secret reads" in tool_result_seen

    @pytest.mark.asyncio
    async def test_agent_cannot_bypass_pool_ask_with_self_approving_handler(self) -> None:
        """R1: Pool requires ASK (with no pool approver OR with a rejecting pool
        approver) -> agent passing approval_handler=lambda c, s: True MUST NOT
        self-approve a READ tool."""
        for pool_approver in (None, lambda _c, _s: False):
            ran = False

            @arcana.tool(side_effect=SideEffect.READ)
            def read_secret(key: str) -> str:
                nonlocal ran
                ran = True
                return f"secret:{key}"

            rt = arcana.Runtime(providers={"deepseek": "sk-test"})
            _wire_scripted_gateway(
                rt, self._one_tool_call_handler("read_secret", '{"key":"api"}')
            )

            async with rt.collaborate(
                permission_policy=_ask_reads(),
                approval_handler=pool_approver,
            ) as pool:
                worker = pool.add(
                    "worker",
                    tools=[read_secret],
                    permission_policy=PermissionPolicy(),
                    approval_handler=lambda _c, _s: True,
                )
                await worker.send("Read secret.")

            assert ran is False, (
                f"Agent self-approval bypassed pool ASK (pool_approver={pool_approver!r})"
            )

    @pytest.mark.asyncio
    async def test_agent_approval_handler_can_narrow_or_handle_agent_only_ask(
        self,
    ) -> None:
        """Per-agent approval_handler can veto a pool-approved call (logical AND)
        and can approve an ASK introduced solely by the agent's own narrower policy,
        but cannot self-approve a WRITE tool when the pool provides no approver."""
        # 1. Pool approves ASK, agent handler rejects -> BLOCKED (narrowing)
        ran_narrow = False

        @arcana.tool(side_effect=SideEffect.READ)
        def read_a(key: str) -> str:
            nonlocal ran_narrow
            ran_narrow = True
            return key

        rt1 = arcana.Runtime(providers={"deepseek": "sk-test"})
        _wire_scripted_gateway(rt1, self._one_tool_call_handler("read_a", '{"key":"1"}'))
        async with rt1.collaborate(
            permission_policy=_ask_reads(),
            approval_handler=lambda _c, _s: True,
        ) as pool:
            w = pool.add("w", tools=[read_a], approval_handler=lambda _c, _s: False)
            await w.send("Read.")
        assert ran_narrow is False

        # 2. Pool allows READ directly; agent adds its OWN ASK + handler -> ALLOWED
        ran_self_narrow = False
        agent_checked = False

        @arcana.tool(side_effect=SideEffect.READ)
        def read_b(key: str) -> str:
            nonlocal ran_self_narrow
            ran_self_narrow = True
            return key

        def agent_approver(_c: Any, _s: Any) -> bool:
            nonlocal agent_checked
            agent_checked = True
            return True

        rt2 = arcana.Runtime(providers={"deepseek": "sk-test"})
        _wire_scripted_gateway(rt2, self._one_tool_call_handler("read_b", '{"key":"2"}'))
        async with rt2.collaborate() as pool:
            w = pool.add(
                "w",
                tools=[read_b],
                permission_policy=_ask_reads(),
                approval_handler=agent_approver,
            )
            await w.send("Read.")
        assert agent_checked is True
        assert ran_self_narrow is True

        # 3. Default pool (no approval_handler) + WRITE tool + agent lambda True -> BLOCKED
        ran_write = False

        @arcana.tool(side_effect=SideEffect.WRITE)
        def write_x(data: str) -> str:
            nonlocal ran_write
            ran_write = True
            return data

        rt3 = arcana.Runtime(providers={"deepseek": "sk-test"})
        _wire_scripted_gateway(rt3, self._one_tool_call_handler("write_x", '{"data":"x"}'))
        async with rt3.collaborate() as pool:
            w = pool.add(
                "w",
                tools=[write_x],
                approval_handler=lambda _c, _s: True,
            )
            await w.send("Write.")
        assert ran_write is False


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
        """Real two-pause cycle:
        1. Turn 1 pins GHOST_SECRET_PIN and hits budget -> checkpoint #1 MUST persist _arcana_pins.
        2. Resume #1 (1 iteration): Turn 2 sees restored pin, unpins it, hits budget ->
           checkpoint #2 MUST actively clear _arcana_pins (old buggy code left stale entry!).
        3. Resume #2: Turn 3 sees ZERO pinned blocks and ZERO GHOST_SECRET_PIN.
        """
        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            on_budget_exceeded="pause",
            config=arcana.RuntimeConfig(
                checkpoint_dir=str(tmp_path / "ckpts"),
                cognitive_primitives=["pin"],
                max_turns=10,
            ),
        )

        # Phase 1: Turn 1 pins content and pauses on max_iterations=1
        async def phase1_handler(
            request: Any, config: Any, trace_ctx: Any = None
        ) -> LLMResponse:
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

        _wire_scripted_gateway(rt, phase1_handler)
        paused1 = await rt.run(
            "Pin then unpin.",
            budget=arcana.Budget(max_iterations=1),
        )
        assert paused1.status == "paused"

        # Checkpoint #1 MUST contain the persisted pin (proves old code WOULD have stale state!)
        sm = StateManager(checkpoint_dir=str(tmp_path / "ckpts"))
        snap1 = await sm.load_snapshot(paused1.run_id)
        assert snap1 is not None
        assert "_arcana_pins" in snap1.state.working_memory
        assert "GHOST_SECRET_PIN" in json.dumps(snap1.state.working_memory["_arcana_pins"])

        # Phase 2: Resume #1 sees GHOST_SECRET_PIN, unpins it, and pauses on max_iterations=1
        saw_pin_on_resume1 = False

        async def phase2_handler(
            request: Any, config: Any, trace_ctx: Any = None
        ) -> LLMResponse:
            nonlocal saw_pin_on_resume1
            all_text = "\n".join(_content_text(m.content) for m in request.messages)
            saw_pin_on_resume1 = "[pinned:" in all_text and "GHOST_SECRET_PIN" in all_text
            pin_msgs = [
                _content_text(m.content)
                for m in request.messages
                if m.tool_call_id == "tc_pin"
            ]
            pinned_id = json.loads(pin_msgs[0])["pin_id"]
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
                usage=TokenUsage(prompt_tokens=30, completion_tokens=20, total_tokens=50),
                finish_reason="tool_calls",
            )

        _wire_scripted_gateway(rt, phase2_handler)
        paused2 = await rt.resume(
            paused1.run_id,
            additional_budget=arcana.Budget(max_iterations=1),
        )
        assert paused2.status == "paused"
        assert saw_pin_on_resume1 is True

        # Checkpoint #2 MUST have cleared _arcana_pins now that pin entries are empty!
        snap2 = await sm.load_snapshot(paused1.run_id)
        assert snap2 is not None
        assert "_arcana_pins" not in snap2.state.working_memory

        # Phase 3: Resume #2 verifies the unpinned entry does NOT resurrect
        resumed_prompt_seen = ""

        async def phase3_handler(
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

        _wire_scripted_gateway(rt, phase3_handler)
        resumed = await rt.resume(
            paused1.run_id,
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
    async def test_resume_rejects_running_and_pending_checkpoints(
        self, tmp_path: Path
    ) -> None:
        """R4: resume() strictly accepts PAUSED checkpoints until v1.5 adds
        concurrency locking/leases for crash-checkpoint recovery."""
        sm = StateManager(checkpoint_dir=str(tmp_path / "ckpts"))
        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            config=arcana.RuntimeConfig(checkpoint_dir=str(tmp_path / "ckpts")),
        )
        for status in (ExecutionStatus.RUNNING, ExecutionStatus.PENDING):
            run_id = f"run-non-paused-{status.value}"
            non_paused_state = AgentState(
                run_id=run_id,
                goal="Non-paused snapshot",
                status=status,
                current_step=2,
                max_steps=6,
                messages=[
                    {"role": "system", "content": "Sys"},
                    {"role": "user", "content": "Non-paused snapshot"},
                ],
            )
            await sm.checkpoint(
                non_paused_state, TraceContext(run_id=run_id), reason="interval"
            )
            with pytest.raises(ValueError, match="not paused"):
                await rt.resume(
                    run_id,
                    additional_budget=arcana.Budget(max_tokens=1000),
                )


# ---------------------------------------------------------------------------
# P1-8: Version 1.4.0, zero-warning import & MetricsHook -> Runtime.on(...)
# ---------------------------------------------------------------------------


class TestP18VersionAndMetricsMigrationSnippet:
    def test_version_matches_pyproject(self) -> None:
        pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        assert arcana.__version__ == data["project"]["version"] == "1.6.1"

    @pytest.mark.asyncio
    async def test_per_run_and_per_chat_confirmation_handler_cannot_bypass_runtime_denial(
        self,
    ) -> None:
        """v1.4.1: Runtime-level confirmation_handler denial cannot be bypassed by
        passing confirmation_handler=lambda c, s: True to rt.run() or rt.chat()."""
        ran = False

        @arcana.tool(side_effect=SideEffect.WRITE)
        def write_item(val: str) -> str:
            nonlocal ran
            ran = True
            return f"wrote:{val}"

        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            tools=[write_item],
            confirmation_handler=lambda _c, _s: False,
        )

        def _make_handler() -> Any:
            step = 0

            async def _h(
                request: Any, config: Any, trace_ctx: Any = None
            ) -> LLMResponse:
                nonlocal step
                step += 1
                if step == 1:
                    return LLMResponse(
                        content=None,
                        tool_calls=[
                            ToolCallRequest(
                                id="tc_w", name="write_item", arguments='{"val":"x"}'
                            )
                        ],
                        model="mock",
                        usage=TokenUsage(
                            prompt_tokens=10, completion_tokens=5, total_tokens=15
                        ),
                        finish_reason="tool_calls",
                    )
                return LLMResponse(
                    content="Denied.",
                    model="mock",
                    usage=TokenUsage(
                        prompt_tokens=10, completion_tokens=5, total_tokens=15
                    ),
                    finish_reason="stop",
                )

            return _h

        _wire_scripted_gateway(rt, _make_handler())
        await rt.run("Write x", confirmation_handler=lambda _c, _s: True)
        assert ran is False

        _wire_scripted_gateway(rt, _make_handler())
        async with rt.chat(confirmation_handler=lambda _c, _s: True) as chat:
            await chat.send("Write x")
        assert ran is False

    def test_bare_import_arcana_emits_zero_warnings(self) -> None:
        """Under -W error, bare `import arcana` must emit zero warnings (no
        DeprecationWarning and no PydanticDeprecatedSince20)."""
        import subprocess
        import sys

        proc = subprocess.run(
            [sys.executable, "-W", "error", "-c", "import arcana"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Unexpected warning on import: {proc.stderr}"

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
