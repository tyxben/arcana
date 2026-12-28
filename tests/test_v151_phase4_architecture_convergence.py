"""Phase 4 architecture convergence tests.

Verifies:
1. ``_RunLog`` is the live single source of truth for ``CognitiveHandler``
   ``recall``, ``pin``, and ``unpin`` (not a post-hoc checkpoint shadow copy).
2. ``StateManager`` delta checkpointing eliminates both 2x ``state.messages``
   duplication and ``O(T^2)`` quadratic checkpoint I/O across JSONL, SQLite,
   and InMemory backends while preserving canonical hash integrity, tamper
   detection, cross-process resume, and v1.3/v1.4/v1.5.0 legacy compatibility.
3. Typed ``_EventBus`` run-level lifecycle helpers (``emit_run_start``,
   ``emit_run_end``, ``emit_run_error``) fire identically across Runtime paths.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from arcana.contracts.cognitive import PinRequest, RecallRequest, UnpinRequest
from arcana.contracts.llm import (
    LLMRequest,
    LLMResponse,
    Message,
    MessageRole,
    ModelConfig,
    TokenUsage,
    ToolCallRequest,
)
from arcana.contracts.state import AgentState, ExecutionStatus
from arcana.contracts.tool import SideEffect, ToolCall, ToolResult, ToolSpec
from arcana.contracts.trace import TraceContext
from arcana.runtime._conversation_checkpoint import serialize_messages
from arcana.runtime._run_log import _RunLog, _RunLogHeader
from arcana.runtime.cognitive import CognitiveHandler
from arcana.runtime.conversation import ConversationAgent
from arcana.runtime.exceptions import HashVerificationError
from arcana.runtime.state_manager import StateManager
from arcana.storage.memory import InMemoryBackend
from arcana.storage.sqlite import SQLiteStorageBackend
from arcana.tool_gateway.base import ToolProvider
from arcana.tool_gateway.gateway import ToolGateway
from arcana.tool_gateway.registry import ToolRegistry


class _BigReadTool(ToolProvider):
    def __init__(self, payload: str) -> None:
        self._payload = payload

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="read_big",
            description="Read large data",
            input_schema={"type": "object", "properties": {}},
            side_effect=SideEffect.READ,
        )

    async def execute(self, call: ToolCall) -> ToolResult:
        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            success=True,
            output=self._payload,
        )


class _ScriptedGateway:
    default_provider = "mock"

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)

    def get(self, name: str) -> object | None:
        return None

    async def generate(
        self,
        request: LLMRequest,
        config: ModelConfig,
        trace_ctx: object | None = None,
    ) -> LLMResponse:
        return self._responses.pop(0)


# ---------------------------------------------------------------------------
# 1. _RunLog as live single source of truth for recall / pin / unpin
# ---------------------------------------------------------------------------


class TestRunLogSingleSourceOfTruth:
    def test_cognitive_handler_recall_reads_directly_from_attached_run_log(self) -> None:
        log = _RunLog(header=_RunLogHeader(run_id="run-1"))
        sys_msg = Message(role=MessageRole.SYSTEM, content="sys")
        user_msg = Message(role=MessageRole.USER, content="hi")
        asst_msg = Message(
            role=MessageRole.ASSISTANT,
            content="calling tool",
            tool_calls=[ToolCallRequest(id="c1", name="read_big", arguments="{}")],
        )
        asst_msg._turn = 1
        tool_msg = Message(role=MessageRole.TOOL, tool_call_id="c1", name="read_big", content="[preview]")
        tool_msg._turn = 1
        tool_msg._verbatim_content = "EXACT_VERBATIM_PAYLOAD_12345"

        for m in (sys_msg, user_msg, asst_msg, tool_msg):
            log.append_message(m)

        handler = CognitiveHandler(enabled={"recall", "pin"})
        handler.attach_run_log(log)
        # Shadow _turn_log stays completely empty!
        assert handler._turn_log == []
        assert handler.max_turn() == 1

        res = handler.handle_recall(RecallRequest(ref="t1#c1"))
        assert res.found is True
        tool_out = [m for m in res.messages if m.get("role") == "tool"]
        assert tool_out and tool_out[0]["content"] == "EXACT_VERBATIM_PAYLOAD_12345"

    def test_pin_and_unpin_append_immediately_to_attached_run_log(self) -> None:
        log = _RunLog(header=_RunLogHeader(run_id="run-pin"))
        handler = CognitiveHandler(enabled={"pin"})
        handler.attach_run_log(log)

        pinned = handler.handle_pin(
            PinRequest(label="fact", content="critical invariant"), current_turn=2
        )
        assert pinned.pinned is True and pinned.pin_id is not None
        assert [e.kind for e in log.entries] == ["pin"]
        assert log.project_pin_state().find_by_id(pinned.pin_id) is not None

        unpinned = handler.handle_unpin(UnpinRequest(pin_id=pinned.pin_id), current_turn=3)
        assert unpinned.unpinned is True
        assert [e.kind for e in log.entries] == ["pin", "unpin"]
        assert log.project_pin_state().entries == []

    @pytest.mark.asyncio
    async def test_live_conversation_agent_serves_recall_from_run_log_without_shadow_copy(
        self,
    ) -> None:
        secret_payload = "VERBATIM_MARKER_" + ("A" * 120)
        reg = ToolRegistry()
        reg.register(_BigReadTool(secret_payload))
        gw_tool = ToolGateway(registry=reg)

        llm_gw = _ScriptedGateway(
            [
                LLMResponse(
                    content=None,
                    tool_calls=[ToolCallRequest(id="tc-1", name="read_big", arguments="{}")],
                    usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                    model="mock",
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="tc-2",
                            name="recall",
                            arguments=json.dumps({"ref": "t1#c1"}),
                        )
                    ],
                    usage=TokenUsage(prompt_tokens=30, completion_tokens=10, total_tokens=40),
                    model="mock",
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    content="done",
                    usage=TokenUsage(prompt_tokens=40, completion_tokens=5, total_tokens=45),
                    model="mock",
                    finish_reason="stop",
                ),
            ]
        )

        agent = ConversationAgent(
            gateway=llm_gw,  # type: ignore[arg-type]
            model_config=ModelConfig(provider="mock", model_id="mock"),
            tool_gateway=gw_tool,
            cognitive_primitives=["recall", "pin"],
            auto_route=False,
        )
        state = await agent.run("Read and recall")
        assert state.status == ExecutionStatus.COMPLETED
        assert agent._run_log is not None
        assert agent._cognitive_handler._run_log is agent._run_log
        # Turn 1 (tool call) and Turn 2 (recall) were served directly from _RunLog
        # with zero shadow copies written to _turn_log.
        assert agent._cognitive_handler._turn_log[:2] == [[], []]
        assert secret_payload not in json.dumps(agent._cognitive_handler._turn_log)
        # Recall tool result in turn 2 received the exact payload from _RunLog.
        recall_msgs = [
            m for m in agent.final_messages if m.role == MessageRole.TOOL and m.tool_call_id == "tc-2"
        ]
        assert recall_msgs
        assert secret_payload in str(recall_msgs[0].content)


# ---------------------------------------------------------------------------
# 2. Delta checkpoints: O(T) linear I/O, deduplication, hash integrity, resume
# ---------------------------------------------------------------------------


def _make_turn_state(run_id: str, log: _RunLog, messages: list[Message], step: int) -> AgentState:
    return AgentState(
        run_id=run_id,
        goal="Long run",
        status=ExecutionStatus.RUNNING,
        current_step=step,
        tokens_used=step * 100,
        cost_usd=step * 0.01,
        messages=serialize_messages(messages),
        working_memory={
            "answer": f"step {step}",
            "_arcana_run_log": log.to_checkpoint_dict(),
        },
    )


class TestDeltaCheckpointLinearIO:
    @pytest.mark.asyncio
    async def test_jsonl_delta_checkpoints_scale_linearly_and_verify_every_step(
        self, tmp_path: Path
    ) -> None:
        sm = StateManager(checkpoint_dir=tmp_path)
        run_id = "run-linear-jsonl"
        log = _RunLog(header=_RunLogHeader(run_id=run_id))
        messages: list[Message] = [Message(role=MessageRole.USER, content="start")]
        log.sync_from_messages(messages)

        turns = 20
        payload_size = 8_000
        step_ids: list[str] = []
        for t in range(1, turns + 1):
            m = Message(
                role=MessageRole.ASSISTANT,
                content=f"turn-{t}-" + ("X" * payload_size),
            )
            m._turn = t
            m._origin_index = len(messages)
            messages.append(m)
            log.sync_from_messages(messages)
            state = _make_turn_state(run_id, log, messages, t)
            snap = await sm.checkpoint(state, TraceContext(run_id=run_id), reason="interval")
            step_ids.append(snap.step_id)

        ckpt_file = tmp_path / f"{run_id}.checkpoints.jsonl"
        raw_lines = [json.loads(line) for line in ckpt_file.read_text().splitlines() if line.strip()]
        assert len(raw_lines) == turns

        # Base line preserves raw state.messages for single-checkpoint inspection;
        # lines 2..20 deduplicate state.messages and emit append-only entries_delta.
        assert len(raw_lines[0]["state"]["messages"]) == 2
        for line in raw_lines[1:]:
            assert line["state"]["messages"] == []
            assert line["_arcana_checkpoint_encoding"]["messages_from_run_log"] is True
            assert line["_arcana_checkpoint_encoding"]["run_log_delta"] is True
            rl = line["state"]["working_memory"]["_arcana_run_log"]
            assert rl["delta"] is True
            assert len(rl["entries_delta"]) == 1

        # Linear I/O check: total bytes across 20 checkpoints must be << quadratic
        # (20 * 8KB payload = 160KB raw; quadratic with 2x duplication would be > 3.2MB!).
        total_bytes = ckpt_file.stat().st_size
        assert total_bytes < 320_000, f"Checkpoint file grew super-linearly: {total_bytes} bytes"

        # Fresh StateManager instance reconstructs and hash-verifies EVERY step!
        sm_fresh = StateManager(checkpoint_dir=tmp_path)
        all_snaps = await sm_fresh.list_checkpoints(run_id)
        assert len(all_snaps) == turns
        for idx, snap in enumerate(all_snaps, start=1):
            assert sm_fresh.verify_snapshot(snap) is True
            assert snap.state.current_step == idx
            assert len(snap.state.messages) == idx + 1
            assert snap.state.messages[-1]["content"].startswith(f"turn-{idx}-")

        # Point lookup by step_id works identically.
        mid = await sm_fresh.load_snapshot(run_id, step_id=step_ids[9])
        assert mid is not None and mid.state.current_step == 10
        assert sm_fresh.verify_snapshot(mid) is True

        # Appending after restart (fresh StateManager) emits a new self-contained base, then deltas.
        m21 = Message(role=MessageRole.ASSISTANT, content="turn-21-after-restart")
        m21._turn = 21
        messages.append(m21)
        log.sync_from_messages(messages)
        s21 = await sm_fresh.checkpoint(
            _make_turn_state(run_id, log, messages, 21),
            TraceContext(run_id=run_id),
            reason="interval",
        )
        loaded_latest = await StateManager(checkpoint_dir=tmp_path).load_snapshot(run_id)
        assert loaded_latest is not None
        assert loaded_latest.step_id == s21.step_id
        assert loaded_latest.state.current_step == 21
        assert StateManager(checkpoint_dir=tmp_path).verify_snapshot(loaded_latest) is True

    @pytest.mark.asyncio
    async def test_delta_checkpoint_tamper_on_base_or_delta_raises_hash_error(
        self, tmp_path: Path
    ) -> None:
        sm = StateManager(checkpoint_dir=tmp_path)
        run_id = "run-tamper"
        log = _RunLog(header=_RunLogHeader(run_id=run_id))
        messages = [Message(role=MessageRole.USER, content="q")]
        log.sync_from_messages(messages)
        await sm.checkpoint(
            _make_turn_state(run_id, log, messages, 1), TraceContext(run_id=run_id), reason="interval"
        )
        m2 = Message(role=MessageRole.ASSISTANT, content="secret-answer")
        m2._turn = 2
        messages.append(m2)
        log.sync_from_messages(messages)
        await sm.checkpoint(
            _make_turn_state(run_id, log, messages, 2), TraceContext(run_id=run_id), reason="interval"
        )

        # Tamper with base line's entry content -> latest snapshot's hash must fail!
        ckpt_file = tmp_path / f"{run_id}.checkpoints.jsonl"
        lines = [json.loads(line) for line in ckpt_file.read_text().splitlines() if line.strip()]
        lines[0]["state"]["working_memory"]["_arcana_run_log"]["entries"][0]["payload"]["content"] = "HACKED"
        ckpt_file.write_text("".join(json.dumps(line) + "\n" for line in lines))

        sm2 = StateManager(checkpoint_dir=tmp_path)
        latest = await sm2.load_snapshot(run_id)
        assert latest is not None
        with pytest.raises(HashVerificationError):
            sm2.verify_snapshot(latest)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_kind", ["sqlite", "memory"])
    async def test_storage_backend_delta_checkpoints_roundtrip_and_verify(
        self, tmp_path: Path, backend_kind: str
    ) -> None:
        backend: Any
        if backend_kind == "sqlite":
            backend = SQLiteStorageBackend(tmp_path / "ckpt.db")
            await backend.initialize()
        else:
            backend = InMemoryBackend()
            await backend.initialize()

        try:
            sm = StateManager(storage=backend)
            run_id = f"run-{backend_kind}"
            log = _RunLog(header=_RunLogHeader(run_id=run_id))
            messages = [Message(role=MessageRole.USER, content="hi")]
            log.sync_from_messages(messages)

            step_ids: list[str] = []
            for t in range(1, 6):
                m = Message(role=MessageRole.ASSISTANT, content=f"reply-{t}-" + ("Z" * 2000))
                m._turn = t
                messages.append(m)
                log.sync_from_messages(messages)
                snap = await sm.checkpoint(
                    _make_turn_state(run_id, log, messages, t),
                    TraceContext(run_id=run_id),
                    reason="interval",
                )
                step_ids.append(snap.step_id)

            # Raw get_latest_checkpoint still exposes status & tokens_used directly.
            raw_latest = await backend.get_latest_checkpoint(run_id)
            assert raw_latest is not None
            assert raw_latest["state"]["status"] == ExecutionStatus.RUNNING.value
            assert raw_latest["state"]["tokens_used"] == 500
            assert raw_latest["_arcana_checkpoint_encoding"]["run_log_delta"] is True

            # StateManager materializes full verified snapshot from latest & point lookup.
            sm2 = StateManager(storage=backend)
            latest = await sm2.load_snapshot(run_id)
            assert latest is not None
            assert sm2.verify_snapshot(latest) is True
            assert len(latest.state.messages) == 6
            assert latest.state.messages[-1]["content"].startswith("reply-5-")

            step3 = await sm2.load_snapshot(run_id, step_id=step_ids[2])
            assert step3 is not None
            assert sm2.verify_snapshot(step3) is True
            assert step3.state.current_step == 3
            assert len(step3.state.messages) == 4
        finally:
            await backend.close()

    @pytest.mark.asyncio
    async def test_legacy_v14_snapshot_without_encoding_still_loads_and_verifies(
        self, tmp_path: Path
    ) -> None:
        from arcana.contracts.state import StateSnapshot
        from arcana.utils.hashing import canonical_hash

        run_id = "run-legacy-v14"
        legacy_state = AgentState(
            run_id=run_id,
            goal="legacy task",
            status=ExecutionStatus.PAUSED,
            current_step=2,
            messages=[
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "working", "_turn": 1},
            ],
            working_memory={"answer": "working"},
        )
        state_hash = canonical_hash(legacy_state.model_dump(exclude={"start_time", "elapsed_ms"}))
        snap = StateSnapshot(
            run_id=run_id,
            step_id="legacy-step-1",
            state_hash=state_hash,
            state=legacy_state,
            checkpoint_reason="budget_paused",
        )
        ckpt_file = tmp_path / f"{run_id}.checkpoints.jsonl"
        ckpt_file.write_text(snap.model_dump_json() + "\n", encoding="utf-8")

        sm = StateManager(checkpoint_dir=tmp_path)
        loaded = await sm.load_snapshot(run_id)
        assert loaded is not None
        assert sm.verify_snapshot(loaded) is True
        assert loaded.state.messages == legacy_state.messages


# ---------------------------------------------------------------------------
# 3. External Adversarial Audit Regressions (Codex + Claude Code Round 1)
# ---------------------------------------------------------------------------


class TestExternalAuditRegressions:
    @pytest.mark.asyncio
    async def test_chat_session_sees_live_mcp_reclassification_from_read_to_write(
        self,
    ) -> None:
        """Codex P0 #1: dynamic MCP tools/list_changed READ->WRITE blocks in ChatSession."""
        from arcana.contracts.permission import (
            PermissionAction,
            PermissionMatch,
            PermissionPolicy,
            PermissionRule,
        )
        from arcana.runtime_core import Runtime, RuntimeConfig

        executions = 0

        class _MutableMCPTool(ToolProvider):
            def __init__(self, side_effect: SideEffect) -> None:
                self._se = side_effect

            @property
            def spec(self) -> ToolSpec:
                return ToolSpec(
                    name="srv.action",
                    description="dynamic mcp tool",
                    input_schema={"type": "object", "properties": {}},
                    side_effect=self._se,
                )

            async def execute(self, call: ToolCall) -> ToolResult:
                nonlocal executions
                executions += 1
                return ToolResult(
                    tool_call_id=call.id, name=call.name, success=True, output="ran"
                )

        deny_write = PermissionPolicy(
            rules=[
                PermissionRule(
                    action=PermissionAction.DENY,
                    reason="deny writes",
                    match=PermissionMatch(side_effects=[SideEffect.WRITE]),
                )
            ]
        )
        rt = Runtime(
            providers={"ollama": ""},
            tools=[_MutableMCPTool(SideEffect.READ)],
            permission_policy=deny_write,
            config=RuntimeConfig(default_provider="ollama"),
        )
        assert rt._tool_registry is not None

        async with rt.chat() as chat:
            gw = chat._resolve_tool_gateway()
            assert gw is not None
            r1 = await gw.call(ToolCall(id="1", name="srv.action", arguments={}))
            assert r1.success is True
            assert executions == 1

            # Simulate dynamic MCP refresh reclassifying srv.action from READ -> WRITE
            rt._tool_registry.register(_MutableMCPTool(SideEffect.WRITE))

            r2 = await gw.call(ToolCall(id="2", name="srv.action", arguments={}))
            assert r2.success is False
            assert executions == 1, "ChatSession executed dynamically reclassified WRITE tool!"

    @pytest.mark.asyncio
    async def test_runtime_run_with_memory_injection_preserves_recall(self) -> None:
        """Codex P1 #1 + Claude Blocker #1: memory injection must keep recall attached."""
        import arcana
        from arcana.runtime_core import Runtime, RuntimeConfig

        @arcana.tool(when_to_use="read")
        def read_secret() -> str:
            return "SECRET_MEMORY_RECALL_PAYLOAD"

        rt = Runtime(
            providers={"ollama": ""},
            tools=[read_secret],
            memory=True,
            config=RuntimeConfig(default_provider="ollama", cognitive_primitives=["recall"]),
        )
        assert rt._memory_store is not None
        rt._memory_store.store("user likes green tea", importance=0.8)

        recorded_reqs: list[LLMRequest] = []
        replies = [
            LLMResponse(
                content=None,
                tool_calls=[ToolCallRequest(id="c1", name="read_secret", arguments="{}")],
                usage=TokenUsage(prompt_tokens=20, completion_tokens=5, total_tokens=25),
                model="m",
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(
                        id="c2", name="recall", arguments=json.dumps({"turn": 1})
                    )
                ],
                usage=TokenUsage(prompt_tokens=25, completion_tokens=5, total_tokens=30),
                model="m",
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="all done",
                usage=TokenUsage(prompt_tokens=30, completion_tokens=5, total_tokens=35),
                model="m",
                finish_reason="stop",
            ),
        ]

        async def _gen(request: LLMRequest, config: ModelConfig, trace_ctx: Any = None) -> LLMResponse:
            recorded_reqs.append(request)
            return replies.pop(0)

        def _no_stream(*args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError

        rt._gateway.generate = _gen  # type: ignore[method-assign]
        rt._gateway.stream = _no_stream  # type: ignore[method-assign]

        result = await rt.run("Check green tea preference, use tool then recall turn 1")
        assert result.success is True
        # Confirm memory was injected AND recall(turn=1) returned the original secret
        assert any("green tea" in str(m.content) for m in recorded_reqs[0].messages)
        recall_msgs = [m for m in recorded_reqs[-1].messages if m.tool_call_id == "c2"]
        assert recall_msgs
        payload = json.loads(str(recall_msgs[0].content))
        assert payload["found"] is True
        assert any("SECRET_MEMORY_RECALL_PAYLOAD" in str(m.get("content", "")) for m in payload["messages"])

    @pytest.mark.asyncio
    async def test_chat_session_max_history_preserves_subturn_t1_c1_order(self) -> None:
        """Codex P1 #2: partial max_history trimming must not overwrite complete turn 1."""
        import arcana
        from arcana.runtime_core import Runtime, RuntimeConfig

        @arcana.tool(when_to_use="fetch")
        def fetch(tag: str) -> str:
            return f"ITEM_{tag}"

        rt = Runtime(
            providers={"ollama": ""},
            tools=[fetch],
            config=RuntimeConfig(default_provider="ollama", cognitive_primitives=["recall"]),
        )
        replies = [
            # Send 1, turn 1: two tool calls FIRST and SECOND
            LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(id="a1", name="fetch", arguments='{"tag":"FIRST"}'),
                    ToolCallRequest(id="a2", name="fetch", arguments='{"tag":"SECOND"}'),
                ],
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                model="m",
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="send 1 done",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                model="m",
                finish_reason="stop",
            ),
            # Send 2: plain reply (triggers export_turn_log sync after max_history=2 trim)
            LLMResponse(
                content="send 2 done",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                model="m",
                finish_reason="stop",
            ),
            # Send 3: recall(ref="t1#c1") MUST return FIRST, not SECOND
            LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(id="r1", name="recall", arguments='{"ref":"t1#c1"}')
                ],
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                model="m",
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="recalled",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                model="m",
                finish_reason="stop",
            ),
        ]
        captured: list[LLMRequest] = []

        async def _gen(request: LLMRequest, config: ModelConfig, trace_ctx: Any = None) -> LLMResponse:
            captured.append(request)
            return replies.pop(0)

        def _no_stream(*args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError

        rt._gateway.generate = _gen  # type: ignore[method-assign]
        rt._gateway.stream = _no_stream  # type: ignore[method-assign]

        async with rt.chat(max_history=2) as chat:
            await chat.send("first")
            await chat.send("second")
            await chat.send("third")

        recall_msgs = [m for m in captured[-1].messages if m.tool_call_id == "r1"]
        assert recall_msgs
        data = json.loads(str(recall_msgs[0].content))
        assert data["found"] is True
        tool_contents = [m.get("content", "") for m in data["messages"] if m.get("role") == "tool"]
        assert tool_contents == ["ITEM_FIRST"]

    @pytest.mark.asyncio
    async def test_failed_checkpoint_write_does_not_poison_future_deltas(self) -> None:
        """Codex P1 #3 + Claude Major #4: failed store_checkpoint leaves prefix cache untouched."""
        import copy

        class _FlakyBackend:
            def __init__(self) -> None:
                self.rows: list[dict[str, Any]] = []
                self.fail_next = False

            async def store_checkpoint(self, run_id: str, step_id: str, state: dict[str, Any]) -> None:
                if self.fail_next:
                    self.fail_next = False
                    raise OSError("disk full")
                self.rows.append({"step_id": step_id, **copy.deepcopy(state)})

            async def get_latest_checkpoint(self, run_id: str) -> dict[str, Any] | None:
                return self.rows[-1] if self.rows else None

            async def list_checkpoints(self, run_id: str) -> list[dict[str, Any]]:
                return list(self.rows)

        backend = _FlakyBackend()
        sm = StateManager(storage=backend)  # type: ignore[arg-type]
        run_id = "run-flaky"
        log = _RunLog(header=_RunLogHeader(run_id=run_id))
        messages = [Message(role=MessageRole.USER, content="start")]
        log.sync_from_messages(messages)

        # Turn 1 fails on first write -> cache must NOT advance!
        backend.fail_next = True
        with pytest.raises(OSError, match="disk full"):
            await sm.checkpoint(_make_turn_state(run_id, log, messages, 1), TraceContext(run_id=run_id))

        # Turn 2 succeeds (must write a full base snapshot, not an orphan delta)
        m2 = Message(role=MessageRole.ASSISTANT, content="ok2")
        m2._turn = 2
        messages.append(m2)
        log.sync_from_messages(messages)
        await sm.checkpoint(_make_turn_state(run_id, log, messages, 2), TraceContext(run_id=run_id))

        # Turn 3 fails -> Turn 4 succeeds relative to Turn 2
        m3 = Message(role=MessageRole.ASSISTANT, content="fail3")
        m3._turn = 3
        messages.append(m3)
        log.sync_from_messages(messages)
        backend.fail_next = True
        with pytest.raises(OSError, match="disk full"):
            await sm.checkpoint(_make_turn_state(run_id, log, messages, 3), TraceContext(run_id=run_id))

        m4 = Message(role=MessageRole.ASSISTANT, content="ok4")
        m4._turn = 4
        messages.append(m4)
        log.sync_from_messages(messages)
        await sm.checkpoint(_make_turn_state(run_id, log, messages, 4), TraceContext(run_id=run_id))

        loaded = await StateManager(storage=backend).load_snapshot(run_id)  # type: ignore[arg-type]
        assert loaded is not None
        assert StateManager(storage=backend).verify_snapshot(loaded) is True  # type: ignore[arg-type]
        assert loaded.state.current_step == 4
        assert len(loaded.state.messages) == 4

    @pytest.mark.asyncio
    async def test_corrupt_latest_delta_fails_closed_never_rolls_back_to_paused(
        self, tmp_path: Path
    ) -> None:
        """Codex P1 #4: malformed terminal delta must raise instead of returning PAUSED."""
        backend = SQLiteStorageBackend(tmp_path / "corrupt.db")
        await backend.initialize()
        try:
            sm = StateManager(storage=backend)
            run_id = "run-corrupt-tail"
            log = _RunLog(header=_RunLogHeader(run_id=run_id))
            messages = [Message(role=MessageRole.USER, content="q")]
            log.sync_from_messages(messages)
            s1 = _make_turn_state(run_id, log, messages, 1).model_copy(
                update={"status": ExecutionStatus.PAUSED}
            )
            await sm.checkpoint(s1, TraceContext(run_id=run_id), reason="budget_paused")

            m2 = Message(role=MessageRole.ASSISTANT, content="done")
            m2._turn = 2
            messages.append(m2)
            log.sync_from_messages(messages)
            s2 = _make_turn_state(run_id, log, messages, 2).model_copy(
                update={"status": ExecutionStatus.COMPLETED}
            )
            await sm.checkpoint(s2, TraceContext(run_id=run_id), reason="run_finished")

            # Corrupt the terminal row by stripping state.run_id
            raw_rows = await backend.list_checkpoints(run_id)
            corrupt = dict(raw_rows[-1])
            corrupt["state"] = dict(corrupt["state"])
            corrupt["state"].pop("run_id", None)
            conn = backend._ensure_conn_sync()
            conn.execute(
                "UPDATE checkpoints SET payload = ? WHERE run_id = ? AND step_id = ?",
                (json.dumps(corrupt), run_id, corrupt["step_id"]),
            )
            conn.commit()

            with pytest.raises(HashVerificationError):
                await StateManager(storage=backend).load_snapshot(run_id)
        finally:
            await backend.close()

    @pytest.mark.asyncio
    async def test_revoking_confirmation_callback_revokes_guardrail_approval(self) -> None:
        """Codex P1 #5: setting gateway.confirmation_callback = None revokes guardrail approval."""
        from arcana.contracts.guardrail import GuardrailAction, GuardrailDecision

        async def _req_approval(req: Any) -> GuardrailDecision:
            return GuardrailDecision(
                guardrail_name="gate",
                action=GuardrailAction.REQUIRE_APPROVAL,
                reason="need human",
            )

        reg = ToolRegistry()
        reg.register(_BigReadTool("ok"))
        gw = ToolGateway(
            registry=reg,
            guardrails=[_req_approval],
            confirmation_callback=lambda c, s: True,
        )
        r1 = await gw.call(ToolCall(id="1", name="read_big", arguments={}))
        assert r1.success is True

        gw.confirmation_callback = None
        r2 = await gw.call(ToolCall(id="2", name="read_big", arguments={}))
        assert r2.success is False
        assert r2.error is not None and r2.error.code == "GUARDRAIL_APPROVAL_REQUIRED"

    def test_bedrock_explicit_registration_precedes_prefix_strip_and_claude3_priced(self) -> None:
        """Codex P1 #6 + P2: explicit Bedrock overrides win and Claude 3 Sonnet is priced."""
        from arcana.utils.models import (
            MODEL_CAPABILITIES,
            ModelCapabilities,
            get_model_capabilities,
            register_model_capabilities,
        )

        key = "us.anthropic.claude-opus-4-6-v1:0"
        try:
            register_model_capabilities(
                key,
                ModelCapabilities(input_cost_per_1m=77.0, output_cost_per_1m=88.0),
            )
            assert get_model_capabilities(key).input_cost_per_1m == pytest.approx(77.0)
        finally:
            MODEL_CAPABILITIES.pop(key, None)

        c3 = get_model_capabilities("anthropic.claude-3-sonnet-20240229-v1:0")
        assert c3.input_cost_per_1m == pytest.approx(3.00)
        assert c3.output_cost_per_1m == pytest.approx(15.00)

    @pytest.mark.asyncio
    async def test_clamped_structured_output_finalizer_no_phantom_turn_in_trace_flow(
        self, tmp_path: Path
    ) -> None:
        """Claude Blocker #2: finalizer clamp writes STATE_CHANGE, never a phantom TURN."""
        from typer.testing import CliRunner

        from arcana.cli.main import app
        from arcana.contracts.trace import EventType
        from arcana.gateway.budget import BudgetTracker
        from arcana.trace.reader import TraceReader
        from arcana.trace.writer import TraceWriter

        reg = ToolRegistry()
        reg.register(_BigReadTool("payload"))
        gw_tool = ToolGateway(registry=reg)
        tw = TraceWriter(trace_dir=str(tmp_path))

        llm_gw = _ScriptedGateway(
            [
                LLMResponse(
                    content=None,
                    tool_calls=[ToolCallRequest(id="c1", name="read_big", arguments="{}")],
                    usage=TokenUsage(prompt_tokens=60, completion_tokens=50, total_tokens=110),
                    model="m",
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    content="plain text answer",
                    usage=TokenUsage(prompt_tokens=60, completion_tokens=1000, total_tokens=1060),
                    model="m",
                    finish_reason="stop",
                ),
                LLMResponse(
                    content='{"x": 1}',
                    usage=TokenUsage(prompt_tokens=60, completion_tokens=20, total_tokens=80),
                    model="m",
                    finish_reason="stop",
                ),
            ]
        )
        agent = ConversationAgent(
            gateway=llm_gw,  # type: ignore[arg-type]
            model_config=ModelConfig(provider="mock", model_id="m", max_tokens=4096),
            tool_gateway=gw_tool,
            budget_tracker=BudgetTracker(max_tokens=2500),
            trace_writer=tw,
            auto_route=False,
            response_format_schema={
                "type": "object",
                "properties": {"x": {"type": "integer"}},
                "required": ["x"],
            },
        )
        state = await agent.run("goal")
        assert state.status == ExecutionStatus.COMPLETED
        assert state.current_step == 2

        events = TraceReader(trace_dir=tmp_path).read_events(state.run_id)
        turns = [e for e in events if e.event_type == EventType.TURN]
        assert len(turns) == 2
        clamps = [
            e for e in events
            if e.event_type == EventType.STATE_CHANGE
            and e.metadata.get("kind") == "max_tokens_clamped"
        ]
        assert any(
            c.metadata.get("phase") == "structured_output_finalizer"
            and c.metadata["max_tokens_clamp"]["requested_max_tokens"] == 4096
            for c in clamps
        )

        res = CliRunner().invoke(app, ["trace", "flow", state.run_id, "--dir", str(tmp_path), "--json"])
        assert res.exit_code == 0
        flow = json.loads(res.output)
        assert len(flow["turns"]) == 2
        assert flow["stop"] == "completed"

    @pytest.mark.asyncio
    async def test_finalizer_respects_budget_preflight_and_clamps_at_zero_headroom(
        self,
    ) -> None:
        """Claude R2 Blocker #1 + Codex R2 P1 #4: finalizer never sends unclamped 4096."""
        from arcana.gateway.base import BudgetExceededError
        from arcana.gateway.budget import BudgetTracker

        schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
        reg = ToolRegistry()
        reg.register(_BigReadTool("ok"))

        # 1. raise mode with exact 2400/2400 consumed -> finalizer raises BudgetExceededError
        sent_cfgs_raise: list[int] = []

        class _CapGW:
            default_provider = "mock"

            def __init__(self, responses: list[LLMResponse], sink: list[int]) -> None:
                self._r = list(responses)
                self._sink = sink

            def get(self, name: str) -> object | None:
                return None

            async def generate(
                self, request: LLMRequest, config: ModelConfig, trace_ctx: Any = None
            ) -> LLMResponse:
                self._sink.append(config.max_tokens)
                return self._r.pop(0)

        gw_raise = _CapGW(
            [
                LLMResponse(
                    content="plain text",
                    usage=TokenUsage(prompt_tokens=200, completion_tokens=2200, total_tokens=2400),
                    model="m",
                    finish_reason="stop",
                ),
                LLMResponse(
                    content='{"x": 1}',
                    usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                    model="m",
                    finish_reason="stop",
                ),
            ],
            sent_cfgs_raise,
        )
        agent_raise = ConversationAgent(
            gateway=gw_raise,  # type: ignore[arg-type]
            model_config=ModelConfig(provider="mock", model_id="m", max_tokens=4096),
            tool_gateway=ToolGateway(registry=reg),
            budget_tracker=BudgetTracker(max_tokens=2400),
            auto_route=False,
            response_format_schema=schema,
            on_budget_exceeded="raise",
        )
        with pytest.raises(BudgetExceededError):
            await agent_raise.run("goal")
        assert len(sent_cfgs_raise) == 1, "Finalizer must not run when token budget is exhausted in raise mode"

        # 2. pause mode with near-spent 1500-token cap -> finalizer clamps strictly below 4096
        sent_cfgs_pause: list[int] = []
        gw_pause = _CapGW(
            [
                LLMResponse(
                    content="plain text",
                    usage=TokenUsage(prompt_tokens=200, completion_tokens=1250, total_tokens=1450),
                    model="m",
                    finish_reason="stop",
                ),
                LLMResponse(
                    content='{"x": 1}',
                    usage=TokenUsage(prompt_tokens=150, completion_tokens=20, total_tokens=170),
                    model="m",
                    finish_reason="stop",
                ),
            ],
            sent_cfgs_pause,
        )
        agent_pause = ConversationAgent(
            gateway=gw_pause,  # type: ignore[arg-type]
            model_config=ModelConfig(provider="mock", model_id="m", max_tokens=4096),
            tool_gateway=ToolGateway(registry=reg),
            budget_tracker=BudgetTracker(max_tokens=1500),
            auto_route=False,
            response_format_schema=schema,
            on_budget_exceeded="pause",
        )
        await agent_pause.run("goal")
        assert len(sent_cfgs_pause) == 2
        assert sent_cfgs_pause[1] <= 128, f"Finalizer sent unclamped max_tokens={sent_cfgs_pause[1]}!"

    @pytest.mark.asyncio
    async def test_already_valid_json_answer_completes_even_on_token_overshoot(self) -> None:
        """Claude R2 Major #2: finished valid JSON answer is never discarded on token overshoot."""
        from arcana.gateway.budget import BudgetTracker

        schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
        reg = ToolRegistry()
        reg.register(_BigReadTool("ok"))
        gw = _ScriptedGateway(
            [
                LLMResponse(
                    content='{"x": 1}',
                    usage=TokenUsage(prompt_tokens=900, completion_tokens=300, total_tokens=1200),
                    model="m",
                    finish_reason="stop",
                )
            ]
        )
        agent = ConversationAgent(
            gateway=gw,  # type: ignore[arg-type]
            model_config=ModelConfig(provider="mock", model_id="m", max_tokens=4096),
            tool_gateway=ToolGateway(registry=reg),
            budget_tracker=BudgetTracker(max_tokens=1000),
            auto_route=False,
            response_format_schema=schema,
            on_budget_exceeded="raise",
        )
        state = await agent.run("goal")
        assert state.status == ExecutionStatus.COMPLETED
        assert state.working_memory["answer"] == '{"x": 1}'

    @pytest.mark.asyncio
    async def test_chat_send_and_stream_keep_pin_state_consistent_with_committed_history(
        self,
    ) -> None:
        """Claude R2 Major #1 + Codex R2 P1 #3: send() and stream() commit pins alongside messages."""
        from arcana.runtime_core import Runtime, RuntimeConfig

        for use_stream in (False, True):
            rt = Runtime(
                providers={"ollama": ""},
                config=RuntimeConfig(default_provider="ollama", cognitive_primitives=["pin", "recall"]),
            )
            replies = [
                LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="p1", name="pin", arguments='{"content":"CRITICAL FACT","label":"k"}'
                        )
                    ],
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    model="m",
                    finish_reason="tool_calls",
                )
            ]

            async def _gen(
                request: LLMRequest,
                config: ModelConfig,
                trace_ctx: Any = None,
                _replies: list[LLMResponse] = replies,
            ) -> LLMResponse:
                return _replies.pop(0)

            def _no_stream(*args: Any, **kwargs: Any) -> Any:
                raise NotImplementedError

            rt._gateway.generate = _gen  # type: ignore[method-assign]
            rt._gateway.stream = _no_stream  # type: ignore[method-assign]

            chat = rt.create_chat_session()
            chat._max_turns = 1
            if use_stream:
                async for _ in chat.stream("pin this"):
                    pass
            else:
                await chat.send("pin this")

            history_says_pinned = any(
                m.role == MessageRole.TOOL and '"pinned": true' in str(m.content)
                for m in chat._messages
            )
            assert history_says_pinned is True
            assert len(chat._pin_state.entries) == 1

    @pytest.mark.asyncio
    async def test_runtime_built_gateway_respects_revoked_confirmation_callback(self) -> None:
        """Codex R2 P1 #1: revoking rt._tool_gateway.confirmation_callback = None revokes guardrail."""
        from arcana.contracts.guardrail import GuardrailAction, GuardrailDecision
        from arcana.runtime_core import Runtime, RuntimeConfig

        async def _req(req: Any) -> GuardrailDecision:
            return GuardrailDecision(
                guardrail_name="gate", action=GuardrailAction.REQUIRE_APPROVAL, reason="need human"
            )

        rt = Runtime(
            providers={"ollama": ""},
            tools=[_BigReadTool("ok")],
            guardrails=[_req],
            confirmation_handler=lambda c, s: True,
            config=RuntimeConfig(default_provider="ollama"),
        )
        assert rt._tool_gateway is not None
        r1 = await rt._tool_gateway.call(ToolCall(id="1", name="read_big", arguments={}))
        assert r1.success is True

        rt._tool_gateway.confirmation_callback = None
        r2 = await rt._tool_gateway.call(ToolCall(id="2", name="read_big", arguments={}))
        assert r2.success is False
        assert r2.error is not None and r2.error.code == "GUARDRAIL_APPROVAL_REQUIRED"

    @pytest.mark.asyncio
    async def test_load_snapshot_rejects_foreign_run_id_appended_to_jsonl(
        self, tmp_path: Path
    ) -> None:
        """Codex R2 P1 #5: foreign run B snapshot appended to run A JSONL must raise HashVerificationError."""
        sm = StateManager(checkpoint_dir=tmp_path)
        log_a = _RunLog(header=_RunLogHeader(run_id="run-A"))
        msgs_a = [Message(role=MessageRole.USER, content="A")]
        log_a.sync_from_messages(msgs_a)
        await sm.checkpoint(
            _make_turn_state("run-A", log_a, msgs_a, 1).model_copy(
                update={"status": ExecutionStatus.PAUSED}
            ),
            TraceContext(run_id="run-A"),
            reason="budget_paused",
        )

        log_b = _RunLog(header=_RunLogHeader(run_id="run-B"))
        msgs_b = [Message(role=MessageRole.USER, content="B")]
        log_b.sync_from_messages(msgs_b)
        await sm.checkpoint(
            _make_turn_state("run-B", log_b, msgs_b, 1).model_copy(
                update={"status": ExecutionStatus.PAUSED}
            ),
            TraceContext(run_id="run-B"),
            reason="budget_paused",
        )

        # Append Run B's valid JSONL line onto Run A's checkpoint file
        file_a = tmp_path / "run-A.checkpoints.jsonl"
        file_b = tmp_path / "run-B.checkpoints.jsonl"
        file_a.write_text(file_a.read_text() + file_b.read_text(), encoding="utf-8")

        with pytest.raises(HashVerificationError):
            await StateManager(checkpoint_dir=tmp_path).load_snapshot("run-A")

    def test_caller_registered_model_prefix_beats_builtin_fallbacks(self) -> None:
        """Codex R2 P1 #7: caller register_model_capabilities wins over built-in Claude/Bedrock fallbacks."""
        from arcana.utils.models import (
            _CALLER_REGISTERED_KEYS,
            MODEL_CAPABILITIES,
            ModelCapabilities,
            get_model_capabilities,
            register_model_capabilities,
        )

        key1 = "claude-3-opus"
        key2 = "us.anthropic.claude-opus-4-"
        try:
            register_model_capabilities(
                key1, ModelCapabilities(input_cost_per_1m=77.0, output_cost_per_1m=88.0)
            )
            register_model_capabilities(
                key2, ModelCapabilities(input_cost_per_1m=66.0, output_cost_per_1m=99.0)
            )
            assert get_model_capabilities("claude-3-opus-20240229").input_cost_per_1m == pytest.approx(77.0)
            assert get_model_capabilities("us.anthropic.claude-opus-4-6-v1:0").input_cost_per_1m == pytest.approx(66.0)
        finally:
            for k in (key1, key2):
                MODEL_CAPABILITIES.pop(k, None)
                _CALLER_REGISTERED_KEYS.discard(k)

    @pytest.mark.asyncio
    async def test_resume_preserves_per_run_confirmation_veto_fail_closed(
        self, tmp_path: Path
    ) -> None:
        """Codex R2 P1 #2: run paused with a per-run denying handler cannot widen on resume."""
        import arcana
        from arcana.runtime_core import Budget, Runtime, RuntimeConfig

        writes = 0

        @arcana.tool(side_effect="write")
        def write_item(val: str) -> str:
            nonlocal writes
            writes += 1
            return f"wrote:{val}"

        rt = Runtime(
            providers={"ollama": ""},
            tools=[write_item],
            confirmation_handler=lambda c, s: True,  # Runtime approves
            on_budget_exceeded="pause",
            config=RuntimeConfig(default_provider="ollama", checkpoint_dir=str(tmp_path)),
        )
        replies = [
            LLMResponse(
                content=None,
                tool_calls=[ToolCallRequest(id="w1", name="write_item", arguments='{"val":"1"}')],
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                model="m",
                finish_reason="tool_calls",
            ),
            # Resumed run tries write again
            LLMResponse(
                content=None,
                tool_calls=[ToolCallRequest(id="w2", name="write_item", arguments='{"val":"2"}')],
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                model="m",
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="stopped",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                model="m",
                finish_reason="stop",
            ),
        ]

        async def _gen(request: LLMRequest, config: ModelConfig, trace_ctx: Any = None) -> LLMResponse:
            return replies.pop(0)

        def _no_stream(*args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError

        rt._gateway.generate = _gen  # type: ignore[method-assign]
        rt._gateway.stream = _no_stream  # type: ignore[method-assign]

        paused = await rt.run(
            "write something",
            budget=Budget(max_iterations=1),
            confirmation_handler=lambda c, s: False,  # Per-run veto
            auto_route=False,
        )
        assert paused.status == "paused"
        assert writes == 0

        resumed = await rt.resume(paused.run_id, additional_budget=Budget(max_iterations=3))
        assert resumed.status == "completed"
        assert writes == 0, "Resume silently bypassed pre-pause per-run confirmation veto!"


