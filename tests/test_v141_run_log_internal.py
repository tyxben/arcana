"""Tests for the internal v1.4.1 append-only ``_RunLog`` fact ledger.

Covers:
1. Hypothesis property tests over arbitrary message (normal + spilled with
   ``_verbatim_content``), ``pin``, ``unpin``, and ``compaction`` sequences:
   - Append-only monotonic ``seq`` & exact ``cursor == len(entries)``
   - Lossless ``to_checkpoint_dict()`` -> JSON -> ``from_checkpoint_dict()``
   - Projection purity (mutating projection outputs never mutates ledger)
   - Byte-for-byte deterministic equivalence before/after round-trip
   - Unpinned entries NEVER resurrect under any pin/unpin interleaving
2. End-to-end pause/resume tests via ``arcana.Runtime``:
   - ``working_memory["_arcana_run_log"]`` carries immutable ``header``
     (``run_id``, ``provider``, ``model_id``, ``tools_bound``,
     ``skills_loaded``, deterministic ``config_digest``) & ``cursor == len(entries)``
   - Restores pins, spilled verbatim ``recall``, and committed compactions
   - Unpinned items remain gone across a second pause/resume cycle
   - Periodic checkpoints and budget-pause checkpoints share the exact same
     canonical ``sync_checkpoint_working_memory`` format
3. Legacy v1.3/v1.4 checkpoint backward compatibility (no ``_arcana_run_log``):
   - ``_RunLog.from_legacy_state`` reconstructs header, messages, pins,
     compactions, and turn recall log cleanly
   - ``Runtime.resume()`` recovers legacy checkpoints end-to-end
4. AST boundary redline & zero-public-API-leak verification for ``_run_log.py``.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import arcana
from arcana.contracts.cognitive import PinEntry, PinState, _content_hash
from arcana.contracts.context import ContextStrategy
from arcana.contracts.llm import (
    LLMResponse,
    Message,
    MessageRole,
    StreamChunk,
    TokenUsage,
    ToolCallRequest,
)
from arcana.contracts.state import AgentState, ExecutionStatus
from arcana.contracts.trace import TraceContext
from arcana.runtime._run_log import (
    _RunEntry,
    _RunLog,
    _RunLogHeader,
    compute_config_digest,
)
from arcana.runtime.state_manager import StateManager
from arcana.utils.tokens import _content_text

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _wire_scripted_gateway(runtime: Any, handler: Any) -> None:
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


def _msg_signature(msgs: list[Message]) -> list[tuple[Any, ...]]:
    return [
        (
            m.role,
            m.content,
            m.name,
            m.tool_call_id,
            [tc.model_dump() for tc in m.tool_calls] if m.tool_calls is not None else None,
            m._turn,
            m._origin_index,
            m._tool_success,
            m._verbatim_content,
        )
        for m in msgs
    ]


# ---------------------------------------------------------------------------
# 1. Hypothesis property tests: pure projections, round-trip & no resurrection
# ---------------------------------------------------------------------------

_SAFE_TEXT = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",)),
    min_size=1,
    max_size=120,
)


@st.composite
def _st_ledger_events(draw: st.DrawFn) -> list[tuple[str, dict[str, Any]]]:
    """Generate an arbitrary interleaved sequence of message/pin/unpin/compaction ops."""
    n_ops = draw(st.integers(min_value=1, max_value=24))
    events: list[tuple[str, dict[str, Any]]] = []
    turn = 1
    msg_idx = 0
    pin_counter = 0
    live_pin_ids: list[str] = []
    all_pin_ids: list[str] = []
    prune_boundary = 0

    for _ in range(n_ops):
        op = draw(
            st.sampled_from(
                ["msg_user", "msg_assistant", "msg_tool", "msg_tool_spilled", "pin", "unpin", "compaction"]
            )
        )
        if op == "msg_user":
            text = draw(_SAFE_TEXT)
            events.append(("msg_user", {"text": text, "turn": turn, "origin": msg_idx}))
            msg_idx += 1
        elif op == "msg_assistant":
            text = draw(_SAFE_TEXT)
            events.append(("msg_assistant", {"text": text, "turn": turn, "origin": msg_idx}))
            msg_idx += 1
            if draw(st.booleans()):
                turn += 1
        elif op == "msg_tool":
            text = draw(_SAFE_TEXT)
            ok = draw(st.booleans())
            events.append(
                (
                    "msg_tool",
                    {
                        "text": text,
                        "turn": turn,
                        "origin": msg_idx,
                        "tool_call_id": f"tc_{msg_idx}",
                        "tool_success": ok,
                    },
                )
            )
            msg_idx += 1
        elif op == "msg_tool_spilled":
            verbatim = draw(_SAFE_TEXT)
            preview = f"[arcana:spilled ref=t{turn}#c1]\n{verbatim[:12]}"
            events.append(
                (
                    "msg_tool_spilled",
                    {
                        "preview": preview,
                        "verbatim": verbatim,
                        "turn": turn,
                        "origin": msg_idx,
                        "tool_call_id": f"tc_sp_{msg_idx}",
                    },
                )
            )
            msg_idx += 1
        elif op == "pin":
            pin_counter += 1
            pid = f"p_{pin_counter:08x}"
            content = f"PIN_{pin_counter}:" + draw(_SAFE_TEXT)
            label = draw(st.one_of(st.none(), st.text(min_size=1, max_size=20)))
            events.append(
                (
                    "pin",
                    {
                        "pin_id": pid,
                        "content": content,
                        "content_hash": _content_hash(content),
                        "label": label,
                        "created_turn": turn,
                        "token_count": max(1, len(content) // 4),
                    },
                )
            )
            live_pin_ids.append(pid)
            all_pin_ids.append(pid)
        elif op == "unpin":
            # Unpin either a live pin or a previously unpinned/unknown pin id.
            if live_pin_ids and draw(st.booleans()):
                pick_idx = draw(st.integers(min_value=0, max_value=len(live_pin_ids) - 1))
                pid = live_pin_ids.pop(pick_idx)
            elif all_pin_ids:
                pid = draw(st.sampled_from(all_pin_ids))
                if pid in live_pin_ids:
                    live_pin_ids.remove(pid)
            else:
                pid = "p_unknown00"
            events.append(("unpin", {"pin_id": pid, "turn": turn}))
        elif op == "compaction":
            prune_boundary += draw(st.integers(min_value=0, max_value=3))
            summary_text = draw(_SAFE_TEXT)
            events.append(
                (
                    "compaction",
                    {
                        "turn": turn,
                        "state": {
                            "ops": [
                                {
                                    "start_index": 1,
                                    "end_index": max(2, msg_idx),
                                    "summary_content": summary_text,
                                    "summary_role": "user",
                                    "turns_covered": list(range(1, turn + 1)),
                                }
                            ],
                            "committed_prune_boundary": prune_boundary,
                        },
                    },
                )
            )
    return events


class TestRunLogProperties:
    @settings(max_examples=75, deadline=None)
    @given(events=_st_ledger_events())
    def test_run_log_roundtrip_projections_pure_deterministic_and_no_pin_resurrection(
        self,
        events: list[tuple[str, dict[str, Any]]],
    ) -> None:
        header = _RunLogHeader(
            run_id="prop-run-1",
            provider="mock",
            model_id="mock-v1",
            tools_bound=("alpha", "beta"),
            skills_loaded=("skill-a",),
            config_digest=compute_config_digest(
                system_prompt="You are helpful.",
                strategy_mode="adaptive",
                cognitive_primitives=["pin", "recall"],
            ),
        )
        log = _RunLog(header=header)

        # Seed initial system prompt
        sys_msg = Message(role=MessageRole.SYSTEM, content="You are helpful.")
        log.append_message(sys_msg)

        expected_active_pins: dict[str, dict[str, Any]] = {}
        unpinned_ids: set[str] = set()
        expected_latest_compaction: dict[str, Any] | None = None

        for kind, data in events:
            if kind == "msg_user":
                m = Message(role=MessageRole.USER, content=data["text"])
                m._turn = data["turn"]
                m._origin_index = data["origin"]
                log.append_message(m, turn=data["turn"], origin_index=data["origin"])
            elif kind == "msg_assistant":
                m = Message(role=MessageRole.ASSISTANT, content=data["text"])
                m._turn = data["turn"]
                m._origin_index = data["origin"]
                log.append_message(m, turn=data["turn"], origin_index=data["origin"])
            elif kind == "msg_tool":
                m = Message(
                    role=MessageRole.TOOL,
                    content=data["text"],
                    tool_call_id=data["tool_call_id"],
                )
                m._turn = data["turn"]
                m._origin_index = data["origin"]
                m._tool_success = data["tool_success"]
                log.append_message(m, turn=data["turn"], origin_index=data["origin"])
            elif kind == "msg_tool_spilled":
                m = Message(
                    role=MessageRole.TOOL,
                    content=data["preview"],
                    tool_call_id=data["tool_call_id"],
                )
                m._turn = data["turn"]
                m._origin_index = data["origin"]
                m._tool_success = True
                m._verbatim_content = data["verbatim"]
                log.append_message(m, turn=data["turn"], origin_index=data["origin"])
            elif kind == "pin":
                log.append_pin(data, turn=data["created_turn"])
                expected_active_pins[data["pin_id"]] = data
                unpinned_ids.discard(data["pin_id"])
            elif kind == "unpin":
                log.append_unpin(data["pin_id"], turn=data["turn"])
                if data["pin_id"] in expected_active_pins:
                    del expected_active_pins[data["pin_id"]]
                    unpinned_ids.add(data["pin_id"])
            elif kind == "compaction":
                log.append_compaction(data["state"], turn=data["turn"])
                expected_latest_compaction = data["state"]

        # Monotonic seq & exact cursor
        assert log.cursor == len(log.entries)
        assert [e.seq for e in log.entries] == list(range(len(log.entries)))
        assert log.entries[0].address == "sys"

        # Capture pre-roundtrip projections & snapshot ledger entries
        entries_before = [e.to_dict() for e in log.entries]
        msgs_before = log.project_messages()
        pins_before = log.project_pin_state()
        turns_before = log.project_turn_log()
        comp_before = log.project_compactions()

        # Purity check: mutating returned projections MUST NOT mutate _RunLog
        if msgs_before:
            msgs_before[0].content = "MUTATED_CONTENT"
            msgs_before[0]._verbatim_content = "MUTATED_VERBATIM"
        if pins_before.entries:
            pins_before.entries.clear()
        for t_msgs in turns_before.values():
            if t_msgs:
                t_msgs[0]["content"] = "MUTATED_TURN_LOG"
        if isinstance(comp_before, dict):
            comp_before["committed_prune_boundary"] = -9999

        assert [e.to_dict() for e in log.entries] == entries_before

        # Fresh projections after caller mutation still match deterministic ground truth
        msgs_a = log.project_messages()
        pins_a = log.project_pin_state()
        turns_a = log.project_turn_log()
        comp_a = log.project_compactions()

        # Full JSON checkpoint round-trip
        ckpt_dict = log.to_checkpoint_dict()
        assert ckpt_dict["version"] == 1
        assert ckpt_dict["cursor"] == len(ckpt_dict["entries"]) == log.cursor
        wire_json = json.dumps(ckpt_dict, ensure_ascii=False)
        restored = _RunLog.from_checkpoint_dict(json.loads(wire_json))

        assert restored.header == log.header
        assert restored.cursor == log.cursor
        assert [e.to_dict() for e in restored.entries] == entries_before

        # Byte-for-byte identical projections before & after checkpoint round-trip
        assert _msg_signature(restored.project_messages()) == _msg_signature(msgs_a)
        assert restored.project_pin_state().model_dump(mode="json") == pins_a.model_dump(
            mode="json"
        )
        assert restored.project_turn_log() == turns_a
        assert restored.project_compactions() == comp_a

        # Structural pin invariant: exact surviving pin_ids, ZERO resurrected unpins
        surviving_ids = {p.pin_id for p in restored.project_pin_state().entries}
        assert surviving_ids == set(expected_active_pins.keys())
        assert surviving_ids.isdisjoint(unpinned_ids)

        # Latest compaction invariant
        assert restored.project_compactions() == expected_latest_compaction

        # Spilled tool messages ALWAYS recall verbatim content in project_turn_log()
        for m in restored.project_messages():
            if m._verbatim_content is not None and m._turn is not None:
                turn_dicts = restored.project_turn_log()[m._turn]
                matching = [
                    d for d in turn_dicts if d.get("tool_call_id") == m.tool_call_id
                ]
                assert matching and matching[0]["content"] == m._verbatim_content

    def test_header_is_frozen_and_sync_from_messages_is_idempotent(self) -> None:
        header = _RunLogHeader(run_id="r-frozen", provider="mock", model_id="m1")
        with pytest.raises(dataclasses.FrozenInstanceError):
            header.provider = "other"  # type: ignore[misc]

        log = _RunLog(header=header)
        m0 = Message(role=MessageRole.SYSTEM, content="Sys")
        m1 = Message(role=MessageRole.USER, content="Goal")
        m2 = Message(role=MessageRole.TOOL, content="out", tool_call_id="c1")
        m2._turn = 1
        m2._origin_index = 2
        m2._tool_success = True

        assert log.sync_from_messages([m0, m1]) == 2
        assert log.sync_from_messages([m0, m1]) == 0
        assert log.sync_from_messages([m0, m1, m2]) == 1
        assert log.sync_from_messages([m0, m1, m2]) == 0
        assert log.cursor == 3
        assert [e.address for e in log.entries] == ["sys", "user", "t1#c1"]

    def test_entry_is_frozen_and_config_digest_is_deterministic(self) -> None:
        entry = _RunEntry(seq=0, address="sys", kind="message", provenance="system")
        with pytest.raises(dataclasses.FrozenInstanceError):
            entry.address = "changed"  # type: ignore[misc]

        d1 = compute_config_digest(
            system_prompt="Sys",
            strategy_mode="adaptive",
            cognitive_primitives=["recall", "pin"],
            response_format_schema={"type": "object", "properties": {"a": {"type": "string"}}},
        )
        d2 = compute_config_digest(
            system_prompt="Sys",
            strategy_mode="adaptive",
            cognitive_primitives=["pin", "recall"],
            response_format_schema={"properties": {"a": {"type": "string"}}, "type": "object"},
        )
        d3 = compute_config_digest(
            system_prompt="Different",
            strategy_mode="adaptive",
            cognitive_primitives=["pin", "recall"],
        )
        assert d1 == d2
        assert len(d1) == 16
        assert d1 != d3


# ---------------------------------------------------------------------------
# 2. End-to-end pause/resume with _arcana_run_log provenance, pins, recall & compaction
# ---------------------------------------------------------------------------


class TestRunLogEndToEndPauseResume:
    @pytest.mark.asyncio
    async def test_pause_resume_persists_run_log_header_pins_recall_and_unpin(
        self, tmp_path: Path
    ) -> None:
        """End-to-end 2-pause cycle verifying:
        - snap.state.working_memory["_arcana_run_log"] contains immutable header
          (run_id, provider, model_id, tools_bound, config_digest) and cursor == len(entries)
        - Spilled tool payload recalls byte-for-byte verbatim after resume
        - Pinned content survives pause #1 and unpinned content stays gone after pause #2
        """
        middle_needle = "NEEDLE_V141_RUN_LOG_98765"
        big_payload = (
            "HEAD_MARKER\n" + ("A" * 8000) + middle_needle + ("B" * 8000) + "\nTAIL_MARKER"
        )

        @arcana.tool(description="Fetch large payload")
        def fetch_blob(slot: str) -> str:
            return big_payload

        ckpt_dir = str(tmp_path / "ckpts")

        def _make_rt(handler: Any) -> arcana.Runtime:
            rt = arcana.Runtime(
                providers={"deepseek": "sk-test"},
                tools=[fetch_blob],
                on_budget_exceeded="pause",
                config=arcana.RuntimeConfig(
                    checkpoint_dir=ckpt_dir,
                    cognitive_primitives=["pin", "recall"],
                    trace_include_prompt_snapshots=False,
                    max_turns=12,
                ),
                context_strategy=ContextStrategy(
                    tool_result_spill_chars=4000,
                    tool_result_spill_preview_chars=400,
                ),
            )
            _wire_scripted_gateway(rt, handler)
            return rt

        # Phase 1: Turn 1 fetches spilled blob + pins a secret, then pauses.
        async def phase1(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            return LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(
                        id="tc_blob",
                        name="fetch_blob",
                        arguments='{"slot":"s1"}',
                    ),
                    ToolCallRequest(
                        id="tc_pin1",
                        name="pin",
                        arguments='{"content":"KEEP_UNTIL_UNPIN","label":"fact"}',
                    ),
                ],
                model="mock",
                usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                finish_reason="tool_calls",
            )

        paused1 = await _make_rt(phase1).run(
            "Inspect blob and pin fact",
            budget=arcana.Budget(max_iterations=1),
        )
        assert paused1.status == "paused"

        sm = StateManager(checkpoint_dir=ckpt_dir)
        snap1 = await sm.load_snapshot(paused1.run_id)
        assert snap1 is not None
        raw_log1 = snap1.state.working_memory.get("_arcana_run_log")
        assert isinstance(raw_log1, dict)
        assert raw_log1["version"] == 1
        assert raw_log1["cursor"] == len(raw_log1["entries"])
        assert raw_log1["cursor"] >= 4

        hdr1 = raw_log1["header"]
        assert hdr1["run_id"] == paused1.run_id
        assert hdr1["provider"] == "deepseek"
        assert hdr1["model_id"]
        assert "fetch_blob" in hdr1["tools_bound"]
        assert isinstance(hdr1["config_digest"], str) and len(hdr1["config_digest"]) == 16

        # Both canonical _RunLog pin entry and legacy _arcana_pins key present
        assert any(e["kind"] == "pin" for e in raw_log1["entries"])
        assert "_arcana_pins" in snap1.state.working_memory

        # Phase 2: Resume #1 — verify pin restored, recall spilled t1#c1, and unpin; then pause #2.
        saw_pin_on_resume1 = False

        async def phase2(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            nonlocal saw_pin_on_resume1
            all_text = "\n".join(_content_text(m.content) for m in request.messages)
            saw_pin_on_resume1 = "[pinned:" in all_text and "KEEP_UNTIL_UNPIN" in all_text
            pin_out = next(
                _content_text(m.content)
                for m in request.messages
                if m.tool_call_id == "tc_pin1"
            )
            pin_id = json.loads(pin_out)["pin_id"]
            return LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(
                        id="tc_recall",
                        name="recall",
                        arguments='{"ref":"t1#c1"}',
                    ),
                    ToolCallRequest(
                        id="tc_unpin",
                        name="unpin",
                        arguments=json.dumps({"pin_id": pin_id}),
                    ),
                ],
                model="mock",
                usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                finish_reason="tool_calls",
            )

        paused2 = await _make_rt(phase2).resume(
            paused1.run_id,
            additional_budget=arcana.Budget(max_iterations=1),
        )
        assert paused2.status == "paused"
        assert saw_pin_on_resume1 is True

        snap2 = await sm.load_snapshot(paused1.run_id)
        assert snap2 is not None
        raw_log2 = snap2.state.working_memory["_arcana_run_log"]
        # Original header provenance is preserved identically across resume
        assert raw_log2["header"] == hdr1
        assert raw_log2["cursor"] == len(raw_log2["entries"]) > raw_log1["cursor"]
        assert any(e["kind"] == "unpin" for e in raw_log2["entries"])
        # Legacy _arcana_pins actively removed once empty
        assert "_arcana_pins" not in snap2.state.working_memory
        assert _RunLog.from_checkpoint_dict(raw_log2).project_pin_state().entries == []

        # Phase 3: Resume #2 — verify recalled verbatim needle & zero resurrected pin!
        recalled_payload: dict[str, Any] = {}
        final_pinned_blocks: list[str] = []

        async def phase3(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            nonlocal recalled_payload, final_pinned_blocks
            rec_raw = next(
                _content_text(m.content)
                for m in request.messages
                if m.tool_call_id == "tc_recall"
            )
            recalled_payload = json.loads(rec_raw)
            final_pinned_blocks = [
                _content_text(m.content)
                for m in request.messages
                if "[pinned:" in _content_text(m.content)
            ]
            return LLMResponse(
                content="ALL_VERIFIED",
                model="mock",
                usage=TokenUsage(prompt_tokens=15, completion_tokens=5, total_tokens=20),
                finish_reason="stop",
            )

        res = await _make_rt(phase3).resume(
            paused1.run_id,
            additional_budget=arcana.Budget(max_iterations=3),
        )
        assert res.success is True
        assert res.output == "ALL_VERIFIED"
        assert final_pinned_blocks == []
        assert recalled_payload["found"] is True
        recalled_tool_contents = [
            m["content"] for m in recalled_payload["messages"] if m.get("role") == "tool"
        ]
        assert recalled_tool_contents == [big_payload]

    @pytest.mark.asyncio
    async def test_periodic_checkpoint_writes_canonical_run_log(
        self, tmp_path: Path
    ) -> None:
        """Periodic checkpoint in ConversationAgent uses the exact same sync helper."""
        from arcana.contracts.llm import ModelConfig
        from arcana.gateway.registry import ModelGatewayRegistry
        from arcana.runtime.conversation import ConversationAgent

        class _Prov:
            provider_name = "mock"
            default_model = "mock-1"
            supported_models = ["mock-1"]

            async def generate(self, request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
                return LLMResponse(
                    content="Done on turn 1.",
                    model="mock-1",
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    finish_reason="stop",
                )

            async def stream(self, request: Any, config: Any, trace_ctx: Any = None):
                resp = await self.generate(request, config, trace_ctx)
                yield StreamChunk(type="text_delta", text=resp.content or "")
                yield StreamChunk(type="done", usage=resp.usage)

        gw = ModelGatewayRegistry()
        gw.register("mock", _Prov())
        gw.set_default("mock")
        sm = StateManager(checkpoint_dir=str(tmp_path / "periodic"))

        agent = ConversationAgent(
            gateway=gw,
            model_config=ModelConfig(provider="mock", model_id="mock-1"),
            state_manager=sm,
            checkpoint_interval=1,
            max_turns=3,
        )
        state = await agent.run("Say done")
        snap = await sm.load_snapshot(state.run_id)
        assert snap is not None
        raw_log = snap.state.working_memory.get("_arcana_run_log")
        assert isinstance(raw_log, dict)
        assert raw_log["header"]["run_id"] == state.run_id
        assert raw_log["header"]["provider"] == "mock"
        assert raw_log["header"]["model_id"] == "mock-1"
        assert raw_log["cursor"] == len(raw_log["entries"]) == 2
        assert "_arcana_run_config" in snap.state.working_memory

    @pytest.mark.asyncio
    async def test_pause_resume_persists_and_restores_compaction_via_run_log(
        self, tmp_path: Path
    ) -> None:
        """Committed CompactionOp state is recorded as a 'compaction' entry in
        _arcana_run_log and restored cleanly via restore_conversation_from_checkpoint."""
        from arcana.contracts.llm import ModelConfig
        from arcana.gateway.registry import ModelGatewayRegistry
        from arcana.runtime._conversation_checkpoint import (
            restore_conversation_from_checkpoint,
            sync_checkpoint_working_memory,
        )
        from arcana.runtime.conversation import ConversationAgent

        gw = ModelGatewayRegistry()
        sm = StateManager(checkpoint_dir=str(tmp_path / "comp"))
        agent1 = ConversationAgent(
            gateway=gw,
            model_config=ModelConfig(provider="mock", model_id="mock-1"),
            state_manager=sm,
            max_turns=6,
        )
        # Seed committed compaction state directly on builder
        comp_payload = {
            "ops": [
                {
                    "start_index": 1,
                    "end_index": 3,
                    "summary_content": "- Compacted turns 1-2 (t1, t2)",
                    "summary_role": "user",
                    "turns_covered": [1, 2],
                }
            ],
            "committed_prune_boundary": 3,
        }
        agent1._context_builder.restore_compactions(comp_payload)
        expected_exported = agent1._context_builder.export_compactions()
        agent1._current_turn = 3

        msgs = [
            Message(role=MessageRole.SYSTEM, content="Sys"),
            Message(role=MessageRole.USER, content="Goal"),
            Message(role=MessageRole.ASSISTANT, content="Step 1"),
            Message(role=MessageRole.USER, content="Step 2"),
        ]
        msgs[2]._turn = 1
        msgs[2]._origin_index = 2
        msgs[3]._turn = 2
        msgs[3]._origin_index = 3

        wm = sync_checkpoint_working_memory(agent1, {}, messages=msgs, run_id="comp-run-1")
        assert "_arcana_run_log" in wm
        assert "_arcana_compactions" in wm
        comp_entries = [
            e for e in wm["_arcana_run_log"]["entries"] if e["kind"] == "compaction"
        ]
        assert len(comp_entries) == 1
        assert comp_entries[0]["address"] == "compact:t3"

        # Restore into a fresh agent using ONLY _arcana_run_log (strip legacy key!)
        wm_canonical_only = {"_arcana_run_log": wm["_arcana_run_log"]}
        saved = AgentState(
            run_id="comp-run-1",
            goal="Goal",
            status=ExecutionStatus.PAUSED,
            current_step=3,
            messages=[],
            working_memory=wm_canonical_only,
        )
        agent2 = ConversationAgent(
            gateway=gw,
            model_config=ModelConfig(provider="mock", model_id="mock-1"),
            state_manager=sm,
            max_turns=6,
        )
        restored_msgs = restore_conversation_from_checkpoint(agent2, saved)
        assert len(restored_msgs) == 4
        assert agent2._context_builder.export_compactions() == expected_exported
        assert agent2._run_log is not None
        assert agent2._run_log.project_compactions() == expected_exported


# ---------------------------------------------------------------------------
# 3. Legacy v1.3/v1.4 checkpoint backward compatibility (no _arcana_run_log)
# ---------------------------------------------------------------------------


class TestLegacyCheckpointCompatibility:
    def test_from_legacy_state_recovers_messages_pins_compactions_and_recall(self) -> None:
        pin_content = "LEGACY_PIN_FACT_42"
        legacy_pin = PinEntry(
            pin_id="p_legacy01",
            content=pin_content,
            content_hash=_content_hash(pin_content),
            label="legacy",
            created_turn=1,
            token_count=6,
        )
        legacy_compactions = {
            "ops": [
                {
                    "start_index": 1,
                    "end_index": 3,
                    "summary_content": "- Prior summary (t1)",
                    "summary_role": "user",
                    "turns_covered": [1],
                }
            ],
            "committed_prune_boundary": 2,
        }
        saved_state = AgentState(
            run_id="legacy-v14-run",
            goal="Continue legacy work",
            status=ExecutionStatus.PAUSED,
            current_step=2,
            max_steps=8,
            messages=[
                {"role": "system", "content": "Legacy sys"},
                {"role": "user", "content": "Continue legacy work"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "tc1", "name": "read_doc", "arguments": "{}"}],
                    "_turn": 1,
                    "_origin_index": 2,
                },
                {
                    "role": "tool",
                    "content": "[arcana:spilled ref=t1#c1]\npreview...",
                    "tool_call_id": "tc1",
                    "_turn": 1,
                    "_origin_index": 3,
                    "_tool_success": True,
                    "_verbatim_content": "FULL_VERBATIM_LEGACY_PAYLOAD",
                },
            ],
            working_memory={
                "_arcana_run_config": {
                    "provider": "deepseek",
                    "model_id": "deepseek-chat",
                    "system_prompt": "Legacy sys",
                    "tools": ["read_doc"],
                    "skills": ["legacy-skill"],
                },
                "_arcana_pins": PinState(entries=[legacy_pin]).model_dump(mode="json"),
                "_arcana_compactions": legacy_compactions,
            },
        )
        assert "_arcana_run_log" not in saved_state.working_memory

        log = _RunLog.from_legacy_state(saved_state)
        assert log.header.run_id == "legacy-v14-run"
        assert log.header.provider == "deepseek"
        assert log.header.model_id == "deepseek-chat"
        assert log.header.tools_bound == ("read_doc",)
        assert log.header.skills_loaded == ("legacy-skill",)
        assert len(log.header.config_digest) == 16
        assert log.cursor == len(log.entries)

        msgs = log.project_messages()
        assert len(msgs) == 4
        assert msgs[3]._verbatim_content == "FULL_VERBATIM_LEGACY_PAYLOAD"
        assert msgs[3]._tool_success is True
        assert msgs[3]._turn == 1
        assert msgs[3]._origin_index == 3

        turns = log.project_turn_log()
        assert 1 in turns
        tool_turn_msgs = [m for m in turns[1] if m["role"] == "tool"]
        assert tool_turn_msgs[0]["content"] == "FULL_VERBATIM_LEGACY_PAYLOAD"

        pins = log.project_pin_state()
        assert [p.pin_id for p in pins.entries] == ["p_legacy01"]
        assert pins.entries[0].content == pin_content

        assert log.project_compactions() == legacy_compactions

    @pytest.mark.asyncio
    async def test_runtime_resume_recovers_legacy_checkpoint_without_run_log(
        self, tmp_path: Path
    ) -> None:
        """Full Runtime.resume() on a v1.4 checkpoint lacking _arcana_run_log
        restores pins, verbatim recall, and compactions, then completes cleanly."""
        ckpt_dir = str(tmp_path / "legacy_ckpts")
        sm = StateManager(checkpoint_dir=ckpt_dir)

        pin_text = "LEGACY_PIN_SURVIVES_RESUME"
        legacy_pin = PinEntry(
            pin_id="p_leg99999",
            content=pin_text,
            content_hash=_content_hash(pin_text),
            label="important",
            created_turn=1,
            token_count=8,
        )
        legacy_state = AgentState(
            run_id="legacy-resume-e2e",
            goal="Finish legacy task",
            status=ExecutionStatus.PAUSED,
            current_step=1,
            max_steps=6,
            messages=[
                {"role": "system", "content": "Legacy sys"},
                {"role": "user", "content": "Finish legacy task"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "tc_old", "name": "lookup", "arguments": "{}"}],
                    "_turn": 1,
                    "_origin_index": 2,
                },
                {
                    "role": "tool",
                    "content": "[arcana:spilled ref=t1#c1]\nshort",
                    "tool_call_id": "tc_old",
                    "_turn": 1,
                    "_origin_index": 3,
                    "_tool_success": True,
                    "_verbatim_content": "LEGACY_VERBATIM_SECRET_XYZ",
                },
            ],
            working_memory={
                "_arcana_run_config": {
                    "provider": "deepseek",
                    "model_id": "deepseek-chat",
                    "system_prompt": "Legacy sys",
                },
                "_arcana_pins": PinState(entries=[legacy_pin]).model_dump(mode="json"),
            },
        )
        await sm.checkpoint(
            legacy_state, TraceContext(run_id=legacy_state.run_id), reason="budget_paused"
        )

        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            on_budget_exceeded="pause",
            config=arcana.RuntimeConfig(
                checkpoint_dir=ckpt_dir,
                cognitive_primitives=["pin", "recall"],
                trace_include_prompt_snapshots=False,
            ),
        )

        step = 0
        saw_legacy_pin = False
        recalled_secret = ""

        async def handler(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            nonlocal step, saw_legacy_pin, recalled_secret
            step += 1
            if step == 1:
                prompt_text = "\n".join(_content_text(m.content) for m in request.messages)
                saw_legacy_pin = "[pinned:" in prompt_text and pin_text in prompt_text
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="tc_rec",
                            name="recall",
                            arguments='{"ref":"t1#c1"}',
                        )
                    ],
                    model="mock",
                    usage=TokenUsage(prompt_tokens=15, completion_tokens=5, total_tokens=20),
                    finish_reason="tool_calls",
                )
            rec_msg = next(
                _content_text(m.content)
                for m in request.messages
                if m.tool_call_id == "tc_rec"
            )
            recalled_secret = json.loads(rec_msg)["messages"][-1]["content"]
            return LLMResponse(
                content="LEGACY_OK",
                model="mock",
                usage=TokenUsage(prompt_tokens=15, completion_tokens=5, total_tokens=20),
                finish_reason="stop",
            )

        _wire_scripted_gateway(rt, handler)
        res = await rt.resume(
            "legacy-resume-e2e",
            additional_budget=arcana.Budget(max_iterations=4),
        )
        assert res.success is True
        assert res.output == "LEGACY_OK"
        assert saw_legacy_pin is True
        assert recalled_secret == "LEGACY_VERBATIM_SECRET_XYZ"


# ---------------------------------------------------------------------------
# 4. AST boundary redline & zero-public-API-leak verification
# ---------------------------------------------------------------------------


class TestRunLogBoundaryRedlines:
    def test_run_log_obeys_all_architecture_redlines(self) -> None:
        from tests.test_architecture_boundaries import SRC_ROOT, _collect_arcana_imports

        run_log_path = SRC_ROOT / "runtime" / "_run_log.py"
        assert run_log_path.exists()

        # Check BOTH runtime and TYPE_CHECKING imports strictly
        all_targets = {
            target
            for _, target in _collect_arcana_imports(
                run_log_path, include_type_checking=True
            )
        }
        forbidden = {"runtime_core", "_session", "_chat_session", "sdk", "eval"}
        assert all_targets.isdisjoint(forbidden), (
            f"_run_log.py violated boundary redlines: {all_targets & forbidden}"
        )
        # Strictly L0 dependencies only (contracts + utils)
        assert all_targets <= {"contracts", "utils"}, (
            f"_run_log.py imported unexpected upper-layer modules: {all_targets}"
        )

    def test_zero_new_public_api_exports(self) -> None:
        import arcana.runtime.conversation as conv

        assert not hasattr(arcana, "RunLog")
        assert not hasattr(arcana, "_RunLog")
        assert conv.__all__ == ["ConversationAgent"]
