"""Tests & evals for Memory M1: Addressable Compression and Resume Turn-Log Rebuild.

Covers specs/memory-design.md §4.1 & §4.5:
- Message._turn / _origin_index PrivateAttr & lossless checkpoint round-trip
- Unified arcana: markers gated strictly by recall_enabled (never advertises
  recall when disabled)
- RecallRequest.ref ("t7" & reserved sub-turn "t7#c2") + validator checks
- LLM summary source-turn citation validation stripping fabricated refs
- MessageDecision.ref populated in ContextDecision
- End-to-end eval: needle-in-a-haystack recall after compression
- End-to-end eval: pause -> resume -> recall pre-pause turn with
  trace_include_prompt_snapshots=False
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

import arcana
from arcana.context.builder import WorkingSetBuilder, _validate_summary_turn_refs
from arcana.contracts.cognitive import RecallRequest
from arcana.contracts.context import ContextStrategy, TokenBudget
from arcana.contracts.llm import (
    LLMResponse,
    Message,
    MessageRole,
    StreamChunk,
    TokenUsage,
    ToolCallRequest,
)
from arcana.runtime._conversation_checkpoint import restore_messages, serialize_messages
from arcana.runtime.cognitive import CognitiveHandler
from arcana.utils.tokens import _content_text


def _wire_scripted_gateway(runtime: Any, handler: Any) -> None:
    """Bind both ``gateway.generate`` and ``gateway.stream`` to ``handler``."""

    async def _gen(request: Any, config: Any, trace_ctx: Any = None, **kwargs: Any) -> LLMResponse:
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


def _tool_msg(
    content: str,
    *,
    tool_call_id: str,
    turn: int | None = None,
    name: str | None = None,
    success: bool | None = True,
) -> Message:
    m = Message(
        role=MessageRole.TOOL,
        content=content,
        tool_call_id=tool_call_id,
        name=name,
    )
    m._turn = turn
    m._tool_success = success
    return m


def _msg(role: MessageRole, content: str, *, turn: int | None = None) -> Message:
    m = Message(role=role, content=content)
    m._turn = turn
    return m


class TestUnifiedMarkersAndRecallGating:
    """Markers must use arcana: prefix and NEVER advertise recall when disabled."""

    def test_fidelity_l2_l3_markers_gate_recall_hint(self) -> None:
        m = _msg(MessageRole.USER, "x" * 400, turn=7)

        l2_off = WorkingSetBuilder._apply_fidelity(m, 2, recall_enabled=False)
        assert isinstance(l2_off.content, str)
        assert l2_off.content.startswith("[arcana:compressed ref=t7 level=L2 was≈")
        assert "recall(" not in l2_off.content
        assert l2_off._turn == 7

        l2_on = WorkingSetBuilder._apply_fidelity(m, 2, recall_enabled=True)
        assert isinstance(l2_on.content, str)
        assert "[arcana:compressed ref=t7 level=L2" in l2_on.content
        assert "· recall(turn=7)]" in l2_on.content

        l3_off = WorkingSetBuilder._apply_fidelity(m, 3, recall_enabled=False)
        assert isinstance(l3_off.content, str)
        assert "[arcana:compressed ref=t7 level=L3 role=user" in l3_off.content
        assert "recall(" not in l3_off.content

        l3_on = WorkingSetBuilder._apply_fidelity(m, 3, recall_enabled=True)
        assert isinstance(l3_on.content, str)
        assert "· recall(turn=7)]" in l3_on.content

    def test_tool_pruned_marker_resolves_tool_name_and_gates_recall(self) -> None:
        strategy = ContextStrategy(
            tool_result_staleness_turns=1,
            tool_result_prune_max_chars=40,
            tool_result_prune_min_utilization=0.0,
        )
        msgs: list[Message] = [Message(role=MessageRole.SYSTEM, content="System.")]
        # Turn 1: assistant invokes file_read, tool returns long content (msg.name=None)
        asst1 = Message(
            role=MessageRole.ASSISTANT,
            content=None,
            tool_calls=[
                ToolCallRequest(id="call_1", name="file_read", arguments='{"p":"a.py"}')
            ],
        )
        asst1._turn = 1
        msgs.append(asst1)
        msgs.append(_tool_msg("A" * 800, tool_call_id="call_1", turn=1))
        # Turns 2..4 push turn 1 into the stale region
        for t in (2, 3, 4):
            msgs.append(_msg(MessageRole.USER, f"u{t}", turn=t))
            msgs.append(_msg(MessageRole.ASSISTANT, f"a{t}", turn=t))

        b_off = WorkingSetBuilder(
            identity="System.",
            token_budget=TokenBudget(total_window=128_000),
            strategy=strategy,
            recall_enabled=False,
        )
        out_off = b_off.build_conversation_context(msgs, turn=4)
        pruned_off = next(m for m in out_off if m.tool_call_id == "call_1")
        text_off = _content_text(pruned_off.content)
        assert "[arcana:tool-pruned ref=t1 tool=file_read was≈" in text_off
        assert "recall(" not in text_off

        b_on = WorkingSetBuilder(
            identity="System.",
            token_budget=TokenBudget(total_window=128_000),
            strategy=strategy,
            recall_enabled=True,
        )
        out_on = b_on.build_conversation_context(msgs, turn=4)
        pruned_on = next(m for m in out_on if m.tool_call_id == "call_1")
        text_on = _content_text(pruned_on.content)
        assert "[arcana:tool-pruned ref=t1 tool=file_read was≈" in text_on
        assert '· recall(turn=1, include="tool_calls")]' in text_on

        # MessageDecision.ref must match the turn ref
        assert b_on.last_decision is not None
        tool_decision = next(
            d for d in b_on.last_decision.decisions if d.role == "tool" and d.ref == "t1"
        )
        assert tool_decision.outcome == "compressed"
        assert tool_decision.reason == "stale_tool_result"

    @pytest.mark.asyncio
    async def test_llm_summary_validates_turn_citations_and_gates_recall(self) -> None:
        cleaned, invalid = _validate_summary_turn_refs(
            "- Chose Plan C (t3)\n- Hallucinated item (t99)\n- Mixed (t2, t88)\n- 中文（t77）",
            valid_turns={2, 3, 4},
        )
        assert invalid == ["t99", "t88", "t77"]
        assert "(t3)" in cleaned
        assert "(t2)" in cleaned
        assert "t99" not in cleaned
        assert "t88" not in cleaned
        assert "t77" not in cleaned

        gateway = MagicMock()
        gateway.default_provider = "mock"
        gateway.list_providers.return_value = ["mock"]
        gateway.get.return_value = None
        gateway.generate = AsyncMock(
            return_value=LLMResponse(
                content="- Found root cause in config.py (t2)\n- Fake memory (t42)",
                model="mock",
                usage=TokenUsage(prompt_tokens=100, completion_tokens=30, total_tokens=130),
                finish_reason="stop",
            )
        )

        # Build middle section > 2000 tokens to trigger LLM compression
        msgs: list[Message] = [Message(role=MessageRole.SYSTEM, content="Sys.")]
        for t in range(1, 14):
            msgs.append(_msg(MessageRole.USER, f"Turn {t} " + ("word " * 140), turn=t))
            msgs.append(_msg(MessageRole.ASSISTANT, f"Reply {t} " + ("detail " * 140), turn=t))

        b_off = WorkingSetBuilder(
            identity="Sys.",
            token_budget=TokenBudget(total_window=4000, response_reserve=200),
            gateway=gateway,
            recall_enabled=False,
        )
        out_off = await b_off.abuild_conversation_context(msgs, turn=14)
        summary_off = next(
            _content_text(m.content)
            for m in out_off
            if "[arcana:summary" in _content_text(m.content)
        )
        assert "turns=1-" in summary_off
        assert "recall(" not in summary_off
        assert "(t2)" in summary_off
        assert "t42" not in summary_off
        assert b_off._last_invalid_summary_refs == ["t42"]
        assert b_off.last_decision is not None
        assert "t42" in b_off.last_decision.explanation

        b_on = WorkingSetBuilder(
            identity="Sys.",
            token_budget=TokenBudget(total_window=4000, response_reserve=200),
            gateway=gateway,
            recall_enabled=True,
        )
        out_on = await b_on.abuild_conversation_context(msgs, turn=14)
        summary_on = next(
            _content_text(m.content)
            for m in out_on
            if "[arcana:summary" in _content_text(m.content)
        )
        assert "recall(turn=N)" in summary_on


class TestRecallRefAndSubTurnGranularity:
    """RecallRequest.ref validation and CognitiveHandler handling."""

    def test_recall_request_validation(self) -> None:
        req1 = RecallRequest(ref="t5")
        assert req1.resolved_turn == 5
        assert req1.resolved_call_index is None

        req2 = RecallRequest(ref="t5#c2")
        assert req2.resolved_turn == 5
        assert req2.resolved_call_index == 2

        req3 = RecallRequest(turn=5, ref="t5")
        assert req3.resolved_turn == 5

        with pytest.raises(ValidationError, match="Either 'turn' or 'ref'"):
            RecallRequest()

        with pytest.raises(ValidationError, match="Conflicting"):
            RecallRequest(turn=4, ref="t5")

        with pytest.raises(ValidationError, match="Invalid recall ref"):
            RecallRequest(ref="turn5")

        with pytest.raises(ValidationError, match="must be >= 1"):
            RecallRequest(ref="t0")

        with pytest.raises(ValidationError, match="tool call index must be >= 1"):
            RecallRequest(ref="t3#c0")

    def test_handle_recall_by_ref_and_sub_turn_index(self) -> None:
        handler = CognitiveHandler(enabled={"recall"})
        handler.record_turn(
            1,
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "c1", "name": "read_a", "arguments": "{}"},
                        {"id": "c2", "name": "read_b", "arguments": "{}"},
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "alpha payload"},
                {"role": "tool", "tool_call_id": "c2", "content": "beta payload"},
            ],
        )

        # Turn-level ref
        res_all = handler.handle_recall(RecallRequest(ref="t1"))
        assert res_all.found is True
        assert res_all.turn == 1
        assert len(res_all.messages) == 3

        # Sub-turn ref t1#c2 returns only the 2nd tool result + matching tool_call
        res_c2 = handler.handle_recall(RecallRequest(ref="t1#c2"))
        assert res_c2.found is True
        assert res_c2.turn == 1
        tool_contents = [m["content"] for m in res_c2.messages if m["role"] == "tool"]
        assert tool_contents == ["beta payload"]
        asst_calls = [
            tc["id"]
            for m in res_c2.messages
            if m["role"] == "assistant"
            for tc in m.get("tool_calls", [])
        ]
        assert asst_calls == ["c2"]

        # Out-of-range sub-turn index returns structured found=False
        res_oob = handler.handle_recall(RecallRequest(ref="t1#c5"))
        assert res_oob.found is False
        assert res_oob.turn == 1
        assert "#c5" in (res_oob.note or "")


class TestMessageTurnCheckpointRoundTrip:
    """_turn and _origin_index survive checkpoint serialization without polluting schema."""

    def test_serialize_and_restore_preserves_private_turn_metadata(self) -> None:
        m = Message(role=MessageRole.TOOL, content="result", tool_call_id="tc1")
        m._turn = 4
        m._origin_index = 9
        m._tool_success = False

        # Public model_dump must NOT expose private attrs
        assert "_turn" not in m.model_dump()
        assert "_origin_index" not in m.model_dump()

        raw = serialize_messages([m])
        assert raw[0]["_turn"] == 4
        assert raw[0]["_origin_index"] == 9
        assert raw[0]["_tool_success"] is False

        restored = restore_messages(raw)
        assert len(restored) == 1
        assert restored[0]._turn == 4
        assert restored[0]._origin_index == 9
        assert restored[0]._tool_success is False


class TestM1EndToEndEvals:
    """Eval suites from specs/memory-design.md §4.5: needle-after-compression & resume recall."""

    @pytest.mark.asyncio
    async def test_eval_needle_in_haystack_recalled_via_marker_pointer(self) -> None:
        """Early tool output gets pruned to an addressable arcana: marker;
        a later turn follows the marker's ref=t1 pointer via recall(ref="t1")
        and recovers the exact needle."""
        needle = "SECRET-NEEDLE-94821"

        @arcana.tool()
        def fetch_doc(doc_id: str) -> str:
            if doc_id == "d1":
                return ("HEADER " * 80) + f"NEEDLE={needle}" + (" FOOTER" * 80)
            return f"plain filler document {doc_id} " * 40

        runtime = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            tools=[fetch_doc],
            config=arcana.RuntimeConfig(
                cognitive_primitives=["recall"],
                max_turns=10,
            ),
            context_strategy=ContextStrategy(
                tool_result_staleness_turns=1,
                tool_result_prune_max_chars=60,
                tool_result_prune_min_utilization=0.0,
            ),
        )

        observed_pruned_marker = False
        recalled_needle_seen = False
        call_idx = 0

        async def scripted_generate(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            nonlocal call_idx, observed_pruned_marker, recalled_needle_seen
            call_idx += 1
            msgs = request.messages

            if call_idx == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="tc_1", name="fetch_doc", arguments='{"doc_id":"d1"}'
                        )
                    ],
                    model="mock",
                    usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                    finish_reason="tool_calls",
                )
            if call_idx in (2, 3):
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id=f"tc_{call_idx}",
                            name="fetch_doc",
                            arguments=json.dumps({"doc_id": f"d{call_idx}"}),
                        )
                    ],
                    model="mock",
                    usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                    finish_reason="tool_calls",
                )
            if call_idx == 4:
                # By turn 4, turn 1's tool output must be pruned with an
                # addressable [arcana:tool-pruned ref=t1 ... recall(turn=1, ...)] marker
                # and MUST NOT contain the needle directly anymore.
                tool1_texts = [
                    _content_text(m.content)
                    for m in msgs
                    if m.tool_call_id == "tc_1"
                ]
                assert tool1_texts, "Expected tc_1 tool message in context"
                t1_text = tool1_texts[0]
                assert needle not in t1_text, "Needle should have been pruned out"
                m_ref = re.search(r"ref=(t\d+)", t1_text)
                assert m_ref is not None, f"Missing addressable ref in: {t1_text}"
                assert 'recall(turn=1, include="tool_calls")' in t1_text
                observed_pruned_marker = True
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="tc_recall",
                            name="recall",
                            arguments=json.dumps(
                                {"ref": m_ref.group(1), "include": "tool_calls"}
                            ),
                        )
                    ],
                    model="mock",
                    usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                    finish_reason="tool_calls",
                )

            # Turn 5: model reads the recalled payload and outputs the needle
            recall_msgs = [
                _content_text(m.content)
                for m in msgs
                if m.tool_call_id == "tc_recall"
            ]
            assert recall_msgs and needle in recall_msgs[0]
            recalled_needle_seen = True
            return LLMResponse(
                content=f"Recovered needle: {needle}",
                model="mock",
                usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                finish_reason="stop",
            )

        _wire_scripted_gateway(runtime, scripted_generate)

        result = await runtime.run("Find the secret needle from doc d1")
        assert result.success is True
        assert observed_pruned_marker is True
        assert recalled_needle_seen is True
        assert needle in str(result.output)

    @pytest.mark.asyncio
    async def test_eval_resume_recalls_pre_pause_turn_without_prompt_snapshots(
        self, tmp_path: Path
    ) -> None:
        """Pause after turn 2 with trace_include_prompt_snapshots=False, resume in
        a fresh agent, and verify recall(ref="t1") still recovers turn 1 verbatim."""
        secret = "RESUME-KEY-7731"

        @arcana.tool()
        def lookup(slot: str) -> str:
            if slot == "s1":
                return ("PAD " * 80) + f"KEY={secret}" + (" END" * 80)
            return f"slot {slot} filler " * 40

        runtime = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            tools=[lookup],
            on_budget_exceeded="pause",
            config=arcana.RuntimeConfig(
                checkpoint_dir=str(tmp_path / "ckpts"),
                cognitive_primitives=["recall"],
                trace_include_prompt_snapshots=False,
                max_turns=10,
            ),
            context_strategy=ContextStrategy(
                tool_result_staleness_turns=1,
                tool_result_prune_max_chars=50,
            ),
        )

        phase1_calls = 0

        async def phase1_generate(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            nonlocal phase1_calls
            phase1_calls += 1
            return LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(
                        id=f"p1_tc_{phase1_calls}",
                        name="lookup",
                        arguments=json.dumps({"slot": f"s{phase1_calls}"}),
                    )
                ],
                model="mock",
                usage=TokenUsage(
                    prompt_tokens=100,
                    completion_tokens=50,
                    total_tokens=150,
                    cost_estimate=0.05,
                ),
                finish_reason="tool_calls",
            )

        _wire_scripted_gateway(runtime, phase1_generate)

        # Budget allows 2 turns (~300 tokens) then pauses before turn 3
        paused = await runtime.run(
            "Find secret key across pause/resume",
            budget=arcana.Budget(max_tokens=250),
        )
        assert paused.status == "paused"
        assert paused.run_id

        # Phase 2 (after resume): fresh agent rebuilds _turn_log from checkpointed
        # messages; turn 3 triggers another tool so turn 1 is definitely pruned,
        # then turn 4 recalls ref="t1" and succeeds WITHOUT prompt snapshots!
        phase2_calls = 0

        async def phase2_generate(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            nonlocal phase2_calls
            phase2_calls += 1
            msgs = request.messages

            if phase2_calls == 1:
                # Immediately invoke recall(ref="t1") after resume!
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
                    usage=TokenUsage(prompt_tokens=30, completion_tokens=15, total_tokens=45),
                    finish_reason="tool_calls",
                )

            recall_msgs = [
                _content_text(m.content)
                for m in msgs
                if m.tool_call_id == "p2_recall"
            ]
            assert recall_msgs, "Expected p2_recall tool result"
            payload = json.loads(recall_msgs[0])
            assert payload["found"] is True, f"Recall after resume failed: {payload}"
            assert payload["turn"] == 1
            assert any(secret in str(m.get("content", "")) for m in payload["messages"])

            return LLMResponse(
                content=f"Resumed and recovered: {secret}",
                model="mock",
                usage=TokenUsage(prompt_tokens=30, completion_tokens=15, total_tokens=45),
                finish_reason="stop",
            )

        _wire_scripted_gateway(runtime, phase2_generate)

        resumed = await runtime.resume(
            paused.run_id,
            additional_budget=arcana.Budget(max_tokens=10_000),
        )
        assert resumed.success is True
        assert secret in str(resumed.output)
