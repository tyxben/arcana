"""Tests for DSH-inspired KV prefix cache preservation and Inline & Spill optimizations.

Covers:
1. Committed CompactionOp projection (DSH surfaceOp pattern):
   - Summarizes ONCE when budget is exceeded; subsequent turns reuse the exact
     same prefix byte-for-byte with ZERO redundant LLM summarization calls.
   - Raw messages remain append-only and unmutated.
   - Consolidated second compaction advances cleanly when history grows again.
   - export_compactions() / restore_compactions() survive pause/resume checkpoints.
2. Same-prefix LLM compaction (prefix_cache_compaction=True vs False).
3. Cache-friendly Phase 0 pruning:
   - Skips pruning below tool_result_prune_min_utilization (default 0.35).
   - Advances prune boundary in discrete epochs above the floor.
   - Never re-prunes already-spilled [arcana:spilled ...] messages.
4. Anthropic multi-turn conversation history cache_control breakpoint (<= 4 cap,
   skips thinking blocks, leaves single-turn untouched, honors prompt_caching=False).
5. Inline & Spill on tool arrival:
   - Successful tool output > tool_result_spill_chars spills inline with head+tail
     preview + [arcana:spilled ref=tN#cM ...] (gated by recall_enabled).
   - Failed tool output > threshold is NEVER spilled.
   - recall(ref="t1#c1") recovers 100% verbatim payload (both mid-run and after
     pause/resume with trace_include_prompt_snapshots=False).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import arcana
from arcana.context.builder import WorkingSetBuilder
from arcana.contracts.context import ContextStrategy, TokenBudget
from arcana.contracts.llm import (
    AnthropicRequestExt,
    ContentBlock,
    LLMRequest,
    LLMResponse,
    Message,
    MessageRole,
    ModelConfig,
    StreamChunk,
    TokenUsage,
    ToolCallRequest,
)
from arcana.gateway.providers.anthropic import to_anthropic_request
from arcana.utils.tokens import _content_text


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


def _make_mock_summary_gateway(reply: str = "- Decision kept (t2)") -> MagicMock:
    gw = MagicMock()
    gw.default_provider = "mock"
    gw.list_providers.return_value = ["mock"]
    gw.get.return_value = None
    gw.generate = AsyncMock(
        return_value=LLMResponse(
            content=reply,
            model="mock",
            usage=TokenUsage(prompt_tokens=200, completion_tokens=40, total_tokens=240),
            finish_reason="stop",
        )
    )
    return gw


def _make_large_turn_messages(num_turns: int = 12, words_per_msg: int = 120) -> list[Message]:
    msgs: list[Message] = [Message(role=MessageRole.SYSTEM, content="System prompt.")]
    for t in range(1, num_turns + 1):
        u = Message(role=MessageRole.USER, content=f"Turn {t} question " + ("alpha " * words_per_msg))
        u._turn = t
        a = Message(role=MessageRole.ASSISTANT, content=f"Turn {t} answer " + ("beta " * words_per_msg))
        a._turn = t
        msgs.extend([u, a])
    return msgs


class TestCommittedCompactionOpAndPrefixStability:
    """DSH surfaceOp pattern: summarize once, stay byte-stable across subsequent turns."""

    @pytest.mark.asyncio
    async def test_committed_compaction_avoids_redundant_llm_calls_and_keeps_prefix_stable(
        self,
    ) -> None:
        gw = _make_mock_summary_gateway("- Core finding from earlier turns (t2)")
        builder = WorkingSetBuilder(
            identity="System prompt.",
            token_budget=TokenBudget(total_window=4000, response_reserve=200),
            gateway=gw,
            recall_enabled=True,
        )

        # Turn 12: exceeds budget -> commits CompactionOp via 1 LLM call
        raw_msgs = _make_large_turn_messages(num_turns=12, words_per_msg=120)
        raw_snapshot_before = [m.content for m in raw_msgs]
        out_t12 = await builder.abuild_conversation_context(raw_msgs, turn=12)
        assert gw.generate.call_count == 1
        assert len(builder._compactions) == 1
        # Raw messages MUST remain append-only / unmutated
        assert [m.content for m in raw_msgs] == raw_snapshot_before

        # Append Turn 13 and Turn 14 (still under budget after projection!)
        u13 = Message(role=MessageRole.USER, content="Short follow-up 13")
        u13._turn = 13
        a13 = Message(role=MessageRole.ASSISTANT, content="Short reply 13")
        a13._turn = 13
        raw_msgs.extend([u13, a13])

        out_t13 = await builder.abuild_conversation_context(raw_msgs, turn=13)
        # ZERO redundant LLM summarization calls!
        assert gw.generate.call_count == 1
        # Prefix up to len(out_t12) must be BYTE-FOR-BYTE identical!
        assert [m.content for m in out_t13[: len(out_t12)]] == [
            m.content for m in out_t12
        ]

        # Checkpoint round-trip of CompactionOp
        exported = builder.export_compactions()
        builder2 = WorkingSetBuilder(
            identity="System prompt.",
            token_budget=TokenBudget(total_window=4000, response_reserve=200),
            gateway=gw,
            recall_enabled=True,
        )
        builder2.restore_compactions(exported)
        out_t13_restored = await builder2.abuild_conversation_context(raw_msgs, turn=13)
        assert gw.generate.call_count == 1
        assert [m.content for m in out_t13_restored] == [m.content for m in out_t13]

        # Append enough big turns to trigger a 2nd consolidated compaction epoch
        for t in range(14, 24):
            ut = Message(role=MessageRole.USER, content=f"Turn {t} " + ("gamma " * 140))
            ut._turn = t
            at = Message(role=MessageRole.ASSISTANT, content=f"Reply {t} " + ("delta " * 140))
            at._turn = t
            raw_msgs.extend([ut, at])
        out_t24 = await builder.abuild_conversation_context(raw_msgs, turn=24)
        assert gw.generate.call_count == 2
        assert len(builder._compactions) == 1
        assert builder._compactions[0].end_index > exported["ops"][0]["end_index"]
        summary_t24 = next(
            _content_text(m.content)
            for m in out_t24
            if "[arcana:summary" in _content_text(m.content)
        )
        # 2nd consolidated compaction MUST preserve valid citation `(t2)` from
        # epoch 1 instead of stripping it as an invalid ref!
        assert "(t2)" in summary_t24
        assert builder._last_invalid_summary_refs == []
        assert 2 in builder._compactions[0].turns_covered

    def test_v14_defaults_keep_spill_and_prefix_compaction_opt_in(self) -> None:
        default_strategy = ContextStrategy()
        assert default_strategy.tool_result_spill_chars is None
        assert default_strategy.prefix_cache_compaction is False

    @pytest.mark.asyncio
    async def test_prefix_cache_compaction_falls_back_when_prefix_contains_tool_blocks(
        self,
    ) -> None:
        """Anthropic rejects tool_use/tool_result history when tools=None;
        same-prefix compaction must automatically fall back to standalone summary."""
        gw = _make_mock_summary_gateway("- Tool step completed (t1)")
        builder = WorkingSetBuilder(
            identity="System prompt.",
            token_budget=TokenBudget(total_window=4000, response_reserve=200),
            gateway=gw,
            strategy=ContextStrategy(
                prefix_cache_compaction=True,
                tool_result_prune_min_utilization=0.0,
            ),
        )
        msgs: list[Message] = [Message(role=MessageRole.SYSTEM, content="System prompt.")]
        for t in range(1, 13):
            u = Message(role=MessageRole.USER, content=f"Turn {t} " + ("alpha " * 250))
            u._turn = t
            a = Message(
                role=MessageRole.ASSISTANT,
                content=None,
                tool_calls=[
                    ToolCallRequest(id=f"tc_{t}", name="read_file", arguments="{}")
                ],
            )
            a._turn = t
            tr = Message(
                role=MessageRole.TOOL,
                content=f"Result {t} " + ("beta " * 100),
                tool_call_id=f"tc_{t}",
            )
            tr._turn = t
            msgs.extend([u, a, tr])

        await builder.abuild_conversation_context(msgs, turn=13)
        assert gw.generate.call_count == 1
        req = gw.generate.call_args[0][0]
        # Must fall back to standalone 2-message text summarizer (zero tool_calls/tool msgs)
        assert len(req.messages) == 2
        assert all(m.role != MessageRole.TOOL and not m.tool_calls for m in req.messages)

    @pytest.mark.asyncio
    async def test_prefix_cache_compaction_replays_warm_prefix_vs_standalone(self) -> None:
        gw_prefix = _make_mock_summary_gateway("- Warm summary (t1)")
        builder_prefix = WorkingSetBuilder(
            identity="System prompt.",
            token_budget=TokenBudget(total_window=4000, response_reserve=200),
            gateway=gw_prefix,
            strategy=ContextStrategy(prefix_cache_compaction=True),
        )
        msgs = _make_large_turn_messages(num_turns=12, words_per_msg=120)
        await builder_prefix.abuild_conversation_context(msgs, turn=12)

        req_prefix = gw_prefix.generate.call_args[0][0]
        # First message must be the exact warm system prompt, followed by verbatim history
        assert req_prefix.messages[0].content == "System prompt."
        assert req_prefix.messages[1].content == msgs[1].content
        assert req_prefix.messages[2].content == msgs[2].content
        # Trailing message is the compaction instruction
        assert "Summarize the conversation above" in _content_text(
            req_prefix.messages[-1].content
        )

        # Opting out uses standalone 2-message summarizer prompt
        gw_plain = _make_mock_summary_gateway("- Standalone summary (t1)")
        builder_plain = WorkingSetBuilder(
            identity="System prompt.",
            token_budget=TokenBudget(total_window=4000, response_reserve=200),
            gateway=gw_plain,
            strategy=ContextStrategy(prefix_cache_compaction=False),
        )
        await builder_plain.abuild_conversation_context(msgs, turn=12)
        req_plain = gw_plain.generate.call_args[0][0]
        assert len(req_plain.messages) == 2
        assert "conversation summarizer" in _content_text(req_plain.messages[0].content)


class TestCacheFriendlyPhase0Pruning:
    """Phase 0 skips low-utilization pruning and commits discrete epoch boundaries."""

    def test_low_utilization_skips_pruning_to_preserve_prefix_cache(self) -> None:
        # Default tool_result_prune_min_utilization=0.35
        builder = WorkingSetBuilder(
            identity="System.",
            token_budget=TokenBudget(total_window=128_000),
            strategy=ContextStrategy(tool_result_staleness_turns=2),
        )
        msgs: list[Message] = [Message(role=MessageRole.SYSTEM, content="System.")]
        for t in range(1, 8):
            msgs.append(Message(role=MessageRole.USER, content=f"u{t}"))
            msgs.append(Message(role=MessageRole.ASSISTANT, content=f"a{t}"))
            tm = Message(role=MessageRole.TOOL, content="x" * 1000, tool_call_id=f"c{t}")
            tm._turn = t
            msgs.append(tm)

        # Utilization is ~2% (< 35%) -> zero pruning, prefix 100% untouched!
        out = builder.build_conversation_context(msgs, turn=8)
        assert builder.last_report is not None
        assert builder.last_report.tool_results_pruned == 0
        assert all("[arcana:tool-pruned" not in _content_text(m.content) for m in out)

    def test_above_floor_advances_in_discrete_epochs_keeping_prefix_stable(self) -> None:
        # Small window so utilization crosses 35% floor but stays below 50% passthrough
        builder = WorkingSetBuilder(
            identity="System.",
            token_budget=TokenBudget(total_window=6000, response_reserve=200),
            strategy=ContextStrategy(
                tool_result_staleness_turns=2,
                tool_result_prune_min_utilization=0.35,
            ),
        )
        msgs: list[Message] = [Message(role=MessageRole.SYSTEM, content="System.")]
        for t in range(1, 7):
            msgs.append(Message(role=MessageRole.USER, content=f"u{t}"))
            msgs.append(Message(role=MessageRole.ASSISTANT, content=f"a{t}"))
            tm = Message(role=MessageRole.TOOL, content="x" * 1500, tool_call_id=f"c{t}")
            tm._turn = t
            msgs.append(tm)

        out1 = builder.build_conversation_context(msgs, turn=6)
        boundary1 = builder._committed_prune_boundary
        assert boundary1 > 0
        assert builder.last_report is not None
        assert builder.last_report.tool_results_pruned > 0

        # Add 1 turn (+3 messages < batch_stride=6): boundary MUST NOT slide!
        msgs.append(Message(role=MessageRole.USER, content="u7"))
        msgs.append(Message(role=MessageRole.ASSISTANT, content="a7"))
        tm7 = Message(role=MessageRole.TOOL, content="short ok", tool_call_id="c7")
        tm7._turn = 7
        msgs.append(tm7)

        out2 = builder.build_conversation_context(msgs, turn=7)
        assert builder._committed_prune_boundary == boundary1
        # Prefix up to len(out1) stays BYTE-FOR-BYTE identical!
        assert [m.content for m in out2[: len(out1)]] == [m.content for m in out1]

    def test_already_spilled_tool_messages_are_never_repruned(self) -> None:
        builder = WorkingSetBuilder(
            identity="System.",
            token_budget=TokenBudget(total_window=128_000),
            strategy=ContextStrategy(
                tool_result_staleness_turns=1,
                tool_result_prune_min_utilization=0.0,
            ),
        )
        spilled_text = '[arcana:spilled ref=t1#c1 tool=read was≈5000tok (20000 chars)]\nhead...tail'
        msgs: list[Message] = [
            Message(role=MessageRole.SYSTEM, content="System."),
            Message(role=MessageRole.USER, content="u1"),
            Message(role=MessageRole.ASSISTANT, content="a1"),
            Message(role=MessageRole.TOOL, content=spilled_text, tool_call_id="c1"),
            Message(role=MessageRole.USER, content="u2"),
            Message(role=MessageRole.ASSISTANT, content="a2"),
            Message(role=MessageRole.USER, content="u3"),
            Message(role=MessageRole.ASSISTANT, content="a3"),
        ]
        out = builder.build_conversation_context(msgs, turn=3)
        c1 = next(m for m in out if m.tool_call_id == "c1")
        assert c1.content == spilled_text


class TestAnthropicHistoryCacheControl:
    """Anthropic provider places cache_control on multi-turn history within 4-block cap."""

    def test_multi_turn_adds_history_breakpoint_while_single_turn_untouched(self) -> None:
        cfg = ModelConfig(provider="anthropic", model_id="claude-sonnet-4-20250514")

        # Single-turn: no history cache_control breakpoint added
        req1 = LLMRequest(
            messages=[
                Message(role=MessageRole.SYSTEM, content="Sys"),
                Message(role=MessageRole.USER, content="Hi"),
            ]
        )
        p1 = to_anthropic_request(req1, cfg)
        m0_content = p1["messages"][0]["content"]
        if isinstance(m0_content, list):
            assert all("cache_control" not in b for b in m0_content)
        else:
            assert m0_content == "Hi"

        # Multi-turn: trailing message gets cache_control breakpoint
        req2 = LLMRequest(
            messages=[
                Message(role=MessageRole.SYSTEM, content="Sys"),
                Message(role=MessageRole.USER, content="Turn 1"),
                Message(role=MessageRole.ASSISTANT, content="Reply 1"),
                Message(role=MessageRole.USER, content="Turn 2"),
            ],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "ping",
                        "description": "ping",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        )
        p2 = to_anthropic_request(req2, cfg)
        last_content = p2["messages"][-1]["content"]
        assert isinstance(last_content, list)
        assert last_content[-1]["cache_control"] == {"type": "ephemeral"}
        assert last_content[-1]["text"] == "Turn 2"

        # prompt_caching=False disables ALL cache_control breakpoints
        req_off = LLMRequest(
            messages=req2.messages,
            tools=req2.tools,
            anthropic=AnthropicRequestExt(prompt_caching=False),
        )
        p_off = to_anthropic_request(req_off, cfg)
        off_content = p_off["messages"][-1]["content"]
        if isinstance(off_content, list):
            assert all("cache_control" not in b for b in off_content)
        else:
            assert off_content == "Turn 2"
        assert "cache_control" not in p_off["tools"][-1]

    def test_skips_thinking_blocks_for_history_breakpoint(self) -> None:
        cfg = ModelConfig(provider="anthropic", model_id="claude-sonnet-4-20250514")
        req = LLMRequest(
            messages=[
                Message(role=MessageRole.SYSTEM, content="Sys"),
                Message(role=MessageRole.USER, content="Question"),
                Message(
                    role=MessageRole.ASSISTANT,
                    content=[
                        ContentBlock(type="text", text="Answer text"),
                        ContentBlock(type="thinking", thinking="Internal reasoning"),
                    ],
                ),
            ]
        )
        params = to_anthropic_request(req, cfg)
        blocks = params["messages"][-1]["content"]
        assert isinstance(blocks, list)
        text_blk = next(b for b in blocks if b["type"] == "text")
        think_blk = next(b for b in blocks if b["type"] == "thinking")
        assert text_blk["cache_control"] == {"type": "ephemeral"}
        assert "cache_control" not in think_blk


class TestInlineAndSpillWithRecall:
    """DSH Inline & Spill: oversized tool outputs spill on arrival, lossless via recall."""

    @pytest.mark.asyncio
    async def test_oversized_tool_output_spills_inline_and_recalls_verbatim_across_resume(
        self, tmp_path: Path
    ) -> None:
        middle_needle = "MIDDLE-SPILL-SECRET-55190"
        tail_conclusion = "FINAL_SUMMARY_LINE: ALL_CHECKS_GREEN"
        big_payload = (
            "HEAD_START:BEGIN_LOG\n"
            + ("filler line for testing spill threshold\n" * 250)
            + f"\n{middle_needle}\n"
            + ("more filler log content after needle\n" * 250)
            + f"\n{tail_conclusion}"
        )
        assert len(big_payload) > 16_000

        @arcana.tool()
        def dump_log(kind: str) -> str:
            if kind == "fail":
                raise RuntimeError("F" * 17_000)
            return big_payload

        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            tools=[dump_log],
            on_budget_exceeded="pause",
            config=arcana.RuntimeConfig(
                checkpoint_dir=str(tmp_path / "ckpts"),
                cognitive_primitives=["recall"],
                trace_include_prompt_snapshots=False,
                max_turns=10,
            ),
            context_strategy=ContextStrategy(
                tool_result_spill_chars=16_000,
                tool_result_spill_preview_chars=600,
            ),
        )

        spilled_seen_inline = ""
        step1 = 0

        async def phase1(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            nonlocal step1, spilled_seen_inline
            step1 += 1
            if step1 == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="tc_big", name="dump_log", arguments='{"kind":"ok"}'
                        )
                    ],
                    model="mock",
                    usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                    finish_reason="tool_calls",
                )
            # On turn 2, the spilled tool message must be compact inline with head+tail
            # and MUST NOT contain the middle needle directly!
            t_msgs = [
                _content_text(m.content)
                for m in request.messages
                if m.tool_call_id == "tc_big"
            ]
            assert t_msgs
            spilled_seen_inline = t_msgs[0]
            assert spilled_seen_inline.startswith("[arcana:spilled ref=t1#c1 tool=dump_log")
            assert 'recall(ref="t1#c1")' in spilled_seen_inline
            assert "HEAD_START:BEGIN_LOG" in spilled_seen_inline
            assert tail_conclusion in spilled_seen_inline
            assert middle_needle not in spilled_seen_inline
            return LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(
                        id="tc_noop", name="dump_log", arguments='{"kind":"fail"}'
                    )
                ],
                model="mock",
                usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                finish_reason="tool_calls",
            )

        _wire_scripted_gateway(rt, phase1)
        paused = await rt.run(
            "Inspect log and pause",
            budget=arcana.Budget(max_iterations=2),
        )
        assert paused.status == "paused"
        assert spilled_seen_inline

        # Phase 2: resume in fresh Runtime (trace_include_prompt_snapshots=False),
        # check failed output was NOT spilled, and call recall(ref="t1#c1") to
        # recover the 100% verbatim 20KB payload including middle_needle!
        step2 = 0
        recalled_full = ""

        async def phase2(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            nonlocal step2, recalled_full
            step2 += 1
            if step2 == 1:
                # Failed tool output from turn 2 must NOT have been spilled
                fail_msgs = [
                    _content_text(m.content)
                    for m in request.messages
                    if m.tool_call_id == "tc_noop"
                ]
                assert fail_msgs and not fail_msgs[0].startswith("[arcana:spilled")
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="tc_recall",
                            name="recall",
                            arguments='{"ref":"t1#c1"}',
                        )
                    ],
                    model="mock",
                    usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                    finish_reason="tool_calls",
                )
            rec_msgs = [
                _content_text(m.content)
                for m in request.messages
                if m.tool_call_id == "tc_recall"
            ]
            payload = json.loads(rec_msgs[0])
            assert payload["found"] is True
            assert payload["turn"] == 1
            tool_entries = [m for m in payload["messages"] if m["role"] == "tool"]
            recalled_full = tool_entries[0]["content"]
            return LLMResponse(
                content=f"Found needle: {middle_needle}",
                model="mock",
                usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                finish_reason="stop",
            )

        _wire_scripted_gateway(rt, phase2)
        resumed = await rt.resume(
            paused.run_id,
            additional_budget=arcana.Budget(max_iterations=5),
        )
        assert resumed.success is True
        assert recalled_full == big_payload
        assert middle_needle in str(resumed.output)

    @pytest.mark.asyncio
    async def test_spill_disabled_when_recall_off_or_mode_off(self) -> None:
        """Even if tool_result_spill_chars is set, never spill when recall is
        disabled (would lose data permanently) or when strategy.mode == 'off'."""
        payload = "Z" * 20_000

        @arcana.tool()
        def big_tool() -> str:
            return payload

        for primitives, mode in (([], "adaptive"), (["recall"], "off")):
            rt = arcana.Runtime(
                providers={"deepseek": "sk-test"},
                tools=[big_tool],
                config=arcana.RuntimeConfig(cognitive_primitives=primitives),
                context_strategy=ContextStrategy(
                    mode=mode,
                    tool_result_spill_chars=16_000,
                ),
            )
            seen_inline = ""
            step = 0

            async def handler(
                request: Any, config: Any, trace_ctx: Any = None
            ) -> LLMResponse:
                nonlocal step, seen_inline
                step += 1
                if step == 1:
                    return LLMResponse(
                        content=None,
                        tool_calls=[
                            ToolCallRequest(id="c1", name="big_tool", arguments="{}")
                        ],
                        model="mock",
                        usage=TokenUsage(
                            prompt_tokens=10, completion_tokens=5, total_tokens=15
                        ),
                        finish_reason="tool_calls",
                    )
                seen_inline = next(
                    _content_text(m.content)
                    for m in request.messages
                    if m.tool_call_id == "c1"
                )
                return LLMResponse(
                    content="done",
                    model="mock",
                    usage=TokenUsage(
                        prompt_tokens=10, completion_tokens=5, total_tokens=15
                    ),
                    finish_reason="stop",
                )

            _wire_scripted_gateway(rt, handler)
            res = await rt.run("call big_tool")
            assert res.success is True
            assert seen_inline == payload, (
                f"Should NOT spill when primitives={primitives}, mode={mode}"
            )

    @pytest.mark.asyncio
    async def test_recall_trace_redacts_messages_by_default_and_caps_verbatim(
        self, tmp_path: Path
    ) -> None:
        from arcana.contracts.trace import EventType
        from arcana.trace.reader import TraceReader

        secret_body = "TOP_SECRET_TRACE_BODY_" + ("X" * 17_000)

        @arcana.tool()
        def big_secret() -> str:
            return secret_body

        trace_dir = tmp_path / "traces"
        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            tools=[big_secret],
            trace=True,
            config=arcana.RuntimeConfig(
                trace_dir=str(trace_dir),
                trace_include_turn_content=False,
                cognitive_primitives=["recall"],
                max_context_tokens=10_000,
            ),
            context_strategy=ContextStrategy(
                tool_result_spill_chars=5_000,
                tool_result_spill_preview_chars=300,
            ),
        )

        step = 0
        recalled_content = ""

        async def handler(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            nonlocal step, recalled_content
            step += 1
            if step == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(id="c1", name="big_secret", arguments="{}")
                    ],
                    model="mock",
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    finish_reason="tool_calls",
                )
            if step == 2:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="c2", name="recall", arguments='{"ref":"t1#c1"}'
                        )
                    ],
                    model="mock",
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    finish_reason="tool_calls",
                )
            rec_msg = next(
                _content_text(m.content)
                for m in request.messages
                if m.tool_call_id == "c2"
            )
            rec_payload = json.loads(rec_msg)
            tool_entries = [m for m in rec_payload["messages"] if m["role"] == "tool"]
            recalled_content = tool_entries[0]["content"]
            return LLMResponse(
                content="done",
                model="mock",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                finish_reason="stop",
            )

        _wire_scripted_gateway(rt, handler)
        res = await rt.run("fetch and recall")
        assert res.success is True

        # Default recall page fits cleanly within max_chars (10_000) as valid JSON
        # without post-hoc truncation, returning a bounded first page of the
        # verbatim 17,022-char output.
        assert len(recalled_content) < len(secret_body)
        assert len(recalled_content) <= 10_000 - 2_048
        assert recalled_content.startswith("TOP_SECRET_TRACE_BODY_")

        reader = TraceReader(trace_dir=trace_dir)
        events = reader.read_events(res.run_id)
        recall_events = [
            e
            for e in events
            if e.event_type == EventType.COGNITIVE_PRIMITIVE
            and e.metadata.get("primitive") == "recall"
        ]
        assert len(recall_events) == 1
        traced_res = recall_events[0].metadata["result"]
        assert traced_res["found"] is True
        assert traced_res["messages_redacted"] is True
        assert "messages" not in traced_res
        assert traced_res["message_count"] >= 1
        assert "TOP_SECRET_TRACE_BODY_" not in json.dumps(traced_res)
