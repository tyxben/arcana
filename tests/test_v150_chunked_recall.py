"""Tests for v1.5.0 Chunked Recall & Decoupled Verbatim Spill Storage.

Covers:
1. Codex's exact 15,095-char source slice under ``max_context_tokens=12_000`` +
   ``tool_result_spill_chars=2500``: ``_tool_runner`` retains all 15,095 chars
   verbatim (not capped at 9,952) and chunked ``recall(ref="t1#c1", offset=...)``
   recovers the entire payload including the final line byte-for-byte (both at
   component level and end-to-end through ``arcana.Runtime``).
2. Explicit ``offset`` & ``limit`` multi-page traversal (2,345-char payload in
   500-char pages) verifying ``total_chars``, ``stored_chars``,
   ``returned_range``, ``truncated``, ``next_offset``, and zero mutation of
   ``CognitiveHandler._turn_log``.
3. Out-of-range ``offset >= stored_chars`` returns structured ``found=True``,
   ``returned_range=(stored_chars, stored_chars)``, ``next_offset=None``,
   informative ``note``, never raises.
4. Storage-capped payload (``>200_000`` chars) accurately reports
   ``total_chars > stored_chars``, ``truncated=True``, ``next_offset=None`` on
   the final stored page, and clear disclosure ``note``.
5. Hypothesis property tests locking byte-for-byte reconstruction across
   arbitrary strings and positive chunk sizes, plus JSON-limit pagination sync.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

import arcana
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
from arcana.contracts.tool import ToolResult
from arcana.contracts.turn import TurnFacts
from arcana.runtime._tool_runner import (
    _fit_recall_json_within_limit,
    add_tool_messages,
)
from arcana.runtime.cognitive import RECALL_SPEC, CognitiveHandler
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


def _build_exact_source_slice(target_len: int = 15_095) -> tuple[str, str]:
    """Build a realistic Python source slice of exact length ``target_len``."""
    conv_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "arcana"
        / "runtime"
        / "conversation.py"
    )
    src = conv_path.read_text(encoding="utf-8")
    final_line = "\n# FINAL_SENTINEL_LINE_15095: END_OF_EXACT_SOURCE_SLICE\n"
    prefix_len = target_len - len(final_line)
    assert prefix_len > 0
    repeats = (prefix_len // max(len(src), 1)) + 1
    body = (src * repeats)[:prefix_len] + final_line
    assert len(body) == target_len
    return body, final_line.strip()


def _make_mock_agent_for_tool_runner(
    *,
    total_window: int = 12_000,
    spill_chars: int = 2_500,
    spill_preview_chars: int = 600,
    current_turn: int = 1,
) -> MagicMock:
    agent = MagicMock()
    agent._context_builder = MagicMock()
    agent._context_builder.budget = TokenBudget(total_window=total_window)
    agent._context_builder._strategy = ContextStrategy(
        mode="adaptive",
        tool_result_spill_chars=spill_chars,
        tool_result_spill_preview_chars=spill_preview_chars,
    )
    agent._context_builder._recall_enabled = True
    agent._current_turn = current_turn
    return agent


# ---------------------------------------------------------------------------
# Schema & Contract Validation
# ---------------------------------------------------------------------------


class TestRecallSchemaAndContract:
    def test_recall_spec_documents_offset_and_limit(self) -> None:
        props = RECALL_SPEC.input_schema["properties"]
        assert "offset" in props
        assert props["offset"]["type"] == "integer"
        assert props["offset"]["minimum"] == 0
        assert "limit" in props
        assert props["limit"]["type"] == "integer"
        assert props["limit"]["minimum"] == 1
        assert "next_offset" in props["offset"]["description"]
        assert "next_offset" in (RECALL_SPEC.what_to_expect or "")

    def test_recall_request_defaults_and_bounds(self) -> None:
        req = RecallRequest(ref="t1#c1")
        assert req.offset == 0
        assert req.limit is None

        req2 = RecallRequest(turn=2, offset=100, limit=500)
        assert req2.offset == 100
        assert req2.limit == 500

        with pytest.raises(ValidationError):
            RecallRequest(ref="t1#c1", offset=-1)

        with pytest.raises(ValidationError):
            RecallRequest(ref="t1#c1", limit=0)

        with pytest.raises(ValidationError):
            RecallRequest(ref="t1#c1", limit=-10)


# ---------------------------------------------------------------------------
# 1. Codex 15,095-char source slice under tight 12,000-token context window
# ---------------------------------------------------------------------------


class TestCodex15095VerbatimAndChunkedRecall:
    def test_tool_runner_stores_15095_chars_verbatim_and_pages_losslessly(self) -> None:
        source_15095, final_sentinel = _build_exact_source_slice(15_095)
        agent = _make_mock_agent_for_tool_runner(
            total_window=12_000,
            spill_chars=2_500,
            spill_preview_chars=600,
            current_turn=1,
        )
        facts = TurnFacts(
            tool_calls=[
                ToolCallRequest(
                    id="tc_src_1",
                    name="read_source_file",
                    arguments='{"path": "src/arcana/runtime/conversation.py"}',
                )
            ]
        )
        results = [
            ToolResult(
                tool_call_id="tc_src_1",
                name="read_source_file",
                success=True,
                output=source_15095,
            )
        ]

        messages: list[Message] = [Message(role=MessageRole.USER, content="Read file")]
        messages[0]._turn = 1
        add_tool_messages(agent, messages, facts, results)
        for m in messages[1:]:
            m._turn = 1

        tool_msg = messages[-1]
        assert tool_msg.role == MessageRole.TOOL
        assert isinstance(tool_msg.content, str)
        assert tool_msg.content.startswith("[arcana:spilled ref=t1#c1 ")
        # Full 15,095 chars stored verbatim — NOT capped at 9,952!
        assert tool_msg._verbatim_content == source_15095
        assert len(tool_msg._verbatim_content) == 15_095

        handler = CognitiveHandler(enabled={"recall"}, total_token_window=12_000)
        assert handler.rebuild_turn_log_from_messages(messages) == 1

        res1 = handler.handle_recall(RecallRequest(ref="t1#c1", offset=0))
        assert res1.found is True
        assert res1.total_chars == 15_095
        assert res1.stored_chars == 15_095
        assert res1.returned_range == (0, 9_952)
        assert res1.truncated is True
        assert res1.next_offset == 9_952
        assert res1.note is not None and "9952" in res1.note
        assert len(res1.model_dump_json()) <= 12_000
        chunk1 = next(m["content"] for m in res1.messages if m["role"] == "tool")
        assert len(chunk1) == 9_952

        res2 = handler.handle_recall(
            RecallRequest(ref="t1#c1", offset=res1.next_offset or 0)
        )
        assert res2.found is True
        assert res2.total_chars == 15_095
        assert res2.stored_chars == 15_095
        assert res2.returned_range == (9_952, 15_095)
        assert res2.truncated is False
        assert res2.next_offset is None
        chunk2 = next(m["content"] for m in res2.messages if m["role"] == "tool")
        assert len(chunk2) == 5_143
        assert final_sentinel in chunk2

        # Exact byte-for-byte recovery across the two pages
        assert chunk1 + chunk2 == source_15095

    @pytest.mark.asyncio
    @pytest.mark.parametrize("explicit_limit", [None, 8_000])
    async def test_end_to_end_runtime_15095_chars_under_12k_window_default_and_explicit_limit(
        self, explicit_limit: int | None
    ) -> None:
        source_15095, final_sentinel = _build_exact_source_slice(15_095)

        @arcana.tool()
        def read_source_file(path: str) -> str:
            return source_15095

        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            tools=[read_source_file],
            config=arcana.RuntimeConfig(
                cognitive_primitives=["recall"],
                max_context_tokens=12_000,
                max_turns=8,
            ),
            context_strategy=ContextStrategy(
                tool_result_spill_chars=2_500,
                tool_result_spill_preview_chars=500,
            ),
        )

        step = 0
        pages: list[dict[str, Any]] = []

        async def _scripted(
            request: Any, config: Any, trace_ctx: Any = None
        ) -> LLMResponse:
            nonlocal step
            step += 1
            if step == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="tc_read",
                            name="read_source_file",
                            arguments='{"path": "conversation.py"}',
                        )
                    ],
                    model="mock",
                    usage=TokenUsage(
                        prompt_tokens=20, completion_tokens=10, total_tokens=30
                    ),
                    finish_reason="tool_calls",
                )
            if step == 2:
                args: dict[str, Any] = {"ref": "t1#c1", "offset": 0}
                if explicit_limit is not None:
                    args["limit"] = explicit_limit
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="tc_rec_1",
                            name="recall",
                            arguments=json.dumps(args),
                        )
                    ],
                    model="mock",
                    usage=TokenUsage(
                        prompt_tokens=20, completion_tokens=10, total_tokens=30
                    ),
                    finish_reason="tool_calls",
                )

            last_tc_id = f"tc_rec_{len(pages) + 1}"
            raw_tool = next(
                _content_text(m.content)
                for m in request.messages
                if m.tool_call_id == last_tc_id
            )
            assert len(raw_tool) <= 12_000
            page = json.loads(raw_tool)
            pages.append(page)

            if page.get("next_offset") is not None:
                next_args: dict[str, Any] = {
                    "ref": "t1#c1",
                    "offset": page["next_offset"],
                }
                if explicit_limit is not None:
                    next_args["limit"] = explicit_limit
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id=f"tc_rec_{len(pages) + 1}",
                            name="recall",
                            arguments=json.dumps(next_args),
                        )
                    ],
                    model="mock",
                    usage=TokenUsage(
                        prompt_tokens=20, completion_tokens=10, total_tokens=30
                    ),
                    finish_reason="tool_calls",
                )

            return LLMResponse(
                content=f"DONE_PAGES:{len(pages)}",
                model="mock",
                usage=TokenUsage(
                    prompt_tokens=20, completion_tokens=10, total_tokens=30
                ),
                finish_reason="stop",
            )

        _wire_scripted_gateway(rt, _scripted)
        res = await rt.run("Read conversation.py and page through recall")
        assert res.success is True
        assert len(pages) == 2
        assert pages[0]["total_chars"] == 15_095
        assert pages[0]["stored_chars"] == 15_095
        assert pages[0]["truncated"] is True
        assert isinstance(pages[0]["next_offset"], int)
        assert pages[1]["truncated"] is False
        assert pages[1]["next_offset"] is None

        recovered_parts: list[str] = []
        for p in pages:
            start, end = p["returned_range"]
            tool_text = next(
                m["content"] for m in p["messages"] if m["role"] == "tool"
            )
            if explicit_limit is not None:
                # Explicit limit=8000 fits directly without JSON-limit suffix
                assert len(tool_text) == end - start
                recovered_parts.append(tool_text)
            else:
                # Default limit=12000 triggers JSON-limit trimming on page 1,
                # keeping returned_range & next_offset synced with zero byte gap
                recovered_parts.append(tool_text[: end - start])

        recovered = "".join(recovered_parts)
        assert recovered == source_15095
        assert final_sentinel in recovered


# ---------------------------------------------------------------------------
# 2. Explicit offset/limit multi-page traversal & zero _turn_log mutation
# ---------------------------------------------------------------------------


class TestExplicitMultiPageTraversalAndImmutability:
    def test_multi_page_sub_turn_traversal_and_turn_log_immutability(self) -> None:
        payload = "".join(f"[{i:04d}]" for i in range(400))[:2_345]
        assert len(payload) == 2_345

        handler = CognitiveHandler(enabled={"recall"}, total_token_window=128_000)
        handler.record_turn(
            1,
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "tc_1",
                            "name": "read_file",
                            "arguments": '{"path": "a.py"}',
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "tc_1", "content": payload},
            ],
        )
        turn_log_snapshot = copy.deepcopy(handler._turn_log)

        expected_ranges = [
            (0, 500),
            (500, 1000),
            (1000, 1500),
            (1500, 2000),
            (2000, 2345),
        ]
        chunks: list[str] = []
        offset = 0
        for idx, (exp_start, exp_end) in enumerate(expected_ranges):
            res = handler.handle_recall(
                RecallRequest(ref="t1#c1", offset=offset, limit=500)
            )
            assert res.found is True
            assert res.turn == 1
            assert res.total_chars == 2_345
            assert res.stored_chars == 2_345
            assert res.returned_range == (exp_start, exp_end)

            is_last = idx == len(expected_ranges) - 1
            assert res.truncated is (not is_last)
            assert res.next_offset == (None if is_last else exp_end)

            # Assistant tool_calls stub stays intact on every page
            asst_msgs = [m for m in res.messages if m["role"] == "assistant"]
            assert len(asst_msgs) == 1
            assert asst_msgs[0]["tool_calls"][0]["id"] == "tc_1"

            tool_msg = next(m for m in res.messages if m["role"] == "tool")
            chunks.append(tool_msg["content"])

            # Mutating returned dicts must NEVER mutate _turn_log
            tool_msg["content"] = "CALLER_MUTATED"
            asst_msgs[0]["tool_calls"][0]["name"] = "MUTATED_TOOL"

            if res.next_offset is not None:
                offset = res.next_offset

        assert "".join(chunks) == payload
        assert handler._turn_log == turn_log_snapshot

    def test_turn_level_pagination_does_not_mutate_turn_log(self) -> None:
        payload = "LINE_" * 469  # 2,345 chars
        assert len(payload) == 2_345

        handler = CognitiveHandler(enabled={"recall"}, total_token_window=128_000)
        handler.record_turn(
            1,
            [
                {"role": "user", "content": "Inspect data"},
                {"role": "assistant", "content": payload},
            ],
        )
        turn_log_snapshot = copy.deepcopy(handler._turn_log)

        parts: list[str] = []
        offset: int | None = 0
        while offset is not None:
            res = handler.handle_recall(
                RecallRequest(turn=1, offset=offset, limit=500)
            )
            assert res.found is True
            assert res.total_chars == 2_345
            assert res.stored_chars == 2_345
            asst = next(m for m in res.messages if m["role"] == "assistant")
            parts.append(asst["content"])
            offset = res.next_offset

        assert "".join(parts) == payload
        assert handler._turn_log == turn_log_snapshot


# ---------------------------------------------------------------------------
# 3. Out-of-range offset >= stored_chars
# ---------------------------------------------------------------------------


class TestOutOfRangeOffset:
    @pytest.mark.parametrize("extra", [0, 1, 50_000])
    def test_offset_at_or_beyond_stored_chars_returns_structured_result(
        self, extra: int
    ) -> None:
        payload = "hello world"
        stored = len(payload)
        handler = CognitiveHandler(enabled={"recall"}, total_token_window=12_000)
        handler.record_turn(
            1,
            [{"role": "tool", "tool_call_id": "tc_1", "content": payload}],
        )

        req_offset = stored + extra
        res = handler.handle_recall(RecallRequest(ref="t1#c1", offset=req_offset))
        assert res.found is True
        assert res.total_chars == stored
        assert res.stored_chars == stored
        assert res.returned_range == (stored, stored)
        assert res.truncated is False
        assert res.next_offset is None
        assert res.note is not None
        assert str(req_offset) in res.note
        assert str(stored) in res.note
        tool_msg = next(m for m in res.messages if m["role"] == "tool")
        assert tool_msg["content"] == ""

    def test_empty_content_with_zero_and_nonzero_offset(self) -> None:
        handler = CognitiveHandler(enabled={"recall"})
        handler.record_turn(
            1, [{"role": "tool", "tool_call_id": "tc_1", "content": ""}]
        )

        res0 = handler.handle_recall(RecallRequest(ref="t1#c1", offset=0))
        assert res0.found is True
        assert res0.total_chars == 0
        assert res0.stored_chars == 0
        assert res0.returned_range == (0, 0)
        assert res0.truncated is False
        assert res0.next_offset is None
        assert res0.note is None

        res5 = handler.handle_recall(RecallRequest(ref="t1#c1", offset=5))
        assert res5.found is True
        assert res5.returned_range == (0, 0)
        assert res5.next_offset is None
        assert res5.note is not None
        assert "5" in res5.note


# ---------------------------------------------------------------------------
# 4. Storage-capped payload (>200_000 chars)
# ---------------------------------------------------------------------------


class TestStorageCappedPayload:
    def test_payload_over_200k_caps_verbatim_and_discloses_across_pages(self) -> None:
        huge_total = 225_000
        huge_payload = ("0123456789" * (huge_total // 10))
        assert len(huge_payload) == huge_total

        agent = _make_mock_agent_for_tool_runner(
            total_window=12_000,
            spill_chars=2_500,
            spill_preview_chars=400,
            current_turn=1,
        )
        facts = TurnFacts(
            tool_calls=[
                ToolCallRequest(
                    id="tc_huge", name="dump_blob", arguments="{}"
                )
            ]
        )
        results = [
            ToolResult(
                tool_call_id="tc_huge",
                name="dump_blob",
                success=True,
                output=huge_payload,
            )
        ]
        messages: list[Message] = [Message(role=MessageRole.USER, content="Dump")]
        messages[0]._turn = 1
        add_tool_messages(agent, messages, facts, results)
        for m in messages[1:]:
            m._turn = 1

        tool_msg = messages[-1]
        assert tool_msg._verbatim_content is not None
        assert tool_msg._verbatim_content.endswith(
            f"\n[truncated: {huge_total} chars total]"
        )
        assert tool_msg._verbatim_content.startswith(huge_payload[:200_000])

        handler = CognitiveHandler(enabled={"recall"}, total_token_window=50_000)
        handler.rebuild_turn_log_from_messages(messages)

        pages_content: list[str] = []
        offset: int | None = 0
        page_count = 0
        last_res = None
        while offset is not None:
            res = handler.handle_recall(
                RecallRequest(ref="t1#c1", offset=offset, limit=50_000)
            )
            page_count += 1
            last_res = res
            assert res.found is True
            assert res.total_chars == huge_total
            assert res.stored_chars == 200_000
            assert res.total_chars > res.stored_chars
            assert res.truncated is True
            assert res.note is not None
            assert "200000" in res.note
            assert str(huge_total) in res.note
            assert "truncated" in res.note.lower()

            chunk = next(m["content"] for m in res.messages if m["role"] == "tool")
            # Synthetic storage truncation marker must NOT bleed into sliced bytes
            assert "[truncated:" not in chunk
            pages_content.append(chunk)
            offset = res.next_offset

        assert page_count == 4
        assert last_res is not None
        assert last_res.returned_range == (150_000, 200_000)
        assert last_res.truncated is True
        assert last_res.next_offset is None
        assert "".join(pages_content) == huge_payload[:200_000]

        # Out-of-range offset on storage-capped payload still discloses truncation
        oob = handler.handle_recall(RecallRequest(ref="t1#c1", offset=200_000))
        assert oob.found is True
        assert oob.returned_range == (200_000, 200_000)
        assert oob.truncated is True
        assert oob.next_offset is None
        assert oob.note is not None
        assert "200000" in oob.note
        assert str(huge_total) in oob.note


# ---------------------------------------------------------------------------
# 5. Hypothesis Property Tests
# ---------------------------------------------------------------------------


class TestChunkedRecallProperties:
    @settings(max_examples=80, deadline=None)
    @given(
        content=st.text(
            alphabet=st.characters(blacklist_categories=("Cs",)),
            min_size=0,
            max_size=3_000,
        ),
        limit=st.integers(min_value=1, max_value=1_000),
    )
    def test_paging_recovers_arbitrary_content_byte_for_byte(
        self, content: str, limit: int
    ) -> None:
        handler = CognitiveHandler(enabled={"recall"}, total_token_window=128_000)
        handler.record_turn(
            1,
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "c1", "name": "read", "arguments": "{}"}],
                },
                {"role": "tool", "tool_call_id": "c1", "content": content},
            ],
        )
        turn_log_before = copy.deepcopy(handler._turn_log)

        chunks: list[str] = []
        offset: int | None = 0
        seen_offsets: set[int] = set()
        while offset is not None:
            assert offset not in seen_offsets, "Pagination loop did not make progress!"
            seen_offsets.add(offset)
            res = handler.handle_recall(
                RecallRequest(ref="t1#c1", offset=offset, limit=limit)
            )
            assert res.found is True
            assert res.total_chars == len(content)
            assert res.stored_chars == len(content)
            exp_start = min(offset, len(content))
            exp_end = min(exp_start + limit, len(content))
            assert res.returned_range == (exp_start, exp_end)
            assert res.truncated is (exp_end < len(content))
            assert res.next_offset == (exp_end if exp_end < len(content) else None)

            tool_text = next(m["content"] for m in res.messages if m["role"] == "tool")
            assert len(tool_text) == exp_end - exp_start
            chunks.append(tool_text)
            offset = res.next_offset

        assert "".join(chunks) == content
        assert handler._turn_log == turn_log_before

    @settings(max_examples=40, deadline=None)
    @given(
        content=st.text(
            alphabet='a"\n\\\t{}[]中文0123456789',
            min_size=200,
            max_size=2_500,
        ),
        max_chars=st.integers(min_value=450, max_value=1_200),
    )
    def test_fit_recall_json_keeps_chunk_next_offset_synced_and_valid_json(
        self, content: str, max_chars: int
    ) -> None:
        handler = CognitiveHandler(enabled={"recall"}, total_token_window=len(content))
        handler.record_turn(
            1,
            [{"role": "tool", "tool_call_id": "c1", "content": content}],
        )
        res = handler.handle_recall(RecallRequest(ref="t1#c1", offset=0))
        raw_json = json.dumps(res.model_dump(), ensure_ascii=False)

        fitted = _fit_recall_json_within_limit(raw_json, max_chars)
        assert len(fitted) <= max_chars
        parsed = json.loads(fitted)
        assert parsed["found"] is True

        if len(raw_json) > max_chars:
            assert parsed["truncated"] is True
            if parsed["messages"]:
                start, end = parsed["returned_range"]
                assert start == 0
                assert 0 <= end <= len(content)
                if end < len(content):
                    assert parsed["next_offset"] == end
                tool_text = parsed["messages"][0]["content"]
                if tool_text != "[truncated]":
                    assert tool_text[: end - start] == content[start:end]
