"""Regression tests for real-world dogfooding defects fixed in v1.4.2.

Covers the 6 concrete bugs surfaced during external dogfooding of PyPI
``arcana-agent==1.4.1`` with ``anthropic==2.20.0``, Kimi Code, and MiniMax:
1. Blocker 1: ``to_anthropic_request`` silently dropped 2nd+ SYSTEM messages
   (losing ``WorkingSetBuilder`` pin blocks on the Anthropic wire).
2. Blocker 2: ``anthropic>=2.x`` removed top-level ``temperature`` from
   ``AsyncMessages.create`` / ``stream`` causing ``TypeError`` during LLM
   compression and any explicit-temperature call.
3. High 3: Empty / thinking-only LLM summaries (e.g. reasoning model hitting
   ``max_tokens=500`` with 0 visible chars) still committed a blank
   ``CompactionOp`` as ``llm_summarize``.
4. High 4: ``recall()`` reported ``found=True, note=None`` even when stored
   spill verbatim content had been truncated at storage time.
5. High 5: ``COGNITIVE_PRIMITIVE`` trace events redacted ``recall`` payloads
   by default (``trace_include_turn_content=False``) but leaked raw ``pin``
   ``args["content"]``.
6. Medium 6 & 7: Pause-time ``last_error`` persisted on resumed ``COMPLETED``
   checkpoints, and ``providers["anthropic"]["extra_headers"]`` was dropped
   in ``_provider_setup.py``.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import arcana
from arcana.context.builder import WorkingSetBuilder
from arcana.context.compression import build_llm_compression_request
from arcana.contracts.cognitive import PinEntry, PinState, RecallRequest
from arcana.contracts.context import ContextStrategy, TokenBudget
from arcana.contracts.llm import (
    AnthropicRequestExt,
    LLMRequest,
    LLMResponse,
    Message,
    MessageRole,
    ModelConfig,
    TokenUsage,
    ToolCallRequest,
)
from arcana.contracts.state import ExecutionStatus
from arcana.contracts.tool import SideEffect
from arcana.contracts.trace import EventType
from arcana.gateway.providers import anthropic as anthropic_mod
from arcana.gateway.providers.anthropic import (
    AnthropicProvider,
    _filter_unsupported_sdk_params,
    to_anthropic_request,
)
from arcana.runtime.cognitive import CognitiveHandler
from arcana.storage.sqlite import SQLiteStorageBackend
from arcana.trace.reader import TraceReader

# ---------------------------------------------------------------------------
# 1. Blocker 1: Anthropic wire preserves ALL SYSTEM messages (including pin)
# ---------------------------------------------------------------------------


class TestAnthropicMultiSystemPinPreservation:
    """Pinned facts injected as a 2nd SYSTEM message must reach Anthropic wire."""

    def test_working_set_pin_survives_to_anthropic_request(self) -> None:
        pin_text = "CRITICAL FACT: runtime/_conversation_checkpoint.py:125 catches broad Exception"
        pins = PinState(
            entries=[
                PinEntry(
                    pin_id="p_deadbeef",
                    content=pin_text,
                    label="checkpoint_risk",
                    token_count=20,
                    created_turn=2,
                    content_hash="deadbeef",
                )
            ]
        )
        builder = WorkingSetBuilder(identity="You are a release auditor.")
        builder.set_pin_state(pins)
        msgs = builder.build_conversation_context(
            [
                Message(role=MessageRole.SYSTEM, content="You are a release auditor."),
                Message(role=MessageRole.USER, content="Continue the audit."),
            ],
            turn=4,
        )
        # Sanity check: WorkingSetBuilder emits system + pinned system + user
        assert [m.role for m in msgs] == [
            MessageRole.SYSTEM,
            MessageRole.SYSTEM,
            MessageRole.USER,
        ]

        # Prompt caching enabled (default): list of content blocks
        wire_cached = to_anthropic_request(
            LLMRequest(messages=msgs),
            ModelConfig(provider="anthropic", model_id="claude-sonnet-4-20250514"),
        )
        assert isinstance(wire_cached["system"], list)
        sys_blob = wire_cached["system"][0]["text"]
        assert "You are a release auditor." in sys_blob
        assert pin_text in sys_blob
        assert "[pinned: checkpoint_risk]" in sys_blob

        # Prompt caching disabled: plain string
        wire_plain = to_anthropic_request(
            LLMRequest(
                messages=msgs,
                anthropic=AnthropicRequestExt(prompt_caching=False),
            ),
            ModelConfig(provider="anthropic", model_id="claude-sonnet-4-20250514"),
        )
        assert isinstance(wire_plain["system"], str)
        assert "You are a release auditor." in wire_plain["system"]
        assert pin_text in wire_plain["system"]

    def test_explicit_anthropic_system_still_preserves_pinned_system_message(
        self,
    ) -> None:
        req = LLMRequest(
            messages=[
                Message(role=MessageRole.SYSTEM, content="Explicit base"),
                Message(role=MessageRole.SYSTEM, content="[pinned:k1] must survive"),
                Message(role=MessageRole.USER, content="hi"),
            ],
            anthropic=AnthropicRequestExt(
                system="Explicit base",
                prompt_caching=False,
            ),
        )
        wire = to_anthropic_request(
            req,
            ModelConfig(provider="anthropic", model_id="claude-sonnet-4-20250514"),
        )
        assert wire["system"] == "Explicit base\n\n[pinned:k1] must survive"


# ---------------------------------------------------------------------------
# 2. Blocker 2: anthropic>=2.x SDK compatibility & extra_headers forwarding
# ---------------------------------------------------------------------------


class TestAnthropicSDKv2AndHeaders:
    """Ensure compatibility when anthropic SDK removes top-level ``temperature``."""

    def test_to_anthropic_request_omits_temperature_when_sdk_disallows_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            anthropic_mod, "_anthropic_sdk_supports_temperature", lambda: False
        )
        req = LLMRequest(messages=[Message(role=MessageRole.USER, content="hi")])
        cfg = ModelConfig(
            provider="anthropic",
            model_id="kimi-for-coding",
            temperature=0.0,
            max_tokens=500,
        )
        params = to_anthropic_request(req, cfg)
        assert "temperature" not in params

        # Strict v2-like signature without temperature or **kwargs must bind cleanly
        async def fake_v2_create(
            *,
            max_tokens: int,
            messages: list[Any],
            model: str,
            system: Any = None,
            timeout: float | None = None,
        ) -> Any:
            return None

        inspect.signature(fake_v2_create).bind(**params, timeout=30.0)

    def test_filter_unsupported_sdk_params_handles_strict_and_var_kwarg_callables(
        self,
    ) -> None:
        def strict_v2(*, model: str, max_tokens: int, messages: list[Any]) -> None:
            pass

        def flexible_mock(**kwargs: Any) -> None:
            pass

        raw = {
            "model": "m",
            "max_tokens": 100,
            "messages": [],
            "temperature": 0.0,
        }
        filtered = _filter_unsupported_sdk_params(strict_v2, raw)
        assert "temperature" not in filtered
        assert set(filtered.keys()) == {"model", "max_tokens", "messages"}

        kept = _filter_unsupported_sdk_params(flexible_mock, raw)
        assert kept == raw

    def test_provider_setup_forwards_extra_headers_to_anthropic_provider(self) -> None:
        rt = arcana.Runtime(
            providers={
                "anthropic": {
                    "api_key": "sk-test-fake",
                    "base_url": "https://api.kimi.com/coding",
                    "model": "kimi-for-coding",
                    "extra_headers": {
                        "User-Agent": "claude-code/1.0",
                        "X-Custom-Header": "arcana-v142",
                    },
                }
            },
            config=arcana.RuntimeConfig(default_provider="anthropic"),
        )
        provider = rt._gateway.get("anthropic")
        assert isinstance(provider, AnthropicProvider)
        assert provider._client.default_headers.get("User-Agent") == "claude-code/1.0"
        assert provider._client.default_headers.get("X-Custom-Header") == "arcana-v142"


# ---------------------------------------------------------------------------
# 3. High 3: Empty / thinking-only LLM summaries must NOT commit compaction
# ---------------------------------------------------------------------------


class TestEmptySummaryRejectionAndHeadroom:
    """Zero-char or thinking-only summaries must fall back instead of committing."""

    def test_build_llm_compression_request_provides_reasoning_headroom(self) -> None:
        msgs = [
            Message(role=MessageRole.USER, content="Inspect files " + ("x" * 300)),
            Message(role=MessageRole.ASSISTANT, content="Done " + ("y" * 300)),
        ]
        req, api_max_tokens = build_llm_compression_request(
            msgs,
            budget_tokens=400,
            goal="Audit code",
            strategy=ContextStrategy(mode="adaptive"),
            valid_turns={1},
        )
        # API max_tokens gives reasoning models headroom (>= 2048) while the
        # prompt still targets concise output (400 * 4 = 1600 chars).
        assert api_max_tokens >= 2048
        prompt_text = str(req.messages[-1].content)
        assert "1600 characters" in prompt_text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "empty_payload",
        [
            "",
            "   \n\t  ",
            "<think>Spent entire budget thinking about the audit.</think>",
        ],
    )
    async def test_empty_llm_summary_falls_back_without_committing_op(
        self, empty_payload: str
    ) -> None:
        fake_gateway = MagicMock()
        fake_gateway.default_provider = "anthropic"
        fake_gateway.list_providers.return_value = ["anthropic"]
        fake_gateway.get.return_value = MagicMock(default_model="kimi-for-coding")
        fake_gateway.generate = AsyncMock(
            return_value=LLMResponse(
                content=empty_payload,
                usage=TokenUsage(prompt_tokens=1200, completion_tokens=500, total_tokens=1700),
                model="kimi-for-coding",
                finish_reason="length",
            )
        )

        builder = WorkingSetBuilder(
            identity="You are an auditor.",
            token_budget=TokenBudget(total_window=2000, response_reserve=300),
            goal="Audit modules",
            gateway=fake_gateway,
            strategy=ContextStrategy(
                mode="adaptive",
                passthrough_threshold=0.25,
                tail_preserve_threshold=0.40,
                llm_summarize_threshold=0.95,
                tail_preserve_keep_recent=2,
                tool_result_staleness_turns=99,
            ),
            recall_enabled=True,
        )
        msgs: list[Message] = [
            Message(role=MessageRole.SYSTEM, content="You are an auditor."),
            Message(role=MessageRole.USER, content="Audit everything."),
        ]
        for i in range(1, 6):
            reps = 450 if i <= 4 else 20
            m = Message(
                role=MessageRole.USER if i % 2 else MessageRole.ASSISTANT,
                content=f"Turn {i} evidence: " + ("detail " * reps),
            )
            m._turn = i
            msgs.append(m)
        msgs.append(Message(role=MessageRole.USER, content="Summarize now."))

        out = await builder.abuild_conversation_context(msgs, turn=6)
        assert out
        # Verify the LLM summarizer was genuinely invoked and returned the empty payload
        assert fake_gateway.generate.await_count == 1
        # Empty summary must NOT be committed as a CompactionOp
        assert builder.export_compactions()["ops"] == []
        # Strategy reported on decision & report must reflect fallback, NOT llm_summarize
        assert builder.last_decision is not None
        assert builder.last_decision.strategy != "llm_summarize"
        assert builder.last_report is not None
        assert builder.last_report.strategy_used != "llm_summarize"


# ---------------------------------------------------------------------------
# 4. High 4: recall() surfaces explicit note when stored content was truncated
# ---------------------------------------------------------------------------


class TestRecallTruncationTransparency:
    """Stored verbatim truncation must be reported in ``RecallResult.note``."""

    def test_recall_reports_note_when_stored_verbatim_was_truncated(self) -> None:
        handler = CognitiveHandler(enabled=["recall"], total_token_window=12000)
        truncated_body = ("A" * 9952) + "\n[truncated: 15095 chars total]"
        handler.record_turn(
            1,
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "tc_1",
                            "name": "read_source_file",
                            "arguments": '{"path": "conversation.py"}',
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "tc_1",
                    "content": truncated_body,
                },
            ],
        )

        res = handler.handle_recall(RecallRequest(ref="t1#c1"))
        assert res.found is True
        assert res.note is not None
        assert "9952" in res.note
        assert "15095" in res.note
        assert "truncated" in res.note.lower()

    def test_recall_note_is_none_when_content_is_complete(self) -> None:
        handler = CognitiveHandler(enabled=["recall"], total_token_window=12000)
        handler.record_turn(
            1,
            [
                {
                    "role": "tool",
                    "tool_call_id": "tc_1",
                    "content": "complete untouched tool output",
                }
            ],
        )
        res = handler.handle_recall(RecallRequest(ref="t1#c1"))
        assert res.found is True
        assert res.note is None


# ---------------------------------------------------------------------------
# 5 & 6. High 5 (pin trace privacy) + Medium 6 (clear stale pause last_error)
# ---------------------------------------------------------------------------


class TestPinTracePrivacyAndResumeLastErrorClear:
    """End-to-end check for pin trace redaction and clean completed checkpoint."""

    @pytest.mark.asyncio
    async def test_resume_clears_stale_pause_last_error_and_redacts_pin_trace(
        self, tmp_path: Path
    ) -> None:
        storage = SQLiteStorageBackend(tmp_path / "resume_clean.db")
        trace_dir = tmp_path / "traces"
        try:
            call_count = 0

            class _TwoPhaseProvider:
                provider_name = "mock"
                default_model = "mock-model"
                supported_models = ["mock-model"]

                async def generate(
                    self, request: Any, config: Any, trace_ctx: Any = None
                ) -> LLMResponse:
                    nonlocal call_count
                    call_count += 1
                    if call_count == 1:
                        return LLMResponse(
                            content="Pinning sensitive finding.",
                            tool_calls=[
                                ToolCallRequest(
                                    id="tc_pin_1",
                                    name="pin",
                                    arguments='{"content": "SECRET_SOURCE_SNIPPET_42", "label": "finding"}',
                                )
                            ],
                            usage=TokenUsage(prompt_tokens=50, completion_tokens=20, total_tokens=70),
                            model="mock-model",
                            finish_reason="tool_calls",
                        )
                    return LLMResponse(
                        content="Audit finished cleanly.",
                        usage=TokenUsage(prompt_tokens=60, completion_tokens=15, total_tokens=75),
                        model="mock-model",
                        finish_reason="stop",
                    )

                async def stream(self, request: Any, config: Any, trace_ctx: Any = None):
                    raise NotImplementedError
                    yield  # pragma: no cover

                async def health_check(self) -> bool:
                    return True

            @arcana.tool(side_effect=SideEffect.READ)
            def noop() -> str:
                return "ok"

            def _make_runtime() -> arcana.Runtime:
                rt = arcana.Runtime(
                    tools=[noop],
                    storage=storage,
                    on_budget_exceeded="pause",
                    trace=True,
                    config=arcana.RuntimeConfig(
                        default_provider="mock",
                        default_model="mock-model",
                        trace_dir=str(trace_dir),
                        cognitive_primitives=["pin", "recall"],
                    ),
                )
                rt._gateway.register("mock", _TwoPhaseProvider())
                rt._gateway.set_default("mock")
                return rt

            # Phase 1: pause at max_iterations=1 (sets last_error="Iteration budget exceeded...")
            rt1 = _make_runtime()
            paused = await rt1.run(
                "Pin finding then finish.",
                budget=arcana.Budget(max_iterations=1, max_tokens=5000),
            )
            assert paused.status == "paused"

            paused_snap = await storage.get_latest_checkpoint(paused.run_id)
            assert paused_snap is not None
            paused_state = paused_snap.get("state", paused_snap)
            assert paused_state["status"] == ExecutionStatus.PAUSED.value
            assert paused_state["last_error"] is not None

            # Phase 2: fresh Runtime instance resumes to COMPLETED
            rt2 = _make_runtime()
            resumed = await rt2.resume(
                paused.run_id,
                additional_budget=arcana.Budget(max_iterations=3, max_tokens=5000),
            )
            assert resumed.success is True
            assert resumed.status == "completed"

            final_snap = await storage.get_latest_checkpoint(paused.run_id)
            assert final_snap is not None
            final_state = final_snap.get("state", final_snap)
            assert final_state["status"] == ExecutionStatus.COMPLETED.value
            assert final_state["last_error"] is None

            # Verify pin raw content was NOT written to JSONL trace by default
            reader = TraceReader(trace_dir=trace_dir)
            events = reader.read_events(paused.run_id)
            cog_events = [
                e for e in events if e.event_type == EventType.COGNITIVE_PRIMITIVE
            ]
            assert len(cog_events) == 1
            meta = cog_events[0].metadata
            assert meta["primitive"] == "pin"
            assert "content" not in meta["args"]
            assert meta["args"]["content_redacted"] is True
            assert meta["args"]["content_chars"] == len("SECRET_SOURCE_SNIPPET_42")
            raw_jsonl = (trace_dir / f"{paused.run_id}.jsonl").read_text()
            assert "SECRET_SOURCE_SNIPPET_42" not in raw_jsonl
        finally:
            await storage.close()
