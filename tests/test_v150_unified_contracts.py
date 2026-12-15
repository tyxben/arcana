"""Unified contracts & Runtime facade tests for Arcana v1.5.0 Wave 2.

Covers:
1. ``Runtime.resume(..., response_format=..., on_parse_error=...)`` cross-process
   with fresh ``Runtime`` + ``SQLiteStorageBackend``.
2. ``ChatSession.send(..., response_format=..., on_parse_error=...)`` populating
   ``ChatResponse.parsed``, ``run_id`` (matching JSONL trace file), ``stop_reason``,
   and ``rejected_tools`` with ``code == "CONFIRMATION_REJECTED"``.
3. ``ToolGateway`` confirmation denial emitting ``result.error.code == "CONFIRMATION_REJECTED"``
   and recording ``metadata["error_code"] == "CONFIRMATION_REJECTED"`` in traces.
4. Synchronous ``Runtime.reset_budget()`` zeroing cumulative spend counters and
   restoring ``budget_remaining_usd`` / ``tokens_remaining``.
5. ``Runtime.tool_names`` and ``Runtime.register_tool(...)`` supporting
   ``@arcana.tool``, ``arcana.Tool``, custom ``ToolProvider``, and plain callables,
   including lazy gateway initialization preserving runtime ``confirmation_handler``
   and ``permission_policy``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

import arcana
from arcana.contracts.guardrail import (
    GuardrailAction,
    GuardrailDecision,
    ToolGuardrailRequest,
)
from arcana.contracts.llm import LLMResponse, TokenUsage, ToolCallRequest
from arcana.contracts.permission import (
    PermissionAction,
    PermissionMatch,
    PermissionPolicy,
    PermissionRule,
)
from arcana.contracts.tool import (
    SideEffect,
    ToolCall,
    ToolErrorCategory,
    ToolResult,
    ToolSpec,
)
from arcana.contracts.trace import EventType, TraceContext
from arcana.runtime_core import Budget, ChatResponse, Runtime, RuntimeConfig
from arcana.storage.sqlite import SQLiteStorageBackend
from arcana.tool_gateway.gateway import ToolGateway
from arcana.tool_gateway.registry import ToolRegistry
from arcana.trace.writer import TraceWriter

# ---------------------------------------------------------------------------
# Test models & helpers
# ---------------------------------------------------------------------------


class AuditReport(BaseModel):
    summary: str
    severity: str
    findings: list[str]


class PlanModel(BaseModel):
    title: str
    steps: list[str]
    safe: bool = True


def _text_resp(
    text: str,
    *,
    prompt_tokens: int = 10,
    completion_tokens: int = 20,
    finish_reason: str = "stop",
) -> LLMResponse:
    return LLMResponse(
        content=text,
        tool_calls=None,
        usage=TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
        model="test-model",
        finish_reason=finish_reason,
    )


def _tool_call_resp(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    call_id: str = "tc-1",
    text: str | None = None,
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
) -> LLMResponse:
    return LLMResponse(
        content=text,
        tool_calls=[
            ToolCallRequest(
                id=call_id,
                name=tool_name,
                arguments=json.dumps(arguments),
            )
        ],
        usage=TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
        model="test-model",
        finish_reason="tool_calls",
    )


def _wire_mock_gateway(rt: Runtime, responses: list[LLMResponse]) -> AsyncMock:
    gen = AsyncMock(side_effect=responses)
    rt._gateway.generate = gen
    rt._gateway.stream = MagicMock(side_effect=NotImplementedError)
    return gen


class _CustomProvider:
    """Minimal duck-typed ToolProvider for testing dynamic registration."""

    def __init__(self, spec: ToolSpec, *, prefix: str = "custom") -> None:
        self._spec = spec
        self._prefix = prefix
        self.calls: list[ToolCall] = []

    @property
    def spec(self) -> ToolSpec:
        return self._spec

    async def execute(self, call: ToolCall) -> ToolResult:
        self.calls.append(call)
        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            success=True,
            output=f"{self._prefix}:{call.arguments}",
        )

    async def health_check(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# 1. Runtime.resume(..., response_format=..., on_parse_error=...)
# ---------------------------------------------------------------------------


class TestResumeStructuredOutput:
    @pytest.mark.asyncio
    async def test_resume_cross_process_sqlite_populates_parsed_model(
        self, tmp_path: Path
    ) -> None:
        """Cross-process resume with fresh Runtime + SQLiteStorageBackend parses AuditReport."""

        @arcana.tool(side_effect="read")
        async def inspect_logs(service: str) -> str:
            return f"logs for {service}: 3 timeout errors"

        db_path = tmp_path / "arcana_resume.db"

        # Process 1: run pauses on budget after tool call
        storage1 = SQLiteStorageBackend(db_path)
        await storage1.initialize()
        rt1 = Runtime(
            providers={"ollama": ""},
            tools=[inspect_logs],
            budget=Budget(max_tokens=10),
            config=RuntimeConfig(default_provider="ollama"),
            on_budget_exceeded="pause",
            storage=storage1,
        )
        _wire_mock_gateway(
            rt1,
            [
                _tool_call_resp(
                    "inspect_logs",
                    {"service": "auth"},
                    text="Checking auth logs...",
                )
            ],
        )

        paused = await rt1.run(
            "Audit auth service logs",
            response_format=AuditReport,
        )
        assert paused.status == "paused"
        assert paused.success is False
        assert paused.parsed is None
        await rt1.close()
        await storage1.close()

        # Process 2: brand-new SQLiteStorageBackend + fresh Runtime
        storage2 = SQLiteStorageBackend(db_path)
        await storage2.initialize()
        rt2 = Runtime(
            providers={"ollama": ""},
            tools=[inspect_logs],
            config=RuntimeConfig(default_provider="ollama"),
            on_budget_exceeded="pause",
            storage=storage2,
        )
        audit_payload = {
            "summary": "Auth timeouts detected",
            "severity": "high",
            "findings": ["3 timeout errors in auth service"],
        }
        _wire_mock_gateway(rt2, [_text_resp(json.dumps(audit_payload))])

        resumed = await rt2.resume(
            paused.run_id,
            additional_budget=Budget(max_tokens=5000),
            response_format=AuditReport,
        )
        await rt2.close()
        await storage2.close()

        assert resumed.run_id == paused.run_id
        assert resumed.success is True
        assert resumed.status == "completed"
        assert isinstance(resumed.parsed, AuditReport)
        assert resumed.output == resumed.parsed
        assert resumed.parsed.summary == "Auth timeouts detected"
        assert resumed.parsed.severity == "high"
        assert resumed.parsed.findings == ["3 timeout errors in auth service"]

    @pytest.mark.asyncio
    async def test_resume_enforces_schema_when_not_originally_saved(
        self, tmp_path: Path
    ) -> None:
        """If initial run had no response_format, resume(response_format=...) injects its schema."""

        @arcana.tool(side_effect="read")
        async def fetch_metrics(env: str) -> str:
            return f"{env}: cpu=92%"

        db_path = tmp_path / "no_saved_schema.db"
        storage1 = SQLiteStorageBackend(db_path)
        await storage1.initialize()
        rt1 = Runtime(
            providers={"ollama": ""},
            tools=[fetch_metrics],
            budget=Budget(max_tokens=10),
            config=RuntimeConfig(default_provider="ollama"),
            on_budget_exceeded="pause",
            storage=storage1,
        )
        _wire_mock_gateway(
            rt1,
            [_tool_call_resp("fetch_metrics", {"env": "prod"}, text="Collecting...")],
        )

        # No response_format passed on initial run
        paused = await rt1.run("Check prod metrics")
        assert paused.status == "paused"
        await rt1.close()
        await storage1.close()

        # Resume on fresh Runtime WITH response_format=AuditReport
        storage2 = SQLiteStorageBackend(db_path)
        await storage2.initialize()
        rt2 = Runtime(
            providers={"ollama": ""},
            tools=[fetch_metrics],
            config=RuntimeConfig(default_provider="ollama"),
            on_budget_exceeded="pause",
            storage=storage2,
        )
        seen_requests: list[Any] = []
        responses = iter(
            [
                # Turn 1 (with tools active): prose answer triggers structured-output formatting pass
                _text_resp("CPU is at 92% in prod."),
                # Formatting pass (tools=None, response_format=AuditReport schema)
                _text_resp(
                    json.dumps(
                        {
                            "summary": "Prod CPU high",
                            "severity": "medium",
                            "findings": ["cpu=92%"],
                        }
                    )
                ),
            ]
        )

        async def _capture_generate(
            request: Any, config: Any, trace_ctx: Any = None, **kwargs: Any
        ) -> LLMResponse:
            seen_requests.append(request)
            return next(responses)

        rt2._gateway.generate = _capture_generate  # type: ignore[method-assign]
        rt2._gateway.stream = MagicMock(side_effect=NotImplementedError)

        resumed = await rt2.resume(
            paused.run_id,
            additional_budget=Budget(max_tokens=5000),
            response_format=AuditReport,
        )
        await rt2.close()
        await storage2.close()

        assert resumed.success is True
        assert isinstance(resumed.parsed, AuditReport)
        assert resumed.parsed.severity == "medium"
        # Formatting call received the computed AuditReport JSON schema
        assert any(
            req.response_format == AuditReport.model_json_schema()
            for req in seen_requests
        )

    @pytest.mark.asyncio
    async def test_resume_on_parse_error_salvages_and_handles_failure(
        self, tmp_path: Path
    ) -> None:
        """on_parse_error salvages malformed output on resume; returning None fails cleanly."""

        @arcana.tool(side_effect="read")
        async def probe(target: str) -> str:
            return f"ok:{target}"

        # Case A: async on_parse_error salvages broken JSON into AuditReport
        db_salvage = tmp_path / "salvage.db"
        s1 = SQLiteStorageBackend(db_salvage)
        await s1.initialize()
        rt1 = Runtime(
            providers={"ollama": ""},
            tools=[probe],
            budget=Budget(max_tokens=10),
            config=RuntimeConfig(default_provider="ollama"),
            on_budget_exceeded="pause",
            storage=s1,
        )
        _wire_mock_gateway(rt1, [_tool_call_resp("probe", {"target": "db"})])
        paused = await rt1.run("Probe db", response_format=AuditReport)
        assert paused.status == "paused"
        await rt1.close()
        await s1.close()

        s2 = SQLiteStorageBackend(db_salvage)
        await s2.initialize()
        rt2 = Runtime(
            providers={"ollama": ""},
            tools=[probe],
            config=RuntimeConfig(default_provider="ollama"),
            on_budget_exceeded="pause",
            storage=s2,
        )
        # First response is non-JSON prose -> formatting pass returns malformed JSON
        _wire_mock_gateway(
            rt2,
            [
                _text_resp("Database healthy"),
                _text_resp("{not valid json"),
            ],
        )

        captured_errors: list[tuple[str, Exception]] = []

        async def _salvage(raw: str, err: Exception) -> AuditReport:
            captured_errors.append((raw, err))
            return AuditReport(
                summary="Salvaged report",
                severity="low",
                findings=[f"raw={raw}"],
            )

        resumed = await rt2.resume(
            paused.run_id,
            additional_budget=Budget(max_tokens=5000),
            response_format=AuditReport,
            on_parse_error=_salvage,
        )
        await rt2.close()
        await s2.close()

        assert len(captured_errors) == 1
        assert captured_errors[0][0] == "{not valid json"
        assert resumed.success is True
        assert resumed.status == "completed"
        assert isinstance(resumed.parsed, AuditReport)
        assert resumed.output == resumed.parsed
        assert resumed.parsed.summary == "Salvaged report"

        # Case B: no salvage -> success=False, status="failed", parsed=None
        db_fail = tmp_path / "fail.db"
        sf1 = SQLiteStorageBackend(db_fail)
        await sf1.initialize()
        rtf1 = Runtime(
            providers={"ollama": ""},
            tools=[probe],
            budget=Budget(max_tokens=10),
            config=RuntimeConfig(default_provider="ollama"),
            on_budget_exceeded="pause",
            storage=sf1,
        )
        _wire_mock_gateway(rtf1, [_tool_call_resp("probe", {"target": "cache"})])
        paused_fail = await rtf1.run("Probe cache", response_format=AuditReport)
        await rtf1.close()
        await sf1.close()

        sf2 = SQLiteStorageBackend(db_fail)
        await sf2.initialize()
        rtf2 = Runtime(
            providers={"ollama": ""},
            tools=[probe],
            config=RuntimeConfig(default_provider="ollama"),
            on_budget_exceeded="pause",
            storage=sf2,
        )
        _wire_mock_gateway(
            rtf2,
            [
                _text_resp("Cache status unclear"),
                _text_resp("still-broken-json"),
            ],
        )
        failed_res = await rtf2.resume(
            paused_fail.run_id,
            additional_budget=Budget(max_tokens=5000),
            response_format=AuditReport,
            on_parse_error=lambda _raw, _err: None,
        )
        await rtf2.close()
        await sf2.close()

        assert failed_res.success is False
        assert failed_res.status == "failed"
        assert failed_res.parsed is None
        assert failed_res.output == "still-broken-json"


# ---------------------------------------------------------------------------
# 2. ChatSession.send() unified ChatResponse
# ---------------------------------------------------------------------------


class TestChatSessionUnifiedResponse:
    @pytest.mark.asyncio
    async def test_chat_send_populates_parsed_run_id_stop_reason_and_rejected_tools(
        self, tmp_path: Path
    ) -> None:
        """ChatSession.send() with response_format + denied write tool populates all new fields."""
        write_executed = False

        @arcana.tool(side_effect="write")
        async def delete_record(record_id: str) -> str:
            nonlocal write_executed
            write_executed = True
            return f"deleted {record_id}"

        def deny_writes(call: ToolCall, spec: ToolSpec) -> bool:
            return False

        rt = Runtime(
            providers={"ollama": ""},
            tools=[delete_record],
            confirmation_handler=deny_writes,
            trace=True,
            config=RuntimeConfig(
                default_provider="ollama",
                trace_dir=str(tmp_path),
            ),
        )
        plan_json = json.dumps(
            {
                "title": "Safe cleanup plan",
                "steps": ["Request approval before deleting r-42"],
                "safe": True,
            }
        )
        _wire_mock_gateway(
            rt,
            [
                _tool_call_resp("delete_record", {"record_id": "r-42"}),
                _text_resp(plan_json),
            ],
        )

        async with rt.chat() as chat:
            resp = await chat.send(
                "Delete record r-42 and return a plan",
                response_format=PlanModel,
            )

        assert write_executed is False
        assert isinstance(resp, ChatResponse)
        assert isinstance(resp.parsed, PlanModel)
        assert resp.parsed.title == "Safe cleanup plan"
        assert resp.parsed.steps == ["Request approval before deleting r-42"]
        assert resp.parsed.safe is True
        assert resp.stop_reason == "completed"
        assert resp.tool_calls_made == 1

        # rejected_tools records the confirmation denial
        assert len(resp.rejected_tools) == 1
        assert resp.rejected_tools[0]["tool"] == "delete_record"
        assert resp.rejected_tools[0]["code"] == "CONFIRMATION_REJECTED"
        assert "rejected" in resp.rejected_tools[0]["message"].lower()

        # run_id matches the persisted JSONL trace file
        assert resp.run_id is not None and len(resp.run_id) > 0
        trace_file = tmp_path / f"{resp.run_id}.jsonl"
        assert trace_file.exists(), f"Expected trace file {trace_file} to exist"
        trace_events = [
            json.loads(line)
            for line in trace_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        tool_events = [
            e for e in trace_events if e["event_type"] == EventType.TOOL_CALL.value
        ]
        assert len(tool_events) == 1
        assert tool_events[0]["metadata"]["error_code"] == "CONFIRMATION_REJECTED"

    @pytest.mark.asyncio
    async def test_chat_send_on_parse_error_salvage_and_failure(self) -> None:
        """ChatSession.send() invokes on_parse_error and sets stop_reason='failed' if unsalvaged."""
        rt = Runtime(
            providers={"ollama": ""},
            config=RuntimeConfig(default_provider="ollama"),
        )
        gen = _wire_mock_gateway(
            rt,
            [
                _text_resp("not-json-first"),
                _text_resp("not-json-second"),
            ],
        )

        async with rt.chat() as chat:
            salvaged = await chat.send(
                "Plan A",
                response_format=PlanModel,
                on_parse_error=lambda raw, _err: PlanModel(
                    title="Recovered", steps=[raw], safe=False
                ),
            )
            failed = await chat.send(
                "Plan B",
                response_format=PlanModel,
                on_parse_error=lambda _raw, _err: None,
            )

        assert gen.call_args_list[0].kwargs["request"].response_format == (
            PlanModel.model_json_schema()
        )

        assert isinstance(salvaged.parsed, PlanModel)
        assert salvaged.parsed.title == "Recovered"
        assert salvaged.stop_reason == "completed"
        assert salvaged.run_id is not None

        assert failed.parsed is None
        assert failed.stop_reason == "failed"
        assert failed.run_id is not None

    @pytest.mark.asyncio
    async def test_chat_send_stop_reason_max_turns(self) -> None:
        """Exhausting max_turns_per_message surfaces stop_reason='max_turns'."""

        @arcana.tool(side_effect="read")
        def echo(text: str) -> str:
            return text

        rt = Runtime(
            providers={"ollama": ""},
            tools=[echo],
            config=RuntimeConfig(default_provider="ollama"),
        )
        _wire_mock_gateway(
            rt,
            [_tool_call_resp("echo", {"text": "loop"})],
        )

        async with rt.chat(max_turns_per_message=1) as chat:
            resp = await chat.send("Keep calling echo")

        assert resp.stop_reason == "max_turns"
        assert resp.run_id is not None
        assert resp.tool_calls_made == 1
        assert resp.rejected_tools == []


# ---------------------------------------------------------------------------
# 3. ToolGateway confirmation denial error code & trace metadata
# ---------------------------------------------------------------------------


class TestToolGatewayConfirmationRejectedCode:
    @pytest.mark.asyncio
    async def test_write_tool_denial_emits_code_and_trace_metadata(
        self, tmp_path: Path
    ) -> None:
        spec = ToolSpec(
            name="write_file",
            description="Write a file",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            side_effect=SideEffect.WRITE,
        )
        provider = _CustomProvider(spec)
        registry = ToolRegistry()
        registry.register(provider)
        writer = TraceWriter(trace_dir=tmp_path)
        gw = ToolGateway(
            registry=registry,
            trace_writer=writer,
            confirmation_callback=lambda _call, _spec: False,  # type: ignore[arg-type]
        )

        trace_ctx = TraceContext(run_id="gw-deny-run")
        result = await gw.call(
            ToolCall(id="c1", name="write_file", arguments={"path": "/tmp/x"}),
            trace_ctx=trace_ctx,
        )

        assert result.success is False
        assert result.error is not None
        assert result.error.category == ToolErrorCategory.CONFIRMATION_REQUIRED
        assert result.error.code == "CONFIRMATION_REJECTED"
        assert "rejected" in result.error.message.lower()
        assert provider.calls == []

        events = [
            json.loads(line)
            for line in (tmp_path / "gw-deny-run.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert len(events) == 1
        assert events[0]["event_type"] == EventType.TOOL_CALL.value
        assert events[0]["metadata"]["error_code"] == "CONFIRMATION_REJECTED"

    @pytest.mark.asyncio
    async def test_policy_ask_and_guardrail_approval_denials_consistent(
        self, tmp_path: Path
    ) -> None:
        spec = ToolSpec(
            name="read_db",
            description="Read database",
            input_schema={"type": "object", "properties": {}},
            side_effect=SideEffect.READ,
        )
        provider = _CustomProvider(spec)
        registry = ToolRegistry()
        registry.register(provider)
        writer = TraceWriter(trace_dir=tmp_path)

        # Policy ASK denied
        policy = PermissionPolicy(
            rules=[
                PermissionRule(
                    id="ask-read-db",
                    action=PermissionAction.ASK,
                    reason="DB reads require operator approval",
                    match=PermissionMatch(tool_names=["read_db"]),
                )
            ]
        )
        gw_policy = ToolGateway(
            registry=registry,
            trace_writer=writer,
            permission_policy=policy,
            confirmation_callback=lambda _c, _s: False,  # type: ignore[arg-type]
        )
        res_policy = await gw_policy.call(
            ToolCall(id="c2", name="read_db", arguments={}),
            trace_ctx=TraceContext(run_id="gw-policy-ask-deny"),
        )
        assert res_policy.success is False
        assert res_policy.error is not None
        assert res_policy.error.code == "CONFIRMATION_REJECTED"
        assert res_policy.error.message == "DB reads require operator approval"

        policy_events = [
            json.loads(line)
            for line in (tmp_path / "gw-policy-ask-deny.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert policy_events[0]["metadata"]["error_code"] == "CONFIRMATION_REJECTED"

        # Guardrail REQUIRE_APPROVAL denied by sync confirmation_callback
        def require_approval(req: ToolGuardrailRequest) -> GuardrailDecision:
            return GuardrailDecision(
                guardrail_name="db-approval",
                action=GuardrailAction.REQUIRE_APPROVAL,
                reason="Guardrail requires approval for read_db",
            )

        gw_guardrail = ToolGateway(
            registry=registry,
            trace_writer=writer,
            guardrails=[require_approval],
            confirmation_callback=lambda _c, _s: False,  # type: ignore[arg-type]
        )
        res_guardrail = await gw_guardrail.call(
            ToolCall(id="c3", name="read_db", arguments={}),
            trace_ctx=TraceContext(run_id="gw-guardrail-deny"),
        )
        assert res_guardrail.success is False
        assert res_guardrail.error is not None
        assert res_guardrail.error.code == "CONFIRMATION_REJECTED"

        guardrail_events = [
            json.loads(line)
            for line in (tmp_path / "gw-guardrail-deny.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if json.loads(line)["event_type"] == EventType.TOOL_CALL.value
        ]
        assert len(guardrail_events) == 1
        assert guardrail_events[0]["metadata"]["error_code"] == "CONFIRMATION_REJECTED"


# ---------------------------------------------------------------------------
# 4. Runtime.reset_budget()
# ---------------------------------------------------------------------------


class TestRuntimeResetBudget:
    @pytest.mark.asyncio
    async def test_reset_budget_zeroes_usage_and_restores_remaining(self) -> None:
        rt = Runtime(
            providers={"ollama": ""},
            budget=Budget(max_cost_usd=2.5, max_tokens=10_000),
            config=RuntimeConfig(default_provider="ollama"),
        )
        _wire_mock_gateway(
            rt,
            [
                _text_resp("first answer", prompt_tokens=400, completion_tokens=200),
                _text_resp("second answer", prompt_tokens=100, completion_tokens=50),
            ],
        )

        r1 = await rt.run("first task")
        assert r1.success is True
        assert rt.tokens_used == 600
        assert rt.budget_used_usd > 0.0
        assert rt.budget_remaining_usd is not None
        assert rt.budget_remaining_usd < 2.5
        assert rt.tokens_remaining == 9_400

        # Synchronous call (no await)
        ret = rt.reset_budget()
        assert ret is None
        assert rt.budget_used_usd == 0.0
        assert rt.tokens_used == 0
        assert rt.budget_remaining_usd == 2.5
        assert rt.tokens_remaining == 10_000

        # Subsequent spend accumulates cleanly from zero
        r2 = await rt.run("second task")
        assert r2.success is True
        assert rt.tokens_used == 150
        assert rt.tokens_remaining == 9_850
        assert rt.budget_used_usd == pytest.approx(r2.cost_usd)


# ---------------------------------------------------------------------------
# 5. Runtime.tool_names & Runtime.register_tool(...)
# ---------------------------------------------------------------------------


class TestRuntimeToolRegistration:
    def test_tool_names_empty_when_no_tools_registered(self) -> None:
        rt = Runtime(
            providers={"ollama": ""},
            config=RuntimeConfig(default_provider="ollama"),
        )
        assert rt.tool_names == []
        assert rt.tools == []

    @pytest.mark.asyncio
    async def test_register_tool_accepts_decorator_tool_provider_and_callable(
        self,
    ) -> None:
        @arcana.tool(side_effect="read")
        async def lookup_user(user_id: str) -> str:
            """Look up a user by ID."""
            return f"user:{user_id}"

        def raw_calc(a: int, b: int) -> int:
            """Add two integers."""
            return a + b

        wrapped_calc = arcana.Tool(fn=raw_calc, name="wrapped_calc")

        custom_provider = _CustomProvider(
            ToolSpec(
                name="custom_mcp_tool",
                description="Custom provider tool",
                input_schema={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
                side_effect=SideEffect.READ,
            ),
            prefix="mcp",
        )

        def ping_host(host: str, count: int = 1) -> str:
            """Ping a host."""
            return f"pong:{host}x{count}"

        rt = Runtime(
            providers={"ollama": ""},
            tools=[],
            config=RuntimeConfig(default_provider="ollama"),
        )
        assert rt._tool_gateway is None
        assert rt.tool_names == []

        assert rt.register_tool(lookup_user) == "lookup_user"
        assert rt.register_tool(wrapped_calc) == "wrapped_calc"
        assert rt.register_tool(custom_provider) == "custom_mcp_tool"
        assert rt.register_tool(ping_host) == "ping_host"

        expected = ["lookup_user", "wrapped_calc", "custom_mcp_tool", "ping_host"]
        assert rt.tool_names == expected
        assert rt.tools == expected
        assert rt._tool_gateway is not None

        r_dec = await rt._tool_gateway.call(
            ToolCall(id="1", name="lookup_user", arguments={"user_id": "u7"})
        )
        assert r_dec.success and r_dec.output == "user:u7"

        r_wrap = await rt._tool_gateway.call(
            ToolCall(id="2", name="wrapped_calc", arguments={"a": 3, "b": 4})
        )
        assert r_wrap.success and r_wrap.output == 7

        r_prov = await rt._tool_gateway.call(
            ToolCall(id="3", name="custom_mcp_tool", arguments={"query": "status"})
        )
        assert r_prov.success and "status" in str(r_prov.output)

        r_plain = await rt._tool_gateway.call(
            ToolCall(id="4", name="ping_host", arguments={"host": "db.local", "count": 2})
        )
        assert r_plain.success and r_plain.output == "pong:db.localx2"

        with pytest.raises(TypeError):
            rt.register_tool(12345)

    @pytest.mark.asyncio
    async def test_register_tool_on_empty_runtime_preserves_confirmation_and_policy(
        self, tmp_path: Path
    ) -> None:
        """Lazy ToolGateway init via register_tool() preserves confirmation_handler, permission_policy, and trace."""
        write_ran = False
        secret_ran = False
        confirm_calls: list[str] = []

        @arcana.tool(side_effect="write")
        def write_note(body: str) -> str:
            nonlocal write_ran
            write_ran = True
            return body

        @arcana.tool(side_effect="read")
        def secret_read(key: str) -> str:
            nonlocal secret_ran
            secret_ran = True
            return f"secret:{key}"

        def deny_writes(call: ToolCall, spec: ToolSpec) -> bool:
            confirm_calls.append(call.name)
            return False

        policy = PermissionPolicy(
            rules=[
                PermissionRule(
                    id="deny-secret-read",
                    action=PermissionAction.DENY,
                    reason="Secret reads are forbidden by runtime policy",
                    match=PermissionMatch(tool_names=["secret_read"]),
                )
            ]
        )

        rt = Runtime(
            providers={"ollama": ""},
            tools=[],
            confirmation_handler=deny_writes,
            permission_policy=policy,
            trace=True,
            config=RuntimeConfig(
                default_provider="ollama",
                trace_dir=str(tmp_path),
            ),
        )
        assert rt._tool_gateway is None

        assert rt.register_tool(write_note) == "write_note"
        assert rt.register_tool(secret_read) == "secret_read"
        assert rt.tool_names == ["write_note", "secret_read"]

        _wire_mock_gateway(
            rt,
            [
                _tool_call_resp("write_note", {"body": "hello"}, call_id="tc-w"),
                _tool_call_resp("secret_read", {"key": "token"}, call_id="tc-s"),
                _text_resp("Both actions were blocked."),
            ],
        )

        result = await rt.run("Try writing a note and reading a secret")
        assert result.success is True
        assert write_ran is False
        assert secret_ran is False
        assert confirm_calls == ["write_note"]

        trace_file = tmp_path / f"{result.run_id}.jsonl"
        assert trace_file.exists()
        tool_events = [
            json.loads(line)
            for line in trace_file.read_text(encoding="utf-8").splitlines()
            if json.loads(line)["event_type"] == EventType.TOOL_CALL.value
        ]
        codes_by_tool = {
            e["tool_call"]["name"]: e["metadata"].get("error_code")
            for e in tool_events
        }
        assert codes_by_tool == {
            "write_note": "CONFIRMATION_REJECTED",
            "secret_read": "PERMISSION_DENIED",
        }
