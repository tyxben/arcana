"""Tests for v1.4.1 runtime_core.py & _session.py internal decomposition.

Verifies:
1. Extracted ``_provider_setup`` and ``_orchestration`` obey AST Redline 3
   (no runtime imports of ``arcana.sdk`` or ``arcana.runtime_core``) and work
   identically through ``Runtime`` (multi-provider setup + fallback order,
   ``Runtime.chain()``, ``Runtime.run_batch()``, ``Runtime.budget_scope()``).
2. ``Session.run()`` and ``Runtime.stream()`` both delegate to the single
   canonical ``arcana.runtime._structured_output.validate_structured_output``
   helper (including ``<think>`` + markdown fences + ``[DONE]`` stripping and
   sync/async ``on_parse_error`` recovery).
3. ``Runtime`` public surface stays 100% identical (zero new public APIs or
   init parameters) while attaching internal ``self._authority``.
"""

from __future__ import annotations

import ast
import inspect
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import BaseModel

import arcana
from arcana import _orchestration, _provider_setup, runtime_core
from arcana.contracts.llm import (
    LLMRequest,
    LLMResponse,
    ModelConfig,
    StreamChunk,
    TokenUsage,
)
from arcana.contracts.permission import (
    PermissionAction,
    PermissionMatch,
    PermissionPolicy,
    PermissionRule,
)
from arcana.contracts.streaming import StreamEventType
from arcana.contracts.tool import SideEffect, ToolSpec
from arcana.gateway.base import ModelGateway
from arcana.gateway.registry import ModelGatewayRegistry
from arcana.runtime import _structured_output
from arcana.runtime._authority import _Authority
from arcana.runtime_core import (
    Budget,
    BudgetScope,
    ChainStep,
    RunResult,
    Runtime,
    RuntimeConfig,
)

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "arcana"

EXPECTED_RUNTIME_PUBLIC = frozenset(
    {
        # Lifecycle / hooks
        "on",
        "off",
        "close",
        "connect_mcp",
        # Core execution
        "run",
        "resume",
        "stream",
        "session",
        "chat",
        "create_chat_session",
        # Orchestration & scoping
        "chain",
        "run_batch",
        "budget_scope",
        "reset_budget",
        "collaborate",
        "register_tool",
        # Deprecated graph helpers (preserved for backward compat)
        "graph",
        "make_llm_node",
        "make_tool_node",
        # Properties
        "budget_remaining_usd",
        "budget_used_usd",
        "tokens_remaining",
        "tokens_used",
        "providers",
        "fallback_order",
        "tools",
        "tool_names",
        "namespace",
        "memory",
    }
)


class _Report(BaseModel):
    topic: str
    score: int


class _ScriptedGateway(ModelGateway):
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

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
        text = self._responses.pop(0)
        return LLMResponse(
            content=text,
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            model=config.model_id,
            finish_reason="stop",
        )

    async def stream(
        self, request: LLMRequest, config: ModelConfig, trace_ctx: Any = None
    ) -> AsyncIterator[StreamChunk]:
        resp = await self.generate(request, config, trace_ctx=trace_ctx)
        if resp.content:
            yield StreamChunk(type="text_delta", text=resp.content)
        yield StreamChunk(
            type="done",
            finish_reason=resp.finish_reason,
            usage=resp.usage,
        )


def _runtime_with_replies(replies: list[str]) -> Runtime:
    rt = Runtime(
        providers={"deepseek": "sk-test"},
        config=RuntimeConfig(default_provider="deepseek", default_model="deepseek-chat"),
    )
    reg = ModelGatewayRegistry()
    reg.register("deepseek", _ScriptedGateway(replies))
    reg.set_default("deepseek")
    rt._gateway = reg
    return rt


# ---------------------------------------------------------------------------
# 1. AST Redlines & Module Decomposition
# ---------------------------------------------------------------------------


class TestDecompositionBoundaries:
    def test_extracted_modules_obey_redline_3_ast_rules(self) -> None:
        from tests.test_architecture_boundaries import _collect_arcana_imports

        for fname in ("_provider_setup.py", "_orchestration.py"):
            path = SRC_ROOT / fname
            assert path.exists(), f"{fname} must exist under src/arcana/"
            runtime_targets = {
                target
                for _, target in _collect_arcana_imports(
                    path, include_type_checking=False
                )
            }
            assert "sdk" not in runtime_targets, f"{fname} imports arcana.sdk at runtime"
            assert "runtime_core" not in runtime_targets, (
                f"{fname} imports arcana.runtime_core at runtime"
            )

    def test_session_and_runtime_core_have_no_duplicated_fence_stripping(self) -> None:
        """Neither _session.py nor runtime_core.py should call strip_code_fences directly."""
        for fname in ("_session.py", "runtime_core.py"):
            tree = ast.parse((SRC_ROOT / fname).read_text(encoding="utf-8"))
            calls = [
                node.lineno
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and (
                    (isinstance(node.func, ast.Name) and node.func.id == "strip_code_fences")
                    or (
                        isinstance(node.func, ast.Attribute)
                        and node.func.attr == "strip_code_fences"
                    )
                )
            ]
            assert not calls, (
                f"{fname} still calls strip_code_fences directly on lines {calls}; "
                "use arcana.runtime._structured_output.validate_structured_output"
            )

    def test_reexports_identity_preserved(self) -> None:
        from arcana.utils.text import strip_code_fences

        assert runtime_core.strip_code_fences is strip_code_fences
        assert runtime_core.BudgetScope is _orchestration.BudgetScope
        assert arcana.BudgetScope is BudgetScope


# ---------------------------------------------------------------------------
# 2. Extracted _provider_setup & Multi-Provider Setup
# ---------------------------------------------------------------------------


class TestProviderSetupExtraction:
    def test_multi_provider_setup_and_fallback_order(self) -> None:
        rt = Runtime(
            providers={
                "deepseek": {"api_key": "sk-ds", "temperature": 0.4, "max_retries": 1},
                "openai": {"api_key": "sk-oa", "model": "gpt-4.1", "json_schema": False},
                "custom_gw": {
                    "api_key": "sk-custom",
                    "base_url": "https://example.invalid/v1",
                    "model": "custom-1",
                    "extra_headers": {"X-Trace": "yes"},
                },
            },
            config=RuntimeConfig(default_provider="deepseek"),
        )
        assert rt.providers == ["deepseek", "openai", "custom_gw"]
        assert rt.fallback_order == ["deepseek", "openai", "custom_gw"]

        ds_cfg = rt._resolve_model_config()
        assert ds_cfg.provider == "deepseek"
        assert ds_cfg.temperature == pytest.approx(0.4)

        oa_prov = rt._gateway.get("openai")
        assert oa_prov is not None
        assert oa_prov.default_model == "gpt-4.1"
        assert oa_prov.profile.json_schema is False

        custom_cfg = _provider_setup.resolve_override_model_config(
            config=rt._config,
            gateway=rt._gateway,
            provider="custom_gw",
            temperature=0.2,
            build_fn=rt._build_model_config,
        )
        assert custom_cfg.provider == "custom_gw"
        assert custom_cfg.model_id == "custom-1"
        assert custom_cfg.temperature == pytest.approx(0.2)

    def test_unknown_provider_raises_clear_error(self) -> None:
        with pytest.raises(ValueError, match="Unknown provider 'nonexistent'"):
            _provider_setup.setup_providers(
                {"nonexistent": "sk-x"},
                default_provider="nonexistent",
            )


# ---------------------------------------------------------------------------
# 3. Extracted _orchestration (chain, run_batch, budget_scope)
# ---------------------------------------------------------------------------


class TestOrchestrationExtraction:
    @pytest.mark.asyncio
    async def test_chain_sequential_and_parallel_branches_via_orchestration(self) -> None:
        rt = Runtime(
            providers={"ollama": ""},
            config=RuntimeConfig(default_provider="ollama"),
        )
        seen: list[dict[str, Any]] = []

        async def _fake_run(goal: str, **kwargs: Any) -> RunResult:
            seen.append({"goal": goal, **kwargs})
            return RunResult(
                output=f"out:{goal}",
                success=True,
                status="completed",
                tokens_used=20,
                cost_usd=0.01,
                run_id=f"r-{len(seen)}",
            )

        rt.run = _fake_run  # type: ignore[method-assign]

        result = await rt.chain(
            [
                ChainStep(name="s1", goal="step1"),
                [
                    ChainStep(name="b1", goal="branch1", provider="openai"),
                    ChainStep(name="b2", goal="branch2", model="gpt-4.1-mini"),
                ],
                ChainStep(name="final", goal="merge"),
            ],
            input="seed",
            budget=Budget(max_cost_usd=1.0, max_tokens=1000),
        )

        assert result.success is True
        assert result.status == "completed"
        assert result.output == "out:merge"
        assert result.steps["s1"] == "out:step1"
        assert result.steps["b1"] == "out:branch1"
        assert result.steps["b2"] == "out:branch2"
        assert result.total_tokens == 80
        assert result.total_cost_usd == pytest.approx(0.04)

        merge_call = seen[-1]
        assert "[b1]:\nout:branch1" in str(merge_call["context"])
        assert "[b2]:\nout:branch2" in str(merge_call["context"])

    @pytest.mark.asyncio
    async def test_run_batch_and_budget_scope_via_orchestration(self) -> None:
        rt = Runtime(
            providers={"ollama": ""},
            config=RuntimeConfig(default_provider="ollama"),
        )

        async def _fake_run(goal: str, **kwargs: Any) -> RunResult:
            if goal == "boom":
                raise RuntimeError("kaboom")
            return RunResult(
                output=f"ok:{goal}",
                success=True,
                status="completed",
                tokens_used=30,
                cost_usd=0.02,
                run_id=f"r-{goal}",
            )

        rt.run = _fake_run  # type: ignore[method-assign]

        batch = await rt.run_batch(
            [{"goal": "a"}, {"goal": "boom"}, {"goal": "b"}],
            concurrency=2,
        )
        assert batch.succeeded == 2
        assert batch.failed == 1
        assert batch.results[0].output == "ok:a"
        assert batch.results[1].status == "failed"
        assert batch.results[2].output == "ok:b"

        async with rt.budget_scope(max_cost_usd=0.10, max_tokens=500) as scope:
            assert isinstance(scope, BudgetScope)
            res = await scope.run("scoped")
            assert res.output == "ok:scoped"
            assert scope.tokens_used == 30
            assert scope.budget_used_usd == pytest.approx(0.02)
            assert scope.tokens_remaining == 470


# ---------------------------------------------------------------------------
# 4. Unified validate_structured_output across Session.run() & Runtime.stream()
# ---------------------------------------------------------------------------


class TestUnifiedStructuredOutputValidation:
    @pytest.mark.asyncio
    async def test_run_and_stream_both_invoke_canonical_validate_structured_output(
        self,
    ) -> None:
        raw = '<think>reasoning...</think>\n```json\n{"topic": "kernel", "score": 99}\n``` [DONE]'
        rt_run = _runtime_with_replies([raw])
        rt_stream = _runtime_with_replies([raw])

        with patch(
            "arcana.runtime._structured_output.validate_structured_output",
            wraps=_structured_output.validate_structured_output,
        ) as spy:
            run_res = await rt_run.run(
                "Give report", auto_route=False, response_format=_Report
            )
            stream_events = [
                ev
                async for ev in rt_stream.stream(
                    "Give report", auto_route=False, response_format=_Report
                )
            ]

        assert spy.await_count == 2
        done = [e for e in stream_events if e.event_type == StreamEventType.RUN_COMPLETE][-1]

        assert run_res.success is True
        assert run_res.status == "completed"
        assert run_res.parsed == _Report(topic="kernel", score=99)
        assert run_res.output == _Report(topic="kernel", score=99)

        assert done.status == "completed"
        assert done.error is None
        assert done.metadata["structured_output"] == {"topic": "kernel", "score": 99}
        assert _Report.model_validate(json.loads(done.content or "")) == run_res.parsed

    @pytest.mark.asyncio
    @pytest.mark.parametrize("callback_kind", ["sync_model", "async_dict", "returns_none", "raises"])
    async def test_run_and_stream_agree_on_on_parse_error_recovery_and_failure(
        self, callback_kind: str
    ) -> None:
        bad_raw = "<think>oops</think>\n```json\n{\"topic\": \"x\", \"score\": \"bad\"}\n```"
        rt_run = _runtime_with_replies([bad_raw])
        rt_stream = _runtime_with_replies([bad_raw])

        cb: Any
        if callback_kind == "sync_model":

            def _sync_fix(_raw: Any, _err: Exception) -> _Report:
                return _Report(topic="fixed-sync", score=7)

            cb = _sync_fix
            expect_ok = True
            expected_dict = {"topic": "fixed-sync", "score": 7}
        elif callback_kind == "async_dict":

            async def _async_fix(_raw: Any, _err: Exception) -> dict[str, Any]:
                return {"topic": "fixed-async", "score": 8}

            cb = _async_fix
            expect_ok = True
            expected_dict = {"topic": "fixed-async", "score": 8}
        elif callback_kind == "returns_none":

            def _return_none(_raw: Any, _err: Exception) -> None:
                return None

            cb = _return_none
            expect_ok = False
            expected_dict = None
        else:

            def _boom(_raw: Any, _err: Exception) -> Any:
                raise RuntimeError("fixer failed")

            cb = _boom
            expect_ok = False
            expected_dict = None

        run_res = await rt_run.run(
            "Report",
            auto_route=False,
            response_format=_Report,
            on_parse_error=cb,
        )
        stream_events = [
            ev
            async for ev in rt_stream.stream(
                "Report",
                auto_route=False,
                response_format=_Report,
                on_parse_error=cb,
            )
        ]
        done = [e for e in stream_events if e.event_type == StreamEventType.RUN_COMPLETE][-1]

        assert run_res.status == done.status
        if expect_ok:
            assert run_res.success is True
            assert run_res.status == "completed"
            assert isinstance(run_res.parsed, _Report)
            assert run_res.output == run_res.parsed
            assert run_res.parsed.model_dump(mode="json") == expected_dict
            assert done.metadata["structured_output"] == expected_dict
            assert done.error is None
        else:
            assert run_res.success is False
            assert run_res.status == "failed"
            assert run_res.parsed is None
            assert done.status == "failed"
            assert done.error is not None
            assert "structured_output" not in done.metadata


# ---------------------------------------------------------------------------
# 5. Runtime Public Surface & Internal _Authority Attachment
# ---------------------------------------------------------------------------


class TestRuntimePublicSurfaceAndInternalAuthority:
    def test_runtime_public_surface_stays_exact_with_zero_new_public_apis(self) -> None:
        rt = Runtime(
            providers={"ollama": ""},
            config=RuntimeConfig(default_provider="ollama"),
        )
        actual_public = {n for n in dir(rt) if not n.startswith("_")}
        assert actual_public == EXPECTED_RUNTIME_PUBLIC

        init_params = set(inspect.signature(Runtime.__init__).parameters)
        assert "authority" not in init_params
        assert "allowed_tools" not in init_params
        assert not hasattr(rt, "authority")

    def test_runtime_attaches_private_root_authority(self) -> None:
        policy = PermissionPolicy(
            rules=[
                PermissionRule(
                    id="deny-write",
                    action=PermissionAction.DENY,
                    reason="read-only runtime",
                    match=PermissionMatch(side_effects=[SideEffect.WRITE]),
                )
            ]
        )

        def approver(_call: Any, _spec: Any) -> bool:
            return True

        rt = Runtime(
            providers={"ollama": ""},
            config=RuntimeConfig(default_provider="ollama"),
            permission_policy=policy,
            confirmation_handler=approver,
        )

        assert isinstance(rt._authority, _Authority)
        assert rt._authority.permission_policy is policy
        assert rt._authority.approval_callback is approver

        write_spec = ToolSpec(
            name="write_file",
            description="write",
            input_schema={"type": "object", "properties": {}},
            side_effect=SideEffect.WRITE,
        )
        decision = rt._authority.evaluate(write_spec)
        assert decision is not None and decision.action == PermissionAction.DENY
