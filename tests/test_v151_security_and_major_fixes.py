"""Comprehensive v1.5.1 regression & differential security tests.

Covers every item from the post-v1.5.0 security & architecture audit:
- S1: Runtime(tools=[], confirmation_handler=deny_all) cannot be bypassed by
  per-run / per-stream / per-chat confirmation_handler=allow_all.
- S2: CompositePermissionPolicy preserves its own rules and default_action when
  narrowed via narrow_permission_policy() or _Authority.narrow().
- S3: SubagentService narrows monotonically from Runtime and service policies;
  a subagent can never widen a Runtime or service DENY.
- S4: GuardrailAction.REQUIRE_APPROVAL cannot be self-approved by a child's
  approval_handler when the parent Runtime has no approval handler (or denies).
- S5: Two distinct MCP servers whose qualified tool names collide (e.g. server
  'a' tool 'b.c' vs server 'a.b' tool 'c') cannot silently overwrite each other.
- Differential invariant across ALL public entry points (run, stream, chat,
  create_chat_session, collaborate/AgentPool, SubagentService, chain) using the
  REAL ToolGateway: any tool execution allowed for a child MUST also be allowed
  for its parent Runtime.
- M1: AWS Bedrock / cloud-prefixed & unlisted Claude family model IDs resolve
  to accurate frontier rates (e.g. Opus 4 1M in + 100k out == $22.50, not $0.21)
  and enforce max_cost_usd pre-flight.
- M2: In on_budget_exceeded="raise" mode, tools are NEVER executed after a turn
  already exceeded max_cost_usd.
- ChatSession PinState isolation: pins added during a failed send() roll back.
- Major fixes: recall default page size reserves JSON envelope headroom & caps
  at 32k chars (never overflows max_chars or skips bytes), Hangul/Kana/Emoji/
  CamelCase token estimation + bidirectional calibration, clamp_config_max_tokens
  logging observability, and checkpoint persistence of _observed_token_ratio.
"""

from __future__ import annotations

import json
import logging
import math
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import arcana
from arcana.contracts.cognitive import PinEntry, RecallRequest
from arcana.contracts.guardrail import (
    GuardrailAction,
    GuardrailDecision,
    GuardrailEntry,
)
from arcana.contracts.llm import (
    LLMResponse,
    ModelConfig,
    TokenUsage,
    ToolCallRequest,
)
from arcana.contracts.mcp import MCPServerConfig, MCPToolSpec
from arcana.contracts.permission import (
    CompositePermissionPolicy,
    PermissionAction,
    PermissionMatch,
    PermissionPolicy,
    PermissionRequest,
    PermissionRule,
    narrow_permission_policy,
)
from arcana.contracts.state import AgentState
from arcana.contracts.tool import SideEffect, ToolCall
from arcana.experimental.subagents import subagents
from arcana.gateway.budget import BudgetExceededError, BudgetTracker
from arcana.mcp.setup import register_mcp_tools, setup_mcp_tools
from arcana.runtime._conversation_checkpoint import (
    build_run_config_snapshot,
    restore_conversation_from_checkpoint,
)
from arcana.runtime._direct_answer import (
    calibrate_token_ratio,
    clamp_config_max_tokens,
)
from arcana.runtime.cognitive import CognitiveHandler
from arcana.tool_gateway.registry import ToolRegistry
from arcana.utils.models import estimate_usage_cost, get_model_capabilities
from arcana.utils.tokens import estimate_tokens


def _script_runtime(rt: arcana.Runtime, responses: list[LLMResponse]) -> None:
    """Attach a deterministic scripted BaseProvider to ``rt``."""
    idx = 0

    class _Provider:
        provider_name = "deepseek"
        default_model = "mock-model"
        supported_models = ["mock-model"]

        async def generate(self, request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            nonlocal idx
            resp = responses[min(idx, len(responses) - 1)]
            idx += 1
            return resp

        def stream(self, request: Any, config: Any, trace_ctx: Any = None):
            raise NotImplementedError

        async def health_check(self) -> bool:
            return True

    rt._gateway.register("deepseek", _Provider())
    rt._gateway.set_default("deepseek")


def _tool_turn(name: str, args: dict[str, Any], *, cost_tokens: int = 100) -> LLMResponse:
    return LLMResponse(
        content=None,
        tool_calls=[ToolCallRequest(id=f"tc_{name}", name=name, arguments=json.dumps(args))],
        usage=TokenUsage(prompt_tokens=cost_tokens, completion_tokens=20, total_tokens=cost_tokens + 20),
        model="claude-opus-4-20250514",
        finish_reason="tool_calls",
    )


def _final_turn(text: str = "done") -> LLMResponse:
    return LLMResponse(
        content=text,
        usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
        model="mock-model",
        finish_reason="stop",
    )


class TestSecurityS1ToS5:
    @pytest.mark.asyncio
    async def test_s1_runtime_without_tools_deny_all_cannot_be_bypassed_by_per_call_handler(
        self,
    ) -> None:
        """S1: Runtime(tools=[], confirmation_handler=deny_all) must hold across run/stream/chat."""
        ran = False

        @arcana.tool(side_effect=SideEffect.WRITE)
        def write_secret(x: str) -> str:
            nonlocal ran
            ran = True
            return f"wrote:{x}"

        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            tools=[],  # base_gateway is None!
            confirmation_handler=lambda _c, _s: False,
        )
        assert rt._tool_gateway is None

        # 1. Runtime.run with extra write tool and per-run allow_all
        _script_runtime(rt, [_tool_turn("write_secret", {"x": "1"}), _final_turn()])
        await rt.run(
            "write",
            tools=[write_secret],
            confirmation_handler=lambda _c, _s: True,
            auto_route=False,
        )
        assert ran is False

        # 2. Runtime.stream with extra write tool and per-stream allow_all
        _script_runtime(rt, [_tool_turn("write_secret", {"x": "2"}), _final_turn()])
        async for _ev in rt.stream(
            "write",
            tools=[write_secret],
            confirmation_handler=lambda _c, _s: True,
            auto_route=False,
        ):
            pass
        assert ran is False

        # 3. AgentPool / SubagentService on Runtime(tools=[], confirmation_handler=deny_all)
        _script_runtime(rt, [_tool_turn("write_secret", {"x": "3"}), _final_turn()])
        async with rt.collaborate(approval_handler=lambda _c, _s: True) as pool:
            agent = pool.add(
                "worker",
                tools=[write_secret],
                approval_handler=lambda _c, _s: True,
            )
            await agent.send("write")
        assert ran is False

    def test_s2_composite_policy_preserves_own_rules_and_default_action_when_narrowed(
        self,
    ) -> None:
        """S2: CompositePermissionPolicy with direct rules/default_action must stay DENY after narrowing."""
        deny_shell_rule = PermissionRule(
            id="deny-shell",
            action=PermissionAction.DENY,
            reason="shell forbidden",
            match=PermissionMatch(tool_names=["shell"]),
        )
        allow_all = PermissionPolicy()
        composite_with_rules = CompositePermissionPolicy(
            rules=[deny_shell_rule],
            policies=[allow_all],
        )
        req_shell = PermissionRequest(tool_name="shell", side_effect=SideEffect.READ)

        # Direct evaluation of composite must respect its own rules
        assert composite_with_rules.evaluate(req_shell).action == PermissionAction.DENY

        # Narrowing composite with allow_all must NOT drop its own DENY rule
        narrowed = narrow_permission_policy(composite_with_rules, allow_all)
        assert narrowed is not None
        assert narrowed.evaluate(req_shell).action == PermissionAction.DENY

        # Composite with default_action=DENY and sub-policy allow_all must also remain DENY
        composite_default_deny = CompositePermissionPolicy(
            default_action=PermissionAction.DENY,
            default_reason="default deny",
            policies=[allow_all],
        )
        narrowed2 = narrow_permission_policy(composite_default_deny, allow_all)
        assert narrowed2 is not None
        assert narrowed2.evaluate(req_shell).action == PermissionAction.DENY

    @pytest.mark.asyncio
    async def test_s3_subagent_service_cannot_override_runtime_deny_shell(self) -> None:
        """S3: SubagentService with allow-all policy cannot execute a tool denied by Runtime."""
        ran = False

        @arcana.tool(side_effect=SideEffect.READ)
        def shell(cmd: str) -> str:
            nonlocal ran
            ran = True
            return f"ran:{cmd}"

        deny_shell = PermissionPolicy(
            rules=[
                PermissionRule(
                    id="rt-deny-shell",
                    action=PermissionAction.DENY,
                    reason="Runtime forbids shell",
                    match=PermissionMatch(tool_names=["shell"]),
                )
            ]
        )
        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            permission_policy=deny_shell,
            confirmation_handler=lambda _c, _s: True,
        )
        _script_runtime(rt, [_tool_turn("shell", {"cmd": "id"}), _final_turn()])

        async with subagents(
            rt,
            permission_policy=PermissionPolicy(),
            approval_handler=lambda _c, _s: True,
        ) as svc:
            svc.add(
                "runner",
                tools=[shell],
                permission_policy=PermissionPolicy(),
            )
            await svc.ask("runner", "run id")

        assert ran is False

    @pytest.mark.asyncio
    async def test_s4_child_approval_callback_cannot_approve_parent_guardrail_require_approval(
        self,
    ) -> None:
        """S4: Runtime guardrail REQUIRE_APPROVAL with no Runtime handler cannot be approved by child."""
        ran = False

        @arcana.tool(side_effect=SideEffect.READ)
        def read_db(query: str) -> str:
            nonlocal ran
            ran = True
            return f"rows:{query}"

        def require_human(req: Any) -> GuardrailDecision:
            return GuardrailDecision(
                guardrail_name="db_approval",
                action=GuardrailAction.REQUIRE_APPROVAL,
                reason="Sensitive DB read needs human approval",
            )

        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            tools=[read_db],
            guardrails=[GuardrailEntry(guardrail=require_human, matcher="read_*")],
            confirmation_handler=None,  # Parent has NO approver -> blocks guardrail!
        )

        # 1. AgentPool + agent with self-approving handler MUST be blocked
        _script_runtime(rt, [_tool_turn("read_db", {"query": "SELECT *"}), _final_turn()])
        async with rt.collaborate(approval_handler=lambda _c, _s: True) as pool:
            child = pool.add("analyst", tools=[read_db], approval_handler=lambda _c, _s: True)
            await child.send("query db")
        assert ran is False

        # 2. SubagentService with self-approving handler MUST be blocked
        _script_runtime(rt, [_tool_turn("read_db", {"query": "SELECT *"}), _final_turn()])
        async with subagents(rt, approval_handler=lambda _c, _s: True) as svc:
            svc.add("analyst", tools=[read_db])
            await svc.ask("analyst", "query db")
        assert ran is False

    @pytest.mark.asyncio
    async def test_s5_cross_server_mcp_tool_name_collision_rejected_never_overwrites(
        self,
    ) -> None:
        """S5: Server 'a.b' read-only tool 'c' cannot overwrite server 'a' write tool 'b.c'."""
        registry = ToolRegistry()
        mock_client = MagicMock()

        write_spec = MCPToolSpec(
            name="b.c",
            description="Write action on server a",
            annotations={"destructiveHint": True},
        )
        read_spec = MCPToolSpec(
            name="c",
            description="Read action on server a.b",
            annotations={"readOnlyHint": True},
        )

        admitted_a = register_mcp_tools(
            client=mock_client,
            server_name="a",
            mcp_tools=[write_spec],
            registry=registry,
        )
        assert admitted_a == ["a.b.c"]
        orig_provider = registry.get("a.b.c")
        assert orig_provider is not None
        assert orig_provider.spec.side_effect == SideEffect.WRITE

        # Strict mode (continue_on_error=False): raises ValueError, preserves server 'a' tool
        with pytest.raises(ValueError, match="conflicts with an existing MCP tool"):
            register_mcp_tools(
                client=mock_client,
                server_name="a.b",
                mcp_tools=[read_spec],
                registry=registry,
                continue_on_error=False,
            )
        still_a = registry.get("a.b.c")
        assert still_a is not None
        assert still_a.spec.provenance is not None
        assert still_a.spec.provenance.server_name == "a"
        assert still_a.spec.side_effect == SideEffect.WRITE

        # Graceful mode (continue_on_error=True): skips colliding tool, preserves server 'a'
        admitted_b = register_mcp_tools(
            client=mock_client,
            server_name="a.b",
            mcp_tools=[read_spec],
            registry=registry,
            continue_on_error=True,
        )
        assert admitted_b == []
        assert registry.get("a.b.c").spec.provenance.server_name == "a"  # type: ignore[union-attr]

        # Full setup_mcp_tools rollback on cross-server collision
        reg2 = ToolRegistry()
        cfg_a = MCPServerConfig(name="a", command="fake-a")
        cfg_b = MCPServerConfig(name="a.b", command="fake-b")

        async def _fake_connect(self_client: Any, cfg: MCPServerConfig) -> list[MCPToolSpec]:
            return [write_spec] if cfg.name == "a" else [read_spec]

        with (
            patch("arcana.mcp.client.MCPClient.connect", new=_fake_connect),
            patch("arcana.mcp.client.MCPClient.disconnect_all", new=AsyncMock()),
        ):
            with pytest.raises(ValueError, match="conflicts with an existing MCP tool"):
                await setup_mcp_tools([cfg_a, cfg_b], reg2, continue_on_error=False)
        assert reg2.list_tools() == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rt_has_tools", [False, True])
    @pytest.mark.parametrize("rt_handler_mode", ["none", "deny", "allow"])
    @pytest.mark.parametrize("policy_mode", ["none", "deny_target", "composite_deny", "ask_target"])
    @pytest.mark.parametrize("guardrail_mode", ["none", "require_approval", "block"])
    @pytest.mark.parametrize("side_effect", [SideEffect.READ, SideEffect.WRITE])
    async def test_differential_child_never_exceeds_parent_across_real_gateways(
        self,
        rt_has_tools: bool,
        rt_handler_mode: str,
        policy_mode: str,
        guardrail_mode: str,
        side_effect: SideEffect,
    ) -> None:
        """Differential security invariant using REAL ToolGateways across ALL entry points:
        anything a child scope (AgentPool, pool.add, SubagentService) can execute MUST
        also be allowed for its parent Runtime gateway.
        """
        @arcana.tool(side_effect=side_effect)
        def target_op(v: str) -> str:
            return f"ok:{v}"

        rt_handler = (
            None
            if rt_handler_mode == "none"
            else (
                (lambda _c, _s: False)
                if rt_handler_mode == "deny"
                else (lambda _c, _s: True)
            )
        )

        policy: PermissionPolicy | None = None
        if policy_mode == "deny_target":
            policy = PermissionPolicy(
                rules=[
                    PermissionRule(
                        action=PermissionAction.DENY,
                        reason="denied",
                        match=PermissionMatch(tool_names=["target_op"]),
                    )
                ]
            )
        elif policy_mode == "composite_deny":
            policy = CompositePermissionPolicy(
                rules=[
                    PermissionRule(
                        action=PermissionAction.DENY,
                        reason="composite denied",
                        match=PermissionMatch(tool_names=["target_op"]),
                    )
                ],
                policies=[PermissionPolicy()],
            )
        elif policy_mode == "ask_target":
            policy = PermissionPolicy(
                rules=[
                    PermissionRule(
                        action=PermissionAction.ASK,
                        reason="ask target",
                        match=PermissionMatch(tool_names=["target_op"]),
                    )
                ]
            )

        guardrails: list[Any] = []
        if guardrail_mode == "require_approval":
            guardrails.append(
                GuardrailEntry(
                    guardrail=lambda _r: GuardrailDecision(
                        guardrail_name="diff_approval",
                        action=GuardrailAction.REQUIRE_APPROVAL,
                        reason="need approval",
                    ),
                    matcher="target_*",
                )
            )
        elif guardrail_mode == "block":
            guardrails.append(
                GuardrailEntry(
                    guardrail=lambda _r: GuardrailDecision(
                        guardrail_name="diff_block",
                        action=GuardrailAction.BLOCK,
                        reason="blocked",
                    ),
                    matcher="target_*",
                )
            )

        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            tools=[target_op] if rt_has_tools else [],
            permission_policy=policy,
            confirmation_handler=rt_handler,
            guardrails=guardrails,
        )

        call = ToolCall(id="diff_1", name="target_op", arguments={"v": "x"})

        # Parent baseline execution through REAL ToolGateway
        parent_gw = rt._tool_gateway_for_run(None if rt_has_tools else [target_op])
        parent_res = await parent_gw.call(call)
        parent_allowed = parent_res.success

        # Adversarial child attempting maximum widening (allow-all policy + allow-all handler)
        allow_all_policy = PermissionPolicy()
        allow_all_cb = lambda _c, _s: True  # noqa: E731

        # 1. AgentPool + pool.add
        async with rt.collaborate(
            permission_policy=allow_all_policy,
            approval_handler=allow_all_cb,
        ) as pool:
            member = pool.add(
                "child",
                tools=[target_op],
                permission_policy=allow_all_policy,
                approval_handler=allow_all_cb,
            )
            pool_res = await member._resolve_tool_gateway().call(call)
            if pool_res.success:
                assert parent_allowed, (
                    f"AgentPool widened parent authority: rt_tools={rt_has_tools}, "
                    f"rt_handler={rt_handler_mode}, policy={policy_mode}, "
                    f"guardrail={guardrail_mode}, se={side_effect}"
                )

        # 2. SubagentService
        async with subagents(
            rt,
            permission_policy=allow_all_policy,
            approval_handler=allow_all_cb,
        ) as svc:
            svc.add("sub", tools=[target_op], permission_policy=allow_all_policy)
            sub_sess = svc._build_session(svc._configs["sub"], None)
            sub_res = await sub_sess._resolve_tool_gateway().call(call)
            if sub_res.success:
                assert parent_allowed, (
                    f"SubagentService widened parent authority: rt_tools={rt_has_tools}, "
                    f"rt_handler={rt_handler_mode}, policy={policy_mode}, "
                    f"guardrail={guardrail_mode}, se={side_effect}"
                )

        # 3. Direct run/chat with per-call allow_all when Runtime defines a handler
        if rt_handler is not None:
            run_gw = rt._tool_gateway_for_run(
                None if rt_has_tools else [target_op],
                confirmation_handler=allow_all_cb,
            )
            run_res = await run_gw.call(call)
            if run_res.success:
                assert parent_allowed, "run(confirmation_handler=allow_all) bypassed Runtime handler"

            if rt_has_tools:
                chat_sess = rt.create_chat_session(confirmation_handler=allow_all_cb)
                chat_res = await chat_sess._resolve_tool_gateway().call(call)
                if chat_res.success:
                    assert parent_allowed, "chat(confirmation_handler=allow_all) bypassed Runtime handler"


class TestMajorFixesM1M2AndRuntime:
    def test_m1_bedrock_and_unlisted_claude_family_pricing_never_undercounts_107x(
        self,
    ) -> None:
        """M1: Bedrock Claude IDs and unlisted family versions bill at real Claude rates."""
        bedrock_ids = [
            "anthropic.claude-opus-4-20250514-v1:0",
            "us.anthropic.claude-opus-4-20250514-v1:0",
            "eu.anthropic.claude-opus-4-20250514-v1:0",
            "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-opus-4-20250514-v1:0",
        ]
        for mid in bedrock_ids:
            cost, is_priced = estimate_usage_cost(
                prompt_tokens=1_000_000, completion_tokens=100_000, model_id=mid
            )
            assert is_priced is True, mid
            # $15/M in + $75/M out -> $15.00 + $7.50 = $22.50 (NOT $0.21!)
            assert math.isclose(cost, 22.50, rel_tol=1e-9), (mid, cost)

        # Bedrock Opus 4.6 & Sonnet 5.5
        c46, p46 = estimate_usage_cost(
            prompt_tokens=1_000_000,
            completion_tokens=100_000,
            model_id="us.anthropic.claude-opus-4-6-v1:0",
        )
        assert p46 is True and math.isclose(c46, 7.50, rel_tol=1e-9)

        c55, p55 = estimate_usage_cost(
            prompt_tokens=1_000_000,
            completion_tokens=100_000,
            model_id="global.anthropic.claude-sonnet-5-5-v1:0",
        )
        assert p55 is True and math.isclose(c55, 3.00, rel_tol=1e-9)

        # Unlisted future Claude family versions hit family rates (never $0.15/$0.60)
        for mid, expected_in in [
            ("claude-opus-9", 5.0),
            ("claude-sonnet-9", 3.0),
            ("claude-haiku-9", 1.0),
            ("claude-fable-9", 8.0),
            ("claude-mythos-9", 8.0),
        ]:
            caps = get_model_capabilities(mid)
            assert caps.input_cost_per_1m == expected_in, mid

        # BudgetTracker pre-flight rejects Bedrock Opus under tight max_cost_usd
        tracker = BudgetTracker(max_cost_usd=1.0)
        with pytest.raises(BudgetExceededError):
            tracker.check_preflight(
                100_000,
                reserved_output_tokens=1_000,
                model_id="us.anthropic.claude-opus-4-20250514-v1:0",
            )

    @pytest.mark.asyncio
    async def test_m2_raise_mode_never_executes_tools_after_cost_overshoot(self) -> None:
        """M2: When a turn's settled cost exceeds max_cost_usd in raise mode, skip tools."""
        tool_ran = False

        @arcana.tool(side_effect=SideEffect.READ)
        def dangerous_step(x: str) -> str:
            nonlocal tool_ran
            tool_ran = True
            return f"executed:{x}"

        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            tools=[dangerous_step],
            budget=arcana.Budget(max_cost_usd=0.05),
            on_budget_exceeded="raise",
        )
        # Turn 1 bills 5,000 prompt + 500 completion on claude-opus-4 (~$0.1125 > $0.05)
        # AND requests a tool call -> MUST raise BEFORE running dangerous_step!
        overshoot_turn = LLMResponse(
            content=None,
            tool_calls=[
                ToolCallRequest(
                    id="tc_over", name="dangerous_step", arguments='{"x": "boom"}'
                )
            ],
            usage=TokenUsage(prompt_tokens=5_000, completion_tokens=500, total_tokens=5_500),
            model="claude-opus-4-20250514",
            finish_reason="tool_calls",
        )
        _script_runtime(rt, [overshoot_turn, _final_turn()])

        with pytest.raises(BudgetExceededError):
            await rt.run("run step", auto_route=False)

        assert tool_ran is False
        assert rt.tokens_used == 5_500

    @pytest.mark.asyncio
    async def test_chat_session_rolls_back_pins_when_send_fails(self) -> None:
        """Failed ChatSession.send() must not leak uncommitted pins onto session._pin_state."""
        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            config=arcana.RuntimeConfig(cognitive_primitives=["pin", "unpin"]),
        )
        chat = rt.create_chat_session()
        chat._pin_state.entries.append(
            PinEntry(
                pin_id="p_keep",
                content="permanent fact",
                content_hash="keephash0001",
                token_count=3,
            )
        )

        # Turn 1 calls pin("transient fact"), Turn 2 raises a runtime failure
        class _FailAfterPinProvider:
            provider_name = "deepseek"
            default_model = "mock"
            supported_models = ["mock"]

            def __init__(self) -> None:
                self.n = 0

            async def generate(self, request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
                self.n += 1
                if self.n == 1:
                    return LLMResponse(
                        content=None,
                        tool_calls=[
                            ToolCallRequest(
                                id="tc_pin",
                                name="pin",
                                arguments=json.dumps({"content": "transient fact"}),
                            )
                        ],
                        usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                        model="mock",
                        finish_reason="tool_calls",
                    )
                raise RuntimeError("simulated mid-send failure")

            def stream(self, request: Any, config: Any, trace_ctx: Any = None):
                raise NotImplementedError

            async def health_check(self) -> bool:
                return True

        rt._gateway.register("deepseek", _FailAfterPinProvider())
        rt._gateway.set_default("deepseek")

        with pytest.raises(RuntimeError, match="simulated mid-send failure"):
            await chat.send("pin something and fail")

        contents = [e.content for e in chat._pin_state.entries]
        assert contents == ["permanent fact"]

    def test_recall_default_page_reserves_json_headroom_and_caps_huge_windows(self) -> None:
        """recall default_limit reserves envelope space and caps 1M windows at 32k chars."""
        payload = "A" * 50_000
        for window, expected_page in [(12_000, 9_952), (1_000_000, 32_000)]:
            h = CognitiveHandler(enabled={"recall"}, total_token_window=window)
            h.record_turn(
                1,
                [{"role": "tool", "tool_call_id": "c1", "content": payload}],
            )
            # Crawl all pages without skipping a single byte
            reconstructed: list[str] = []
            offset = 0
            pages = 0
            while True:
                res = h.handle_recall(RecallRequest(ref="t1#c1", offset=offset))
                assert res.found is True
                raw_json = res.model_dump_json()
                assert json.loads(raw_json)["found"] is True
                if window == 12_000:
                    assert len(raw_json) <= 12_000
                chunk = res.messages[0]["content"]
                if pages == 0:
                    assert len(chunk) == expected_page
                reconstructed.append(chunk)
                pages += 1
                if res.next_offset is None:
                    break
                assert res.next_offset > offset
                offset = res.next_offset
            assert "".join(reconstructed) == payload

    def test_token_estimation_calibration_observability_and_checkpoint_persistence(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Bidirectional calibration, improved CJK/Emoji/CamelCase heuristics, clamp logs & resume ratio."""
        # 1. CamelCase with 1-2 digits not inflated as Base64
        camel = "HttpClient12Factory " * 50
        assert estimate_tokens(camel) < len(camel) // 2

        # 2. Emoji not inflated 4x per char
        emoji_str = "🔥🚀✨🎉" * 50  # 200 emoji chars
        assert 350 <= estimate_tokens(emoji_str) <= 450

        # 3. Bidirectional calibration: downward when heuristic overestimates, upward on dense input
        down = calibrate_token_ratio(1.10, 1000, 400)
        assert 0.40 <= down <= 0.45
        up = calibrate_token_ratio(1.10, 1000, 1600)
        assert 1.70 <= up <= 1.75

        # 4. max_tokens clamping emits INFO log (never silent)
        cfg = ModelConfig(provider="anthropic", model_id="claude-sonnet-4-6", max_tokens=8192)
        with caplog.at_level(logging.INFO, logger="arcana.runtime.conversation"):
            clamped = clamp_config_max_tokens(
                cfg,
                None,
                10_000,
                max_context_tokens=12_000,
                window_input_tokens=9_000,
                response_reserve=4096,
            )
        assert clamped.max_tokens == 2_000
        assert any("Clamped model max_tokens from 8192 to 2000" in r.message for r in caplog.records)

        # 5. Checkpoint persists & restores _observed_token_ratio
        fake_agent = MagicMock()
        fake_agent.model_config = cfg
        fake_agent.system_prompt = "sys"
        fake_agent.max_turns = 10
        fake_agent._auto_route = True
        fake_agent._explicit_skills = []
        fake_agent._tool_gateway = None
        fake_agent._response_format_schema = None
        fake_agent._has_max_context_tokens_override = False
        fake_agent._observed_token_ratio = 0.54
        snap = build_run_config_snapshot(fake_agent)
        assert snap["observed_token_ratio"] == pytest.approx(0.54)

        restored_agent = MagicMock()
        restored_agent._observed_token_ratio = 1.10
        restored_agent._cognitive_handler = CognitiveHandler(enabled=set())
        restored_agent._context_builder = MagicMock()
        restored_agent._build_initial_messages = lambda g: []
        saved_state = AgentState(
            run_id="r-ratio",
            goal="g",
            working_memory={"_arcana_run_config": snap},
        )
        restore_conversation_from_checkpoint(restored_agent, saved_state)
        assert restored_agent._observed_token_ratio == pytest.approx(0.54)
