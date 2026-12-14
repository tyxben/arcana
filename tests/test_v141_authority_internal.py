"""Tests for internal `_Authority` envelope & v1.4.1 zero-API-expansion refactor.

Covers:
1. Hypothesis 3-level arbitrary nesting (`a0 -> a1 -> a2`) proving monotonic
   narrowing `E(a2) <= E(a1) <= E(a0)` across permission_policy,
   approval_handler, allowed_tools, and immutable `bundle_id`.
2. Hypothesis default-deny invariant for `_Authority.strict(allowed_tools=...)`.
3. Hierarchical budget rollup through `_Authority.narrow(budget=...)`.
4. Integration tests confirming `AgentPool` and `ChatSession` delegate cleanly
   through `_Authority` without adding any public APIs or attributes.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import arcana
import arcana.runtime
from arcana.contracts.llm import LLMResponse, StreamChunk, TokenUsage, ToolCallRequest
from arcana.contracts.permission import (
    PermissionAction,
    PermissionMatch,
    PermissionPolicy,
    PermissionRule,
)
from arcana.contracts.tool import SideEffect, ToolCall, ToolSpec
from arcana.gateway.budget import BudgetExceededError, BudgetTracker
from arcana.runtime._authority import _Authority
from arcana.tool_gateway.gateway import ToolGateway
from arcana.tool_gateway.registry import ToolRegistry

_TOOL_NAMES = ["read_a", "read_b", "write_a", "exec_a", "net_a"]
_EXTRA_TOOL_NAMES = [*_TOOL_NAMES, "unlisted_tool", "rm_rf"]
_SIDE_EFFECTS = [SideEffect.NONE, SideEffect.READ, SideEffect.WRITE]
_ACTIONS = [PermissionAction.ALLOW, PermissionAction.ASK, PermissionAction.DENY]
_SEVERITY = {
    PermissionAction.ALLOW: 0,
    PermissionAction.ASK: 1,
    PermissionAction.DENY: 2,
}


# ---------------------------------------------------------------------------
# Hypothesis strategies & helpers
# ---------------------------------------------------------------------------


@st.composite
def st_permission_rule(draw: st.DrawFn) -> PermissionRule:
    action = draw(st.sampled_from(_ACTIONS))
    use_names = draw(st.booleans())
    use_effects = draw(st.booleans())
    tool_names = (
        draw(st.lists(st.sampled_from(_TOOL_NAMES), min_size=1, max_size=3, unique=True))
        if use_names
        else []
    )
    side_effects = (
        draw(st.lists(st.sampled_from(_SIDE_EFFECTS), min_size=1, max_size=2, unique=True))
        if use_effects
        else []
    )
    return PermissionRule(
        id=f"r-{draw(st.integers(min_value=1, max_value=9999))}",
        action=action,
        reason=f"rule:{action.value}",
        match=PermissionMatch(tool_names=tool_names, side_effects=side_effects),
    )


@st.composite
def st_permission_policy(draw: st.DrawFn) -> PermissionPolicy:
    rules = draw(st.lists(st_permission_rule(), min_size=0, max_size=4))
    default_action = draw(st.sampled_from(_ACTIONS))
    return PermissionPolicy(rules=rules, default_action=default_action)


st_optional_policy = st.one_of(st.none(), st_permission_policy())
st_optional_tools = st.one_of(
    st.none(),
    st.lists(st.sampled_from(_TOOL_NAMES), min_size=0, max_size=len(_TOOL_NAMES), unique=True),
)
st_handler_mode = st.sampled_from(["none", "sync_allow", "async_allow", "sync_deny", "async_deny"])


def _make_handler(mode: str) -> Any:
    if mode == "none":
        return None
    if mode == "sync_allow":
        return lambda _c, _s: True
    if mode == "sync_deny":
        return lambda _c, _s: False
    if mode == "async_allow":

        async def _allow(_c: Any, _s: Any) -> bool:
            return True

        return _allow

    async def _deny(_c: Any, _s: Any) -> bool:
        return False

    return _deny


async def _would_execute(auth: _Authority, call: ToolCall, spec: ToolSpec) -> bool:
    """Evaluate whether ToolGateway would permit execution under `auth`."""
    gw = ToolGateway(
        registry=ToolRegistry(),
        permission_policy=auth.effective_policy,
        confirmation_callback=auth.approval_callback,
    )
    decision = gw._evaluate_permission(spec)
    if decision is not None and decision.action == PermissionAction.DENY:
        return False
    blocked = await gw._confirm_execution(call, spec, permission_decision=decision)
    return blocked is None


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


# ---------------------------------------------------------------------------
# 1. Privacy & immutability basics
# ---------------------------------------------------------------------------


class TestAuthorityPrivacyAndImmutability:
    def test_authority_is_private_and_not_exported_publicly(self) -> None:
        assert not hasattr(arcana, "Authority")
        assert not hasattr(arcana, "_Authority")
        assert not hasattr(arcana.runtime, "Authority")
        assert not hasattr(arcana.runtime, "_Authority")

    def test_authority_and_trace_tags_are_frozen(self) -> None:
        auth = _Authority(trace_tags={"bundle_id": "b-root", "env": "test"})
        with pytest.raises(dataclasses.FrozenInstanceError):
            auth.allowed_tools = frozenset({"read_a"})  # type: ignore[misc]
        with pytest.raises(TypeError):
            auth.trace_tags["bundle_id"] = "tampered"  # type: ignore[index]


# ---------------------------------------------------------------------------
# 2. Hypothesis 3-level arbitrary nesting (a0 -> a1 -> a2)
# ---------------------------------------------------------------------------


class TestThreeLevelMonotonicNesting:
    @settings(max_examples=120, deadline=None)
    @given(
        p0=st_optional_policy,
        p1=st_optional_policy,
        p2=st_optional_policy,
        h0=st_handler_mode,
        h1=st_handler_mode,
        h2=st_handler_mode,
        t0=st_optional_tools,
        t1=st_optional_tools,
        t2=st_optional_tools,
        tool_name=st.sampled_from(_EXTRA_TOOL_NAMES),
        side_effect=st.sampled_from(_SIDE_EFFECTS),
        requires_confirmation=st.booleans(),
        b0=st.text(min_size=1, max_size=12),
        b1=st.text(min_size=1, max_size=12),
        b2=st.text(min_size=1, max_size=12),
    )
    def test_three_level_nesting_is_strictly_monotonic(
        self,
        p0: PermissionPolicy | None,
        p1: PermissionPolicy | None,
        p2: PermissionPolicy | None,
        h0: str,
        h1: str,
        h2: str,
        t0: list[str] | None,
        t1: list[str] | None,
        t2: list[str] | None,
        tool_name: str,
        side_effect: SideEffect,
        requires_confirmation: bool,
        b0: str,
        b1: str,
        b2: str,
    ) -> None:
        """For arbitrary 3-level chains a0 -> a1 -> a2:
        E(a2) <= E(a1) <= E(a0), tool allowlists shrink monotonically,
        effective_policy severity never decreases, and bundle_id is immutable.
        """
        spec = ToolSpec(
            name=tool_name,
            description="prop tool",
            input_schema={"type": "object", "properties": {}},
            side_effect=side_effect,
            requires_confirmation=requires_confirmation,
        )
        call = ToolCall(id="tc_nest", name=tool_name, arguments={})

        a0 = _Authority.root(
            permission_policy=p0,
            approval_handler=_make_handler(h0),
            allowed_tools=t0,
            trace_tags={"bundle_id": b0, "tier": "root"},
        )
        a1 = a0.narrow(
            permission_policy=p1,
            approval_handler=_make_handler(h1),
            allowed_tools=t1,
            trace_tags={"bundle_id": b1, "tier": "child", "child_tag": "c1"},
        )
        a2 = a1.narrow(
            permission_policy=p2,
            approval_handler=_make_handler(h2),
            allowed_tools=t2,
            trace_tags={"bundle_id": b2, "tier": "grandchild", "grand_tag": "c2"},
        )

        # 1. Execution monotonicity: E(a2) <= E(a1) <= E(a0)
        async def _eval_all() -> tuple[bool, bool, bool]:
            return (
                await _would_execute(a0, call, spec),
                await _would_execute(a1, call, spec),
                await _would_execute(a2, call, spec),
            )

        e0, e1, e2 = asyncio.run(_eval_all())
        assert not (e1 and not e0), f"a1 widened a0: e0={e0}, e1={e1}"
        assert not (e2 and not e1), f"a2 widened a1: e1={e1}, e2={e2}"

        # 2. Tool allowlist monotonicity
        allow0, allow1, allow2 = (
            a0.allows_tool(tool_name),
            a1.allows_tool(tool_name),
            a2.allows_tool(tool_name),
        )
        assert not (allow1 and not allow0)
        assert not (allow2 and not allow1)

        # 3. Effective policy severity monotonicity (None treated as rank -1)
        def _rank(auth: _Authority) -> int:
            dec = auth.evaluate(spec)
            return -1 if dec is None else _SEVERITY[dec.action]

        assert _rank(a0) <= _rank(a1) <= _rank(a2)

        # 4. Immutable bundle_id anchor + additive non-anchor tags
        assert a0.trace_tags["bundle_id"] == b0
        assert a1.trace_tags["bundle_id"] == b0
        assert a2.trace_tags["bundle_id"] == b0
        assert a2.trace_tags["child_tag"] == "c1"
        assert a2.trace_tags["grand_tag"] == "c2"
        assert a2.trace_tags["tier"] == "grandchild"


# ---------------------------------------------------------------------------
# 3. Hypothesis `_Authority.strict(allowed_tools=...)` default-deny
# ---------------------------------------------------------------------------


class TestStrictDefaultDeny:
    @settings(max_examples=100, deadline=None)
    @given(
        allowed=st.lists(
            st.sampled_from(_TOOL_NAMES),
            min_size=0,
            max_size=len(_TOOL_NAMES),
            unique=True,
        ),
        probe_tool=st.sampled_from(_EXTRA_TOOL_NAMES),
        side_effect=st.sampled_from(_SIDE_EFFECTS),
        requires_confirmation=st.booleans(),
        child_attempt_tools=st_optional_tools,
    )
    def test_strict_denies_all_unlisted_tools_even_after_child_widening_attempt(
        self,
        allowed: list[str],
        probe_tool: str,
        side_effect: SideEffect,
        requires_confirmation: bool,
        child_attempt_tools: list[str] | None,
    ) -> None:
        auth = _Authority.strict(allowed_tools=allowed)
        child = auth.narrow(
            permission_policy=PermissionPolicy(),  # allow-all attempt
            approval_handler=lambda _c, _s: True,  # self-approval attempt
            allowed_tools=child_attempt_tools,
        )

        spec = ToolSpec(
            name=probe_tool,
            description="strict probe",
            input_schema={"type": "object", "properties": {}},
            side_effect=side_effect,
            requires_confirmation=requires_confirmation,
        )
        call = ToolCall(id="tc_strict", name=probe_tool, arguments={})

        decision = auth.evaluate(spec)
        assert decision is not None

        if probe_tool not in allowed:
            assert auth.allows_tool(probe_tool) is False
            assert decision.action == PermissionAction.DENY
            assert asyncio.run(_would_execute(auth, call, spec)) is False
            assert child.allows_tool(probe_tool) is False
            child_dec = child.evaluate(spec)
            assert child_dec is not None and child_dec.action == PermissionAction.DENY
            assert asyncio.run(_would_execute(child, call, spec)) is False
        else:
            assert auth.allows_tool(probe_tool) is True
            assert decision.action == PermissionAction.ALLOW
            if child_attempt_tools is not None and probe_tool not in child_attempt_tools:
                assert child.allows_tool(probe_tool) is False
                child_dec = child.evaluate(spec)
                assert child_dec is not None and child_dec.action == PermissionAction.DENY

    def test_strict_with_explicit_rules_precedes_allowlist_and_denies_unmatched(
        self,
    ) -> None:
        ask_write = PermissionRule(
            id="ask-write",
            action=PermissionAction.ASK,
            reason="Confirm writes",
            match=PermissionMatch(tool_names=["write_a"]),
        )
        auth = _Authority.strict(
            allowed_tools=["read_a", "write_a"],
            rules=[ask_write],
        )

        read_spec = ToolSpec(
            name="read_a",
            description="r",
            input_schema={"type": "object", "properties": {}},
            side_effect=SideEffect.READ,
        )
        write_spec = ToolSpec(
            name="write_a",
            description="w",
            input_schema={"type": "object", "properties": {}},
            side_effect=SideEffect.WRITE,
        )
        other_spec = ToolSpec(
            name="exec_a",
            description="e",
            input_schema={"type": "object", "properties": {}},
            side_effect=SideEffect.READ,
        )

        read_dec = auth.evaluate(read_spec)
        write_dec = auth.evaluate(write_spec)
        other_dec = auth.evaluate(other_spec)

        assert read_dec is not None and read_dec.action == PermissionAction.ALLOW
        assert write_dec is not None and write_dec.action == PermissionAction.ASK
        assert other_dec is not None and other_dec.action == PermissionAction.DENY


# ---------------------------------------------------------------------------
# 4. Hierarchical budget rollup through `_Authority.narrow(budget=...)`
# ---------------------------------------------------------------------------


class TestAuthorityBudgetRollup:
    @settings(max_examples=50, deadline=None)
    @given(
        root_cap=st.integers(min_value=100, max_value=3000),
        child_caps=st.lists(st.integers(min_value=50, max_value=50_000), min_size=1, max_size=3),
        spends=st.lists(
            st.tuples(
                st.integers(min_value=0, max_value=2),
                st.integers(min_value=1, max_value=1200),
                st.floats(min_value=0.0, max_value=0.05, allow_nan=False, allow_infinity=False),
            ),
            min_size=1,
            max_size=8,
        ),
        probe=st.integers(min_value=1, max_value=1500),
    )
    def test_narrowed_budgets_rollup_and_never_exceed_root_cap(
        self,
        root_cap: int,
        child_caps: list[int],
        spends: list[tuple[int, int, float]],
        probe: int,
    ) -> None:
        root_tracker = BudgetTracker(max_tokens=root_cap, max_cost_usd=10.0)
        root_auth = _Authority.root(budget=root_tracker)
        children = [
            root_auth.narrow(budget=arcana.Budget(max_tokens=cap, max_cost_usd=100.0))
            for cap in child_caps
        ]

        total_tokens = 0
        total_cost = 0.0
        for idx, tok, cost in spends:
            child_budget = children[idx % len(children)].budget
            assert child_budget is not None
            child_budget.add_usage(
                TokenUsage(
                    prompt_tokens=tok,
                    completion_tokens=0,
                    total_tokens=tok,
                    cost_estimate=cost,
                ),
                cost=cost,
            )
            total_tokens += tok
            total_cost += cost

        assert root_tracker.tokens_used == total_tokens
        assert abs(root_tracker.cost_usd - total_cost) < 1e-9

        root_can = root_tracker.can_afford(estimated_tokens=probe)
        for child_auth in children:
            assert child_auth.budget is not None
            assert child_auth.budget.parent is root_tracker
            if not root_can:
                assert not child_auth.budget.can_afford(estimated_tokens=probe)

        if root_tracker.tokens_used > root_cap:
            for child_auth in children:
                assert child_auth.budget is not None
                with pytest.raises(BudgetExceededError):
                    child_auth.budget.check_budget()

    def test_three_level_budget_rollup_and_tracker_reuse(self) -> None:
        root_tracker = BudgetTracker(max_tokens=1000, max_cost_usd=1.0)
        a0 = _Authority.root(budget=root_tracker)

        # Narrowing with budget=None or same tracker preserves parent tracker identity
        assert a0.narrow(budget=None).budget is root_tracker
        assert a0.narrow(budget=root_tracker).budget is root_tracker

        # Narrowing with a detached BudgetTracker re-parents it under a0.budget
        detached = BudgetTracker(max_tokens=800, max_cost_usd=0.8)
        a1 = a0.narrow(budget=detached)
        assert a1.budget is not None
        assert a1.budget.parent is root_tracker

        # Grandchild via Budget config links to a1.budget -> root_tracker
        a2 = a1.narrow(budget=arcana.Budget(max_tokens=500, max_cost_usd=0.5))
        assert a2.budget is not None
        assert a2.budget.parent is a1.budget

        a2.budget.add_usage(
            TokenUsage(prompt_tokens=300, completion_tokens=100, total_tokens=400),
            cost=0.2,
        )
        assert a2.budget.tokens_used == 400
        assert a1.budget.tokens_used == 400
        assert root_tracker.tokens_used == 400
        assert abs(root_tracker.cost_usd - 0.2) < 1e-9


# ---------------------------------------------------------------------------
# 5. AgentPool & ChatSession integration (zero public API expansion)
# ---------------------------------------------------------------------------


class TestAgentPoolAndChatSessionIntegration:
    def test_agent_pool_exposes_no_new_public_attributes_or_params(self) -> None:
        rt = arcana.Runtime(providers={"deepseek": "sk-test"})
        pool = arcana.AgentPool(rt, bundle_id="b-public-check")

        public_attrs = {n for n in dir(pool) if not n.startswith("_")}
        assert public_attrs == {"add", "agents", "bundle_id", "channel", "close", "shared"}

        init_params = set(inspect.signature(arcana.AgentPool.__init__).parameters)
        assert "authority" not in init_params
        assert "allowed_tools" not in init_params

        add_params = set(inspect.signature(arcana.AgentPool.add).parameters)
        assert "authority" not in add_params
        assert "allowed_tools" not in add_params

        # Internal _authority is populated and owns bundle_id
        assert isinstance(pool._authority, _Authority)
        assert pool._authority.trace_tags["bundle_id"] == "b-public-check"

    def test_agent_pool_delegates_through_authority_and_protects_bundle_id(self) -> None:
        rt = arcana.Runtime(providers={"deepseek": "sk-test"})
        pool_tracker = BudgetTracker(max_tokens=5_000, max_cost_usd=2.0)
        deny_write = PermissionPolicy(
            rules=[
                PermissionRule(
                    id="deny-write",
                    action=PermissionAction.DENY,
                    reason="No writes in pool",
                    match=PermissionMatch(side_effects=[SideEffect.WRITE]),
                )
            ]
        )
        pool = arcana.AgentPool(
            rt,
            budget_tracker=pool_tracker,
            bundle_id="pool-anchor-1",
            permission_policy=deny_write,
        )

        # _resolve_budget_tracker delegates to pool._authority.narrow
        assert pool._resolve_budget_tracker(None) is pool_tracker
        sub_tracker = pool._resolve_budget_tracker(arcana.Budget(max_tokens=1_000))
        assert sub_tracker.parent is pool_tracker
        assert sub_tracker.max_tokens == 1_000

        # Agent session derives narrowed _authority and cannot spoof bundle_id
        agent = pool.add(
            "worker",
            budget=arcana.Budget(max_tokens=1_000),
            permission_policy=PermissionPolicy(),  # allow-all attempt
            extra_trace_metadata={"bundle_id": "forged-bundle", "role": "worker"},
        )
        assert isinstance(agent._authority, _Authority)
        assert agent._authority.trace_tags["bundle_id"] == "pool-anchor-1"
        assert agent._extra_trace_metadata["bundle_id"] == "pool-anchor-1"
        assert agent._extra_trace_metadata["role"] == "worker"
        assert agent._budget_tracker.parent is pool_tracker

        write_spec = ToolSpec(
            name="write_x",
            description="w",
            input_schema={"type": "object", "properties": {}},
            side_effect=SideEffect.WRITE,
        )
        dec = agent._authority.evaluate(write_spec)
        assert dec is not None and dec.action == PermissionAction.DENY

    @pytest.mark.asyncio
    async def test_pool_agent_shared_tools_does_not_double_invoke_runtime_handler(
        self,
    ) -> None:
        """When a pool agent uses runtime's shared tools (tools=None) and both
        runtime and pool have approval handlers, runtime's handler runs once."""
        rt_calls = 0
        pool_calls = 0
        ran = False

        @arcana.tool(side_effect=SideEffect.WRITE)
        def write_shared(val: str) -> str:
            nonlocal ran
            ran = True
            return f"wrote:{val}"

        def rt_handler(_c: Any, _s: Any) -> bool:
            nonlocal rt_calls
            rt_calls += 1
            return True

        def pool_handler(_c: Any, _s: Any) -> bool:
            nonlocal pool_calls
            pool_calls += 1
            return True

        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            tools=[write_shared],
            confirmation_handler=rt_handler,
        )

        step = 0

        async def _llm(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            nonlocal step
            step += 1
            if step == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="tc1", name="write_shared", arguments='{"val":"ok"}'
                        )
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

        _wire_scripted_gateway(rt, _llm)

        async with rt.collaborate(approval_handler=pool_handler) as pool:
            worker = pool.add("worker")  # tools=None -> shared runtime gateway
            resp = await worker.send("Write ok")
            assert resp.content == "Done."

        assert ran is True
        assert rt_calls == 1
        assert pool_calls == 1

    @pytest.mark.asyncio
    async def test_chat_session_with_private_authority_enforces_strict_allowlist(
        self,
    ) -> None:
        ran_allowed = False
        ran_denied = False

        @arcana.tool(side_effect=SideEffect.READ)
        def allowed_tool(x: str) -> str:
            nonlocal ran_allowed
            ran_allowed = True
            return f"ok:{x}"

        @arcana.tool(side_effect=SideEffect.READ)
        def denied_tool(x: str) -> str:
            nonlocal ran_denied
            ran_denied = True
            return f"bad:{x}"

        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            tools=[allowed_tool, denied_tool],
        )

        step = 0

        async def _llm(request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            nonlocal step
            step += 1
            if step == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="tc1", name="allowed_tool", arguments='{"x":"a"}'
                        ),
                        ToolCallRequest(
                            id="tc2", name="denied_tool", arguments='{"x":"b"}'
                        ),
                    ],
                    model="mock",
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    finish_reason="tool_calls",
                )
            return LLMResponse(
                content="Finished.",
                model="mock",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                finish_reason="stop",
            )

        _wire_scripted_gateway(rt, _llm)

        tracker = BudgetTracker(max_tokens=2_000, max_cost_usd=1.0)
        strict_auth = _Authority.strict(
            allowed_tools=["allowed_tool"],
            budget=tracker,
            trace_tags={"bundle_id": "strict-chat-1"},
        )
        session = arcana.ChatSession(rt, _authority=strict_auth)

        # ChatSession public surface stays clean; internals populated from _authority
        assert "authority" not in {n for n in dir(session) if not n.startswith("_")}
        assert session._budget_tracker is tracker
        assert session._extra_trace_metadata["bundle_id"] == "strict-chat-1"

        resp = await session.send("Run both tools.")
        assert resp.content == "Finished."
        assert ran_allowed is True
        assert ran_denied is False
        assert tracker.tokens_used > 0
