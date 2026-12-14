"""Hypothesis property-based tests locking Arcana's 6 core constitutional invariants.

Milestone 1 of the v1.5 kernel convergence plan:
Before refactoring into `Authority`, single `Run` primitive, and `RunLog`, these
six executable properties lock down invariants that MUST hold across both v1.4.x
and every subsequent v1.5 refactor:

1. Authority / Permission, Approval & Budget monotonic narrowing:
   `permitted(child) => permitted(parent)` across policy, approval_handler, and budget.
2. Pause + Resume ~= Uninterrupted execution:
   Arbitrary pin/unpin/tool sequences paused at any cut-point k resume to identical
   output, token usage, and surviving PinState (zero resurrected unpinned items).
3. WorkingSet projection purity, determinism, tool-pair integrity & prefix stability:
   Inputs never mutate; identical inputs yield identical projections; tool_calls and
   tool results stay paired; committed CompactionOp prefixes stay byte-stable.
4. `recall(ref)` byte-for-byte verbatim fidelity & addressing cross-validation:
   Arbitrary Unicode/spilled payloads round-trip byte-for-byte via `tN` and `tN#cM`.
5. `Runtime.run()` vs `Runtime.stream()` terminal & structured-output parity:
   For arbitrary valid/invalid JSON wrapped in `<think>` blocks, fences, and `[DONE]`,
   run() and stream() always agree on status and parsed payload.
6. Multi-epoch `CompactionOp` citation conservation:
   Consolidated compactions monotonically preserve prior `turns_covered`, retain valid
   epoch-1 citations, and strip fabricated citations.
"""

from __future__ import annotations

import asyncio
import json
import re
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ValidationError

import arcana
from arcana.context.builder import WorkingSetBuilder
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
from arcana.contracts.permission import (
    PermissionAction,
    PermissionMatch,
    PermissionPolicy,
    PermissionRequest,
    PermissionRule,
    narrow_permission_policy,
)
from arcana.contracts.streaming import StreamEventType
from arcana.contracts.tool import SideEffect, ToolCall, ToolSpec
from arcana.gateway.budget import BudgetExceededError, BudgetTracker
from arcana.runtime.cognitive import CognitiveHandler
from arcana.tool_gateway.gateway import ToolGateway
from arcana.tool_gateway.registry import ToolRegistry
from arcana.utils.tokens import _content_text

_SEVERITY = {
    PermissionAction.ALLOW: 0,
    PermissionAction.ASK: 1,
    PermissionAction.DENY: 2,
}

_TOOL_NAMES = ["read_a", "read_b", "write_a", "exec_a", "net_a"]
_SIDE_EFFECTS = [SideEffect.NONE, SideEffect.READ, SideEffect.WRITE]
_ACTIONS = [PermissionAction.ALLOW, PermissionAction.ASK, PermissionAction.DENY]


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
# Reusable Hypothesis strategies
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
st_handler_mode = st.sampled_from(["none", "allow", "deny"])


def _make_handler(mode: str) -> Any:
    if mode == "none":
        return None
    if mode == "allow":
        return lambda _c, _s: True
    return lambda _c, _s: False


# ---------------------------------------------------------------------------
# Property 1: Authority / Permission, Approval & Budget Monotonic Narrowing
# ---------------------------------------------------------------------------


class TestProperty1AuthorityMonotonicNarrowing:
    @settings(max_examples=80, deadline=None)
    @given(
        parent=st_optional_policy,
        child=st_optional_policy,
        grandchild=st_optional_policy,
        tool_name=st.sampled_from(_TOOL_NAMES),
        side_effect=st.sampled_from(_SIDE_EFFECTS),
    )
    def test_permission_narrowing_is_monotonic_and_associative(
        self,
        parent: PermissionPolicy | None,
        child: PermissionPolicy | None,
        grandchild: PermissionPolicy | None,
        tool_name: str,
        side_effect: SideEffect,
    ) -> None:
        req = PermissionRequest(tool_name=tool_name, side_effect=side_effect)
        narrowed = narrow_permission_policy(parent, child)

        if parent is None and child is None:
            assert narrowed is None
            return

        assert narrowed is not None
        eff_sev = _SEVERITY[narrowed.evaluate(req).action]
        if parent is not None:
            p_sev = _SEVERITY[parent.evaluate(req).action]
            assert eff_sev >= p_sev, "Child policy widened parent permission!"
        if child is not None:
            c_sev = _SEVERITY[child.evaluate(req).action]
            assert eff_sev >= c_sev, "Narrowed policy weaker than child!"
        if parent is not None and child is not None:
            assert eff_sev == max(
                _SEVERITY[parent.evaluate(req).action],
                _SEVERITY[child.evaluate(req).action],
            )

        # Associativity of 3-tier narrowing (Runtime -> Pool -> Agent)
        left = narrow_permission_policy(narrow_permission_policy(parent, child), grandchild)
        right = narrow_permission_policy(parent, narrow_permission_policy(child, grandchild))
        if left is None or right is None:
            assert left is None and right is None
        else:
            assert left.evaluate(req).action == right.evaluate(req).action

    @settings(max_examples=60, deadline=None)
    @given(
        rt_policy=st_optional_policy,
        pool_policy=st_optional_policy,
        agent_policy=st_optional_policy,
        rt_handler_mode=st_handler_mode,
        pool_handler_mode=st_handler_mode,
        agent_handler_mode=st_handler_mode,
        tool_name=st.sampled_from(_TOOL_NAMES),
        side_effect=st.sampled_from(_SIDE_EFFECTS),
        requires_confirmation=st.booleans(),
    )
    def test_agent_pool_effective_gate_never_widens_parent(
        self,
        rt_policy: PermissionPolicy | None,
        pool_policy: PermissionPolicy | None,
        agent_policy: PermissionPolicy | None,
        rt_handler_mode: str,
        pool_handler_mode: str,
        agent_handler_mode: str,
        tool_name: str,
        side_effect: SideEffect,
        requires_confirmation: bool,
    ) -> None:
        """For EVERY combination of (runtime, pool, agent) policies and approval
        handlers and ANY tool spec: if an agent is allowed to execute the tool,
        the parent (runtime + pool) MUST ALSO have allowed it."""
        spec = ToolSpec(
            name=tool_name,
            description="prop tool",
            input_schema={"type": "object", "properties": {}},
            side_effect=side_effect,
            requires_confirmation=requires_confirmation,
        )
        call = ToolCall(id="tc_prop", name=tool_name, arguments={})

        rt = arcana.Runtime(
            providers={"deepseek": "sk-test"},
            permission_policy=rt_policy,
            confirmation_handler=_make_handler(rt_handler_mode),
        )
        pool = arcana.AgentPool(
            rt,
            permission_policy=pool_policy,
            approval_handler=_make_handler(pool_handler_mode),
        )

        # Parent-only effective gate (agent supplies no overrides)
        parent_policy = narrow_permission_policy(rt_policy, pool_policy)
        parent_approval = pool._resolve_approval_handler(None, allow_override=False)

        # Agent effective gate (agent supplies arbitrary policy & approval_handler)
        agent_effective_policy = narrow_permission_policy(parent_policy, agent_policy)
        agent_effective_approval = pool._resolve_approval_handler(
            _make_handler(agent_handler_mode), allow_override=False
        )

        async def _would_execute(
            policy: PermissionPolicy | None, approval: Any
        ) -> bool:
            gw = ToolGateway(
                registry=ToolRegistry(),
                permission_policy=policy,
                confirmation_callback=approval,
            )
            decision = gw._evaluate_permission(spec)
            if decision is not None and decision.action == PermissionAction.DENY:
                return False
            blocked = await gw._confirm_execution(
                call, spec, permission_decision=decision
            )
            return blocked is None

        async def _check() -> tuple[bool, bool]:
            p_ok = await _would_execute(parent_policy, parent_approval)
            a_ok = await _would_execute(agent_effective_policy, agent_effective_approval)
            return p_ok, a_ok

        parent_ok, agent_ok = asyncio.run(_check())
        assert not (agent_ok and not parent_ok), (
            f"Agent widened parent authority! parent_ok={parent_ok}, agent_ok={agent_ok}, "
            f"rt_pol={rt_policy}, pool_pol={pool_policy}, agent_pol={agent_policy}, "
            f"handlers=({rt_handler_mode},{pool_handler_mode},{agent_handler_mode}), "
            f"spec=({tool_name},{side_effect},{requires_confirmation})"
        )

    @settings(max_examples=60, deadline=None)
    @given(
        parent_cap=st.integers(min_value=100, max_value=5000),
        child_caps=st.lists(
            st.integers(min_value=50, max_value=100_000), min_size=1, max_size=3
        ),
        spends=st.lists(
            st.tuples(
                st.integers(min_value=0, max_value=2),
                st.integers(min_value=1, max_value=1500),
                st.floats(min_value=0.0, max_value=0.05, allow_nan=False, allow_infinity=False),
            ),
            min_size=1,
            max_size=8,
        ),
        probe_est=st.integers(min_value=1, max_value=2000),
    )
    def test_hierarchical_budget_rollup_and_cap_enforcement(
        self,
        parent_cap: int,
        child_caps: list[int],
        spends: list[tuple[int, int, float]],
        probe_est: int,
    ) -> None:
        parent = BudgetTracker(max_tokens=parent_cap, max_cost_usd=10.0)
        children = [
            BudgetTracker(max_tokens=cap, max_cost_usd=100.0, parent=parent)
            for cap in child_caps
        ]

        expected_tokens = 0
        expected_cost = 0.0
        for idx, tok, cost in spends:
            child = children[idx % len(children)]
            child.add_usage(
                TokenUsage(
                    prompt_tokens=tok,
                    completion_tokens=0,
                    total_tokens=tok,
                    cost_estimate=cost,
                ),
                cost=cost,
            )
            expected_tokens += tok
            expected_cost += cost

        # Exact roll-up invariant
        assert parent.tokens_used == expected_tokens
        assert abs(parent.cost_usd - expected_cost) < 1e-9

        # Monotonic affordability: child.can_afford(x) => parent.can_afford(x)
        parent_can = parent.can_afford(estimated_tokens=probe_est)
        for child in children:
            child_can = child.can_afford(estimated_tokens=probe_est)
            if not parent_can:
                assert not child_can, "Child claimed affordable when parent cap exceeded!"

        # Hard check_budget() enforcement when parent is exceeded
        if parent.tokens_used > parent_cap:
            for child in children:
                with pytest.raises(BudgetExceededError):
                    child.check_budget()


# ---------------------------------------------------------------------------
# Property 2: Pause + Resume ~= Uninterrupted Execution
# ---------------------------------------------------------------------------


class TestProperty2PauseResumeEquivalence:
    @settings(
        max_examples=20,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    @given(
        actions=st.lists(
            st.sampled_from(["pin", "unpin", "work"]),
            min_size=3,
            max_size=6,
        ),
        cut1_frac=st.floats(min_value=0.0, max_value=0.999),
        two_pauses=st.booleans(),
        snapshots=st.booleans(),
    )
    def test_pause_and_resume_matches_uninterrupted_run(
        self,
        actions: list[str],
        cut1_frac: float,
        two_pauses: bool,
        snapshots: bool,
    ) -> None:
        """Running `actions` + final recall(turn=1) uninterrupted vs pausing once
        or TWICE across fresh Runtime instances must yield identical output,
        token usage, recalled turn-1 bytes, and surviving PinState."""
        pause_k1 = max(1, min(len(actions) - 1, int(cut1_frac * (len(actions) - 1)) + 1))

        async def _execute() -> None:
            @arcana.tool()
            def echo_work(tag: str) -> str:
                return f"worked:{tag}"

            def _make_scripted_handler(
                shared_state: dict[str, Any],
            ) -> Any:
                async def handler(
                    request: Any, config: Any, trace_ctx: Any = None
                ) -> LLMResponse:
                    step = shared_state["step"]
                    shared_state["step"] += 1

                    # Discover newly created pin_ids from tool results
                    for m in request.messages:
                        if (
                            m.role == MessageRole.TOOL
                            and m.tool_call_id
                            and m.tool_call_id.startswith("pin_")
                        ):
                            if m.tool_call_id not in shared_state["seen_pin_calls"]:
                                shared_state["seen_pin_calls"].add(m.tool_call_id)
                                data = json.loads(_content_text(m.content))
                                if data.get("pinned") and data.get("pin_id"):
                                    shared_state["active_pin_ids"].append(data["pin_id"])

                    if step < len(actions):
                        act = actions[step]
                        if act == "pin":
                            tc = ToolCallRequest(
                                id=f"pin_{step}",
                                name="pin",
                                arguments=json.dumps(
                                    {"content": f"FACT_{step}", "label": f"lbl_{step}"}
                                ),
                            )
                        elif act == "unpin" and shared_state["active_pin_ids"]:
                            pid = shared_state["active_pin_ids"].pop()
                            tc = ToolCallRequest(
                                id=f"unpin_{step}",
                                name="unpin",
                                arguments=json.dumps({"pin_id": pid}),
                            )
                        else:
                            tc = ToolCallRequest(
                                id=f"work_{step}",
                                name="echo_work",
                                arguments=json.dumps({"tag": f"step_{step}"}),
                            )
                        return LLMResponse(
                            content=None,
                            tool_calls=[tc],
                            model="mock",
                            usage=TokenUsage(
                                prompt_tokens=20, completion_tokens=10, total_tokens=30
                            ),
                            finish_reason="tool_calls",
                        )

                    if step == len(actions):
                        # Penultimate turn: recall turn 1 across pause boundary!
                        return LLMResponse(
                            content=None,
                            tool_calls=[
                                ToolCallRequest(
                                    id="tc_recall_t1",
                                    name="recall",
                                    arguments='{"turn": 1}',
                                )
                            ],
                            model="mock",
                            usage=TokenUsage(
                                prompt_tokens=20, completion_tokens=10, total_tokens=30
                            ),
                            finish_reason="tool_calls",
                        )

                    # Final turn: capture recalled turn-1 payload & surviving pinned blocks
                    rec_msg = next(
                        _content_text(m.content)
                        for m in request.messages
                        if m.tool_call_id == "tc_recall_t1"
                    )
                    shared_state["recalled_t1"] = json.loads(rec_msg)
                    shared_state["final_pinned"] = [
                        _content_text(m.content)
                        for m in request.messages
                        if "[pinned:" in _content_text(m.content)
                    ]
                    return LLMResponse(
                        content=f"FINAL_OK:{len(actions)}",
                        model="mock",
                        usage=TokenUsage(
                            prompt_tokens=25, completion_tokens=15, total_tokens=40
                        ),
                        finish_reason="stop",
                    )

                return handler

            with tempfile.TemporaryDirectory() as td:
                ckpt_a = str(Path(td) / "a")
                ckpt_b = str(Path(td) / "b")

                def _make_rt(ckpt_dir: str, handler: Any) -> arcana.Runtime:
                    rt = arcana.Runtime(
                        providers={"deepseek": "sk-test"},
                        tools=[echo_work],
                        on_budget_exceeded="pause",
                        config=arcana.RuntimeConfig(
                            checkpoint_dir=ckpt_dir,
                            cognitive_primitives=["pin", "recall"],
                            trace_include_prompt_snapshots=snapshots,
                            max_turns=25,
                        ),
                    )
                    _wire_scripted_gateway(rt, handler)
                    return rt

                # Run A: uninterrupted
                state_a: dict[str, Any] = {
                    "step": 0,
                    "active_pin_ids": [],
                    "seen_pin_calls": set(),
                    "final_pinned": [],
                    "recalled_t1": None,
                }
                rt_a = _make_rt(ckpt_a, _make_scripted_handler(state_a))
                res_a = await rt_a.run(
                    "Execute sequence",
                    budget=arcana.Budget(max_iterations=25),
                )

                # Run B: pause once or twice across brand-new Runtime instances
                state_b: dict[str, Any] = {
                    "step": 0,
                    "active_pin_ids": [],
                    "seen_pin_calls": set(),
                    "final_pinned": [],
                    "recalled_t1": None,
                }
                handler_b = _make_scripted_handler(state_b)
                rt_b1 = _make_rt(ckpt_b, handler_b)
                paused = await rt_b1.run(
                    "Execute sequence",
                    budget=arcana.Budget(max_iterations=pause_k1),
                )
                assert paused.status == "paused"

                if two_pauses and pause_k1 < len(actions):
                    rt_b_mid = _make_rt(ckpt_b, handler_b)
                    paused = await rt_b_mid.resume(
                        paused.run_id,
                        additional_budget=arcana.Budget(max_iterations=1),
                    )
                    assert paused.status == "paused"

                rt_b_final = _make_rt(ckpt_b, handler_b)
                res_b = await rt_b_final.resume(
                    paused.run_id,
                    additional_budget=arcana.Budget(max_iterations=25),
                )

                assert res_a.success is True and res_b.success is True
                assert res_b.output == res_a.output
                assert res_b.tokens_used == res_a.tokens_used
                assert state_b["final_pinned"] == state_a["final_pinned"]
                assert state_b["recalled_t1"]["found"] is True

                def _norm_pin_ids(obj: Any) -> str:
                    return re.sub(r"p_[0-9a-f]{8}", "p_<id>", json.dumps(obj, sort_keys=True))

                assert _norm_pin_ids(state_b["recalled_t1"]) == _norm_pin_ids(
                    state_a["recalled_t1"]
                )

        asyncio.run(_execute())


# ---------------------------------------------------------------------------
# Property 3: WorkingSet Projection Purity, Determinism, Pairing & Prefix Stability
# ---------------------------------------------------------------------------


class TestProperty3WorkingSetProjectionInvariants:
    @settings(max_examples=60, deadline=None)
    @given(
        turn_specs=st.lists(
            st.tuples(
                st.sampled_from(["chat", "tool"]),
                st.integers(min_value=1, max_value=3),
                st.integers(min_value=20, max_value=450),
                st.booleans(),
            ),
            min_size=1,
            max_size=12,
        ),
        window=st.integers(min_value=1200, max_value=16000),
        mode=st.sampled_from(["adaptive", "always_compress", "off"]),
        prune_floor=st.sampled_from([0.0, 0.35]),
    )
    def test_projection_is_pure_deterministic_and_keeps_tool_pairs_valid(
        self,
        turn_specs: list[tuple[str, int, int, bool]],
        window: int,
        mode: str,
        prune_floor: float,
    ) -> None:
        msgs: list[Message] = [Message(role=MessageRole.SYSTEM, content="System identity.")]
        for t, (kind, n_calls, size, tool_ok) in enumerate(turn_specs, start=1):
            u = Message(role=MessageRole.USER, content=f"U{t}:" + ("x" * size))
            u._turn = t
            msgs.append(u)
            if kind == "tool":
                tcs = [
                    ToolCallRequest(
                        id=f"tc_{t}_{c}",
                        name="lookup",
                        arguments=json.dumps({"q": c}),
                    )
                    for c in range(1, n_calls + 1)
                ]
                a = Message(role=MessageRole.ASSISTANT, content=None, tool_calls=tcs)
                a._turn = t
                msgs.append(a)
                for c in range(1, n_calls + 1):
                    tr = Message(
                        role=MessageRole.TOOL,
                        content=f"R{t}_{c}:" + ("y" * size),
                        tool_call_id=f"tc_{t}_{c}",
                    )
                    tr._turn = t
                    tr._tool_success = tool_ok if c == 1 else (not tool_ok)
                    msgs.append(tr)
            else:
                a = Message(role=MessageRole.ASSISTANT, content=f"A{t}:" + ("z" * size))
                a._turn = t
                msgs.append(a)

        raw_snapshot = [
            (m.role, m.content, m._turn, m.tool_call_id) for m in msgs
        ]

        strategy = ContextStrategy(
            mode=mode,  # type: ignore[arg-type]
            tool_result_prune_min_utilization=prune_floor,
        )
        b1 = WorkingSetBuilder(
            identity="System identity.",
            token_budget=TokenBudget(total_window=window, response_reserve=200),
            strategy=strategy,
        )
        b2 = WorkingSetBuilder(
            identity="System identity.",
            token_budget=TokenBudget(total_window=window, response_reserve=200),
            strategy=strategy,
        )

        out1 = b1.build_conversation_context(msgs, turn=len(turn_specs))
        out2 = b2.build_conversation_context(msgs, turn=len(turn_specs))

        # 1. Input immutability
        assert [
            (m.role, m.content, m._turn, m.tool_call_id) for m in msgs
        ] == raw_snapshot

        # 2. Pure determinism across identical builders
        assert [
            (m.role, m.content, m.tool_call_id) for m in out1
        ] == [(m.role, m.content, m.tool_call_id) for m in out2]

        # 3. System prompt preserved at index 0
        assert out1 and out1[0].role == MessageRole.SYSTEM

        # 4. Tool-call / tool-result pairing integrity (zero orphans, zero dangling calls)
        seen_call_ids: set[str] = set()
        replied_call_ids: set[str] = set()
        for m in out1:
            if m.tool_calls:
                for tc in m.tool_calls:
                    seen_call_ids.add(tc.id)
            if m.role == MessageRole.TOOL:
                assert m.tool_call_id in seen_call_ids, (
                    f"Orphaned tool result {m.tool_call_id} in projected context!"
                )
                replied_call_ids.add(m.tool_call_id)
        assert seen_call_ids == replied_call_ids, (
            f"Dangling tool_calls without matching tool results: {seen_call_ids - replied_call_ids}"
        )

    @settings(max_examples=20, deadline=None)
    @given(
        initial_turns=st.integers(min_value=12, max_value=15),
        follow_ups=st.integers(min_value=1, max_value=3),
    )
    def test_committed_compaction_prefix_stays_byte_stable(
        self, initial_turns: int, follow_ups: int
    ) -> None:
        async def _run() -> None:
            gw = MagicMock()
            gw.default_provider = "mock"
            gw.list_providers.return_value = ["mock"]
            gw.get.return_value = None
            gw.generate = AsyncMock(
                return_value=LLMResponse(
                    content="- Summary point (t1)",
                    model="mock",
                    usage=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
                    finish_reason="stop",
                )
            )
            builder = WorkingSetBuilder(
                identity="Sys.",
                token_budget=TokenBudget(total_window=3600, response_reserve=200),
                gateway=gw,
                recall_enabled=True,
            )
            msgs: list[Message] = [Message(role=MessageRole.SYSTEM, content="Sys.")]
            for t in range(1, initial_turns + 1):
                u = Message(role=MessageRole.USER, content=f"T{t} " + ("alpha " * 120))
                u._turn = t
                a = Message(role=MessageRole.ASSISTANT, content=f"R{t} " + ("beta " * 120))
                a._turn = t
                msgs.extend([u, a])

            raw_before = [m.content for m in msgs]
            out_base = await builder.abuild_conversation_context(msgs, turn=initial_turns)
            assert gw.generate.call_count == 1
            assert [m.content for m in msgs] == raw_before

            for k in range(1, follow_ups + 1):
                u = Message(role=MessageRole.USER, content=f"Short {k}")
                u._turn = initial_turns + k
                a = Message(role=MessageRole.ASSISTANT, content=f"Ok {k}")
                a._turn = initial_turns + k
                msgs.extend([u, a])

            out_next = await builder.abuild_conversation_context(
                msgs, turn=initial_turns + follow_ups
            )
            assert gw.generate.call_count == 1
            assert [m.content for m in out_next[: len(out_base)]] == [
                m.content for m in out_base
            ]

        asyncio.run(_run())


# ---------------------------------------------------------------------------
# Property 4: `recall(ref)` Byte-for-Byte Verbatim Fidelity & Addressing
# ---------------------------------------------------------------------------


class TestProperty4RecallFidelity:
    @settings(max_examples=50, deadline=None)
    @given(
        turns_data=st.lists(
            st.lists(
                st.text(
                    alphabet=st.characters(blacklist_categories=("Cs",)),
                    min_size=1,
                    max_size=180,
                ),
                min_size=1,
                max_size=3,
            ),
            min_size=1,
            max_size=5,
        ),
        spilled=st.booleans(),
    )
    def test_recall_returns_exact_verbatim_bytes_for_turns_and_subcalls(
        self, turns_data: list[list[str]], spilled: bool
    ) -> None:
        from arcana.runtime._conversation_checkpoint import (
            restore_messages,
            serialize_messages,
        )

        all_msgs: list[Message] = [Message(role=MessageRole.SYSTEM, content="Sys.")]
        for t_idx, call_payloads in enumerate(turns_data, start=1):
            tcs = [
                ToolCallRequest(
                    id=f"t{t_idx}_c{c_idx}",
                    name="fetch",
                    arguments=json.dumps({"i": c_idx}),
                )
                for c_idx in range(1, len(call_payloads) + 1)
            ]
            u = Message(role=MessageRole.USER, content=f"goal-{t_idx}")
            u._turn = t_idx
            a = Message(role=MessageRole.ASSISTANT, content=None, tool_calls=tcs)
            a._turn = t_idx
            all_msgs.extend([u, a])
            for c_idx, payload in enumerate(call_payloads, start=1):
                tm = Message(
                    role=MessageRole.TOOL,
                    content="[arcana:spilled preview]" if spilled else payload,
                    tool_call_id=f"t{t_idx}_c{c_idx}",
                )
                tm._turn = t_idx
                if spilled:
                    tm._verbatim_content = payload
                all_msgs.append(tm)

        # Round-trip through checkpoint serialization -> restoration -> rebuild_turn_log
        restored = restore_messages(serialize_messages(all_msgs))
        handler = CognitiveHandler(enabled={"recall"})
        assert handler.rebuild_turn_log_from_messages(restored) == len(turns_data)

        # Every turn & sub-call must recall byte-for-byte identical payload
        for t_idx, call_payloads in enumerate(turns_data, start=1):
            whole = handler.handle_recall(RecallRequest(ref=f"t{t_idx}"))
            assert whole.found is True and whole.turn == t_idx
            tool_contents = [
                m["content"] for m in whole.messages if m.get("role") == "tool"
            ]
            assert tool_contents == call_payloads

            for c_idx, expected in enumerate(call_payloads, start=1):
                sub = handler.handle_recall(RecallRequest(ref=f"t{t_idx}#c{c_idx}"))
                assert sub.found is True and sub.turn == t_idx
                sub_tools = [
                    m["content"] for m in sub.messages if m.get("role") == "tool"
                ]
                assert sub_tools == [expected]

            # Out-of-bounds call index returns found=False
            oob_call = handler.handle_recall(
                RecallRequest(ref=f"t{t_idx}#c{len(call_payloads) + 1}")
            )
            assert oob_call.found is False

        # Out-of-bounds turn returns found=False
        oob_turn = handler.handle_recall(RecallRequest(ref=f"t{len(turns_data) + 1}"))
        assert oob_turn.found is False

    @settings(max_examples=50, deadline=None)
    @given(
        turn=st.integers(min_value=1, max_value=50),
        ref_turn=st.integers(min_value=1, max_value=50),
        call_idx=st.one_of(st.none(), st.integers(min_value=1, max_value=10)),
    )
    def test_recall_request_rejects_conflicting_turn_and_ref(
        self, turn: int, ref_turn: int, call_idx: int | None
    ) -> None:
        ref = f"t{ref_turn}#c{call_idx}" if call_idx is not None else f"t{ref_turn}"
        if turn != ref_turn:
            with pytest.raises(ValidationError):
                RecallRequest(turn=turn, ref=ref)
        else:
            req = RecallRequest(turn=turn, ref=ref)
            assert req.turn == turn
            assert req.ref == ref

    @settings(max_examples=40, deadline=None)
    @given(
        bodies=st.lists(
            st.text(
                alphabet='a"\n\\\t{}[]中文0123456789',
                min_size=50,
                max_size=1200,
            ),
            min_size=1,
            max_size=4,
        ),
        max_chars=st.integers(min_value=300, max_value=1500),
    )
    def test_recall_json_limit_always_produces_valid_json_under_dense_escaping(
        self, bodies: list[str], max_chars: int
    ) -> None:
        """v1.4.1: Even with dense quotes/newlines/backslashes expanding under
        json.dumps(), _fit_recall_json_within_limit ALWAYS returns valid JSON
        strictly <= max_chars."""
        from arcana.runtime.conversation import _fit_recall_json_within_limit

        raw = json.dumps(
            {
                "turn": 1,
                "found": True,
                "messages": [{"role": "tool", "content": b} for b in bodies],
            },
            ensure_ascii=False,
        )
        fitted = _fit_recall_json_within_limit(raw, max_chars)
        assert len(fitted) <= max_chars
        parsed = json.loads(fitted)
        assert parsed["found"] is True
        if len(raw) > max_chars:
            assert parsed.get("truncated") is True

    def test_recall_json_limit_handles_real_builder_py_at_200k_cap(self) -> None:
        """Reproduces the exact v1.4.0 review case: ~198k chars of builder.py
        expanding to >204k under JSON escaping must stay valid JSON <= 200k."""
        from arcana.runtime.conversation import _fit_recall_json_within_limit

        builder_src = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "arcana"
            / "context"
            / "builder.py"
        ).read_text(encoding="utf-8")
        # Repeat/slice to 197_952 chars of real Python code with dense escapes
        repeats = (197_952 // max(len(builder_src), 1)) + 1
        dense_code = (builder_src * repeats)[:197_952]
        raw = json.dumps(
            {
                "turn": 1,
                "found": True,
                "messages": [
                    {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "name": "read", "arguments": "{}"}]},
                    {"role": "tool", "content": dense_code, "tool_call_id": "c1"},
                ],
            },
            ensure_ascii=False,
        )
        assert len(raw) > 200_000, "Test precondition: JSON escaping must push raw > 200k"
        fitted = _fit_recall_json_within_limit(raw, 200_000)
        assert len(fitted) <= 200_000
        parsed = json.loads(fitted)
        assert parsed["truncated"] is True
        assert "[truncated: 197952 chars total]" in parsed["messages"][1]["content"]


# ---------------------------------------------------------------------------
# Property 5: `run()` vs `stream()` Terminal & Structured-Output Parity
# ---------------------------------------------------------------------------


class _StructuredItem(BaseModel):
    label: str
    score: int


class TestProperty5RunStreamParity:
    @settings(max_examples=30, deadline=None)
    @given(
        valid=st.booleans(),
        label=st.text(
            alphabet=st.characters(whitelist_categories=("L", "N", "Zs"), max_codepoint=10000),
            min_size=1,
            max_size=24,
        ),
        score=st.integers(min_value=-1000, max_value=1000),
        think_blocks=st.lists(
            st.text(
                alphabet=st.characters(blacklist_characters="<>", max_codepoint=1000),
                min_size=0,
                max_size=40,
            ),
            min_size=0,
            max_size=2,
        ),
        fence=st.sampled_from(["none", "plain", "json", "JSON"]),
        trailing_done=st.sampled_from(["", " [DONE]", "\n[done]"]),
    )
    def test_run_and_stream_agree_on_structured_output_status_and_payload(
        self,
        valid: bool,
        label: str,
        score: int,
        think_blocks: list[str],
        fence: str,
        trailing_done: str,
    ) -> None:
        if valid:
            body = json.dumps({"label": label, "score": score}, ensure_ascii=False)
        else:
            body = json.dumps({"label": label, "score": "not-an-int"})

        if fence == "plain":
            wrapped = f"```\n{body}\n```"
        elif fence == "json":
            wrapped = f"```json\n{body}\n```"
        elif fence == "JSON":
            wrapped = f"```JSON\n{body}\n```"
        else:
            wrapped = body

        prefix = "".join(f"<think>{tb}</think>\n" for tb in think_blocks)
        raw_reply = f"{prefix}{wrapped}{trailing_done}"

        async def _compare() -> None:
            rt = arcana.Runtime(providers={"deepseek": "sk-test"})

            async def handler(
                request: Any, config: Any, trace_ctx: Any = None
            ) -> LLMResponse:
                return LLMResponse(
                    content=raw_reply,
                    model="mock",
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
                    finish_reason="stop",
                )

            _wire_scripted_gateway(rt, handler)
            run_res = await rt.run("give item", response_format=_StructuredItem)

            events = [
                ev
                async for ev in rt.stream("give item", response_format=_StructuredItem)
            ]
            done = [e for e in events if e.event_type == StreamEventType.RUN_COMPLETE]
            assert len(done) == 1

            assert run_res.status == done[0].status
            if valid:
                assert run_res.status == "completed"
                assert isinstance(run_res.parsed, _StructuredItem)
                expected_dict = run_res.parsed.model_dump(mode="json")
                assert done[0].metadata.get("structured_output") == expected_dict
                assert json.loads(done[0].content or "{}") == expected_dict
            else:
                assert run_res.status == "failed"

        asyncio.run(_compare())


# ---------------------------------------------------------------------------
# Property 6: Multi-Epoch `CompactionOp` Citation Conservation
# ---------------------------------------------------------------------------


class TestProperty6CompactionCitationConservation:
    @settings(max_examples=20, deadline=None)
    @given(
        e1_turns=st.integers(min_value=12, max_value=14),
        e2_extra=st.integers(min_value=12, max_value=14),
        bogus_turn=st.integers(min_value=500, max_value=999),
    )
    def test_consolidated_compaction_preserves_epoch1_citations_and_strips_bogus(
        self, e1_turns: int, e2_extra: int, bogus_turn: int
    ) -> None:
        async def _run() -> None:
            calls = 0

            async def _gen(
                request: Any, config: Any, trace_ctx: Any = None
            ) -> LLMResponse:
                nonlocal calls
                calls += 1
                if calls == 1:
                    text = f"- Earlier fact (t2)\n- Hallucinated (t{bogus_turn})"
                else:
                    text = f"- Retained earlier fact (t2)\n- Newer fact (t{e1_turns})\n- Fake (t{bogus_turn})"
                return LLMResponse(
                    content=text,
                    model="mock",
                    usage=TokenUsage(prompt_tokens=100, completion_tokens=30, total_tokens=130),
                    finish_reason="stop",
                )

            gw = MagicMock()
            gw.default_provider = "mock"
            gw.list_providers.return_value = ["mock"]
            gw.get.return_value = None
            gw.generate = AsyncMock(side_effect=_gen)

            builder = WorkingSetBuilder(
                identity="Sys.",
                token_budget=TokenBudget(total_window=3600, response_reserve=200),
                gateway=gw,
                recall_enabled=True,
            )

            msgs: list[Message] = [Message(role=MessageRole.SYSTEM, content="Sys.")]
            for t in range(1, e1_turns + 1):
                u = Message(role=MessageRole.USER, content=f"E1 {t} " + ("alpha " * 120))
                u._turn = t
                a = Message(role=MessageRole.ASSISTANT, content=f"R1 {t} " + ("beta " * 120))
                a._turn = t
                msgs.extend([u, a])

            out1 = await builder.abuild_conversation_context(msgs, turn=e1_turns)
            assert calls == 1
            assert len(builder._compactions) == 1
            cov1 = set(builder._compactions[0].turns_covered)
            assert 2 in cov1
            sum1 = next(
                _content_text(m.content)
                for m in out1
                if "[arcana:summary" in _content_text(m.content)
            )
            assert "(t2)" in sum1
            assert f"(t{bogus_turn})" not in sum1
            assert f"t{bogus_turn}" in builder._last_invalid_summary_refs

            # Epoch 2: grow enough to force consolidated 2nd compaction
            total_turns = e1_turns + e2_extra
            for t in range(e1_turns + 1, total_turns + 1):
                u = Message(role=MessageRole.USER, content=f"E2 {t} " + ("gamma " * 130))
                u._turn = t
                a = Message(role=MessageRole.ASSISTANT, content=f"R2 {t} " + ("delta " * 130))
                a._turn = t
                msgs.extend([u, a])

            out2 = await builder.abuild_conversation_context(msgs, turn=total_turns)
            assert calls == 2
            assert len(builder._compactions) == 1
            cov2 = set(builder._compactions[0].turns_covered)
            assert cov1.issubset(cov2), f"Lost epoch-1 turns_covered: {cov1 - cov2}"

            sum2 = next(
                _content_text(m.content)
                for m in out2
                if "[arcana:summary" in _content_text(m.content)
            )
            assert "(t2)" in sum2, "Epoch-1 citation (t2) was wrongly stripped!"
            assert f"(t{bogus_turn})" not in sum2
            assert f"t{bogus_turn}" in builder._last_invalid_summary_refs
            assert "t2" not in builder._last_invalid_summary_refs

        asyncio.run(_run())
