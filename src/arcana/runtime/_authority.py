"""Internal immutable authority envelope with guaranteed monotonic narrowing.

Unifies all five authority dimensions into a single composable frozen object so
permissions, approvals, budgets, tool scopes, and trace correlation tags cannot
drift or widen across ``Runtime`` -> ``AgentPool`` -> ``Agent`` -> sub-agents:

1. ``permission_policy``: ``PermissionPolicy | None`` narrowed via
   ``DENY > ASK > ALLOW``.
2. ``allowed_tools``: ``frozenset[str] | None`` narrowed via set intersection
   (``None`` = unrestricted; ``frozenset()`` = deny all tools) and folded into
   ``effective_policy``.
3. ``approval_callback``: composed from an ordered chain of approval gates
   (logical AND across parent -> child). When a parent scope has NO explicit
   approval handler, a fail-closed barrier is recorded at the parent's
   ``effective_policy`` so a child can never self-approve parent-mandated
   confirmations (``SideEffect.WRITE``, ``requires_confirmation=True``, or
   parent ``ASK``/``DENY``).
4. ``budget``: live ``BudgetTracker | None`` linked hierarchically via
   ``BudgetTracker(..., parent=self.budget)`` so child usage rolls up into and
   stays bounded by parent caps.
5. ``trace_tags``: immutable ``MappingProxyType[str, Any]`` preserving parent
   anchor keys such as ``bundle_id``.

Layering: underscore-private L1 module in ``arcana.runtime``. Imports only L0
(``arcana.contracts.*``), L1 (``arcana.gateway.budget.BudgetTracker``), and
stdlib; never imports ``runtime_core``, ``_session``, ``_chat_session``,
``sdk``, or ``eval``.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol

from arcana.contracts.permission import (
    PermissionAction,
    PermissionDecision,
    PermissionMatch,
    PermissionPolicy,
    PermissionRequest,
    PermissionRule,
    narrow_permission_policy,
)
from arcana.contracts.tool import SideEffect, ToolCall, ToolSpec
from arcana.gateway.budget import BudgetTracker

ApprovalCallback = Callable[[ToolCall, ToolSpec], Any]

# Trace tags established by a parent scope that a child cannot overwrite.
_IMMUTABLE_TRACE_ANCHORS = frozenset({"bundle_id"})


class _BudgetConfig(Protocol):
    """Structural protocol accepted for Budget configs without importing _config."""

    @property
    def max_cost_usd(self) -> float | None: ...

    @property
    def max_tokens(self) -> int | None: ...

    @property
    def max_time_ms(self) -> int | None: ...

    @property
    def max_iterations(self) -> int | None: ...


@dataclass(frozen=True)
class _ApprovalGate:
    """Single step in a monotonic approval chain.

    Either wraps an explicit caller-provided ``handler`` (which must return
    truthy), OR represents a ``fail_closed`` parent boundary that rejects any
    tool call already requiring confirmation at that parent level.
    """

    handler: ApprovalCallback | None = None
    fail_closed_policy: PermissionPolicy | None = None
    is_fail_closed: bool = False


def _policy_for_allowed_tools(allowed_tools: frozenset[str]) -> PermissionPolicy:
    """Build a default-deny PermissionPolicy permitting only ``allowed_tools``."""
    rules: list[PermissionRule] = []
    if allowed_tools:
        rules.append(
            PermissionRule(
                id="authority-allowed-tools",
                action=PermissionAction.ALLOW,
                reason="Allowed by _Authority.allowed_tools",
                match=PermissionMatch(tool_names=sorted(allowed_tools)),
            )
        )
    return PermissionPolicy(
        rules=rules,
        default_action=PermissionAction.DENY,
        default_reason="Tool is outside _Authority.allowed_tools allowlist.",
    )


def _requires_confirmation_at_level(
    spec: ToolSpec, policy: PermissionPolicy | None
) -> bool:
    """Return True if ``spec`` requires confirmation under ``policy``."""
    if spec.side_effect == SideEffect.WRITE or spec.requires_confirmation:
        return True
    if policy is not None:
        decision = policy.evaluate(PermissionRequest.from_tool_spec(spec))
        if decision.action in (PermissionAction.ASK, PermissionAction.DENY):
            return True
    return False


@dataclass(frozen=True)
class _Authority:
    """Internal immutable authority envelope; children derive only via :meth:`narrow`.

    The envelope itself is frozen. Its ``budget`` field references a live
    hierarchical :class:`BudgetTracker` node whose parent pointer enforces
    monotonic spending roll-up across sibling agents.
    """

    permission_policy: PermissionPolicy | None = None
    allowed_tools: frozenset[str] | None = None
    budget: BudgetTracker | None = None
    trace_tags: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )
    _approval_gates: tuple[_ApprovalGate, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.trace_tags, MappingProxyType):
            object.__setattr__(
                self, "trace_tags", MappingProxyType(dict(self.trace_tags))
            )

    @classmethod
    def root(
        cls,
        *,
        permission_policy: PermissionPolicy | None = None,
        approval_handler: ApprovalCallback | None = None,
        approval_handlers: Iterable[ApprovalCallback] = (),
        allowed_tools: Iterable[str] | None = None,
        budget: BudgetTracker | None = None,
        trace_tags: Mapping[str, Any] | None = None,
    ) -> _Authority:
        """Create a root _Authority for a top-level scope (Runtime or Pool)."""
        gates: list[_ApprovalGate] = []
        for h in approval_handlers:
            if h is not None:
                gates.append(_ApprovalGate(handler=h))
        if approval_handler is not None:
            gates.append(_ApprovalGate(handler=approval_handler))

        tools_set = frozenset(allowed_tools) if allowed_tools is not None else None
        frozen_tags: Mapping[str, Any] = MappingProxyType(dict(trace_tags or {}))
        return cls(
            permission_policy=permission_policy,
            allowed_tools=tools_set,
            budget=budget,
            trace_tags=frozen_tags,
            _approval_gates=tuple(gates),
        )

    @classmethod
    def strict(
        cls,
        *,
        allowed_tools: Iterable[str] = (),
        rules: list[PermissionRule] | None = None,
        approval_handler: ApprovalCallback | None = None,
        budget: BudgetTracker | None = None,
        trace_tags: Mapping[str, Any] | None = None,
        default_reason: str = "Denied by strict default-deny _Authority.",
    ) -> _Authority:
        """Create a default-deny _Authority preset for internal/testing use.

        Every tool call is denied unless explicitly permitted by ``allowed_tools``
        or an explicit ALLOW/ASK rule in ``rules``.
        """
        tools_set = frozenset(allowed_tools)
        policy_rules: list[PermissionRule] = list(rules or [])
        if tools_set:
            policy_rules.append(
                PermissionRule(
                    id="strict-allowlist",
                    action=PermissionAction.ALLOW,
                    reason="Permitted by strict _Authority allowlist.",
                    match=PermissionMatch(tool_names=sorted(tools_set)),
                )
            )
        strict_policy = PermissionPolicy(
            rules=policy_rules,
            default_action=PermissionAction.DENY,
            default_reason=default_reason,
        )
        return cls.root(
            permission_policy=strict_policy,
            approval_handler=approval_handler,
            allowed_tools=tools_set if not rules else None,
            budget=budget,
            trace_tags=trace_tags,
        )

    @property
    def has_approval_handler(self) -> bool:
        """True if at least one explicit approval handler is configured."""
        return any(g.handler is not None for g in self._approval_gates)

    @property
    def has_fail_closed_parent_gate(self) -> bool:
        """True if any parent scope lacked an approval handler when narrowed."""
        return any(g.is_fail_closed for g in self._approval_gates)

    @property
    def effective_policy(self) -> PermissionPolicy | None:
        """Effective PermissionPolicy incorporating both ``permission_policy``
        and any ``allowed_tools`` allowlist (monotonically narrowed)."""
        tools_policy = (
            _policy_for_allowed_tools(self.allowed_tools)
            if self.allowed_tools is not None
            else None
        )
        return narrow_permission_policy(self.permission_policy, tools_policy)

    @property
    def approval_callback(self) -> ApprovalCallback | None:
        """Single composed approval callback suitable for ``ToolGateway``.

        Returns ``None`` when no explicit handler exists in the gate chain so
        ``ToolGateway`` preserves its native ``CONFIRMATION_REQUIRED`` error
        path. Otherwise returns a callable that runs every gate in order
        (logical AND with fail-closed parent guards).
        """
        if not self.has_approval_handler:
            return None

        gates = self._approval_gates
        if len(gates) == 1 and gates[0].handler is not None:
            return gates[0].handler

        async def _composed_approval(tool_call: ToolCall, spec: ToolSpec) -> bool:
            for gate in gates:
                if gate.is_fail_closed:
                    if _requires_confirmation_at_level(spec, gate.fail_closed_policy):
                        return False
                elif gate.handler is not None:
                    res = gate.handler(tool_call, spec)
                    if inspect.isawaitable(res):
                        res = await res
                    if not res:
                        return False
            return True

        return _composed_approval

    @property
    def guardrail_approval_callback(self) -> ApprovalCallback | None:
        """Approval callback for parent-owned ``GuardrailAction.REQUIRE_APPROVAL``.

        Guardrails are defined at the parent (``Runtime``) scope. If any parent
        scope in the authority chain had NO approval handler
        (``has_fail_closed_parent_gate``), a child's own approval callback MUST
        NOT self-approve a parent guardrail's ``REQUIRE_APPROVAL`` decision.
        """
        if not self.has_approval_handler:
            return None
        if self.has_fail_closed_parent_gate:
            async def _reject_unapproved_parent_guardrail(
                _tool_call: ToolCall, _spec: ToolSpec
            ) -> bool:
                return False

            return _reject_unapproved_parent_guardrail
        return self.approval_callback

    def allows_tool(self, tool_name: str) -> bool:
        """Return False if ``tool_name`` is excluded by ``allowed_tools``."""
        if self.allowed_tools is None:
            return True
        return tool_name in self.allowed_tools

    def evaluate(self, spec: ToolSpec) -> PermissionDecision | None:
        """Evaluate ``effective_policy`` for ``spec``."""
        policy = self.effective_policy
        if policy is None:
            return None
        return policy.evaluate(PermissionRequest.from_tool_spec(spec))

    def narrow(
        self,
        *,
        permission_policy: PermissionPolicy | None = None,
        approval_handler: ApprovalCallback | None = None,
        allowed_tools: Iterable[str] | None = None,
        budget: _BudgetConfig | BudgetTracker | None = None,
        trace_tags: Mapping[str, Any] | None = None,
    ) -> _Authority:
        """Derive a child _Authority that is strictly equal to or narrower than ``self``.

        Guarantees monotonic narrowing across all five dimensions:
        - ``permission_policy``: composed via ``DENY > ASK > ALLOW``.
        - ``allowed_tools``: set intersection when parent is bounded.
        - ``approval_handler``: logical AND with parent handlers; if parent had
          no handler, inserts a fail-closed parent gate before the child handler
          so the child can never self-approve parent-mandated confirmations.
        - ``budget``: child :class:`BudgetTracker` linked with ``parent=self.budget``.
        - ``trace_tags``: additive merge; parent immutable anchors (``bundle_id``)
          cannot be overwritten.
        """
        narrowed_policy = narrow_permission_policy(
            self.permission_policy, permission_policy
        )

        if allowed_tools is None:
            narrowed_tools = self.allowed_tools
        else:
            child_set = frozenset(allowed_tools)
            narrowed_tools = (
                child_set
                if self.allowed_tools is None
                else (self.allowed_tools & child_set)
            )

        gates = list(self._approval_gates)
        if approval_handler is not None:
            if not self.has_approval_handler:
                # Parent had no approver -> record a fail-closed barrier at the
                # parent's policy level before appending the child's handler.
                gates.append(
                    _ApprovalGate(
                        fail_closed_policy=self.effective_policy,
                        is_fail_closed=True,
                    )
                )
            gates.append(_ApprovalGate(handler=approval_handler))

        if budget is None:
            narrowed_budget = self.budget
        elif isinstance(budget, BudgetTracker):
            narrowed_budget = (
                budget
                if (budget is self.budget or budget.parent is self.budget)
                else BudgetTracker(
                    max_cost_usd=budget.max_cost_usd,
                    max_tokens=budget.max_tokens,
                    max_time_ms=budget.max_time_ms,
                    max_iterations=budget.max_iterations,
                    tokens_used=budget.tokens_used,
                    cost_usd=budget.cost_usd,
                    iterations_used=budget.iterations_used,
                    parent=self.budget,
                )
            )
        else:
            narrowed_budget = BudgetTracker(
                max_cost_usd=budget.max_cost_usd,
                max_tokens=budget.max_tokens,
                max_time_ms=budget.max_time_ms,
                max_iterations=budget.max_iterations,
                parent=self.budget,
            )

        merged_tags = dict(self.trace_tags)
        if trace_tags:
            for k, v in trace_tags.items():
                if k in _IMMUTABLE_TRACE_ANCHORS and k in merged_tags:
                    continue
                merged_tags[k] = v

        return _Authority(
            permission_policy=narrowed_policy,
            allowed_tools=narrowed_tools,
            budget=narrowed_budget,
            trace_tags=MappingProxyType(merged_tags),
            _approval_gates=tuple(gates),
        )
