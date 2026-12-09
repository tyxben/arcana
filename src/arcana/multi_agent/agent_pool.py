"""AgentPool -- manages named agents with shared communication primitives.

The pool provides infrastructure (Channel, SharedContext, Budget).
The user provides orchestration (who talks to whom, in what order).
The framework NEVER decides topology or turn order.
"""

from __future__ import annotations

import inspect
import logging
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from arcana._config import Budget
    from arcana.contracts.permission import PermissionPolicy
    from arcana.gateway.budget import BudgetTracker
    from arcana.multi_agent.channel import Channel
    from arcana.multi_agent.shared_context import SharedContext
    from arcana.runtime_core import ChatSession, Runtime

logger = logging.getLogger(__name__)

# Cognitive primitive names are reserved — a user-supplied tool with the
# same name would be shadowed by the runtime's interception. Raise instead
# of silently losing the user's tool (Principle 5: structured feedback).
_COGNITIVE_PRIMITIVE_NAMES = frozenset({"recall", "pin", "unpin"})


class AgentPool:
    """Manages named agents with shared bus, context, and budget.

    Usage::

        pool = AgentPool(runtime)
        planner = pool.add("planner", system="You plan tasks")
        executor = pool.add("executor", system="You execute plans", tools=[...])

        plan = await planner.send("Create a plan for: ...")
        result = await executor.send(f"Execute: {plan.content}")

    The pool provides:

    - Named ChatSessions (pool.add)
    - Shared budget (pool-level BudgetTracker)
    - Shared context (pool.shared) -- key-value store
    - Message channel (pool.channel) -- for complex communication patterns

    Per-agent cognitive primitives (v0.8.0): each :meth:`add` call takes an
    optional ``cognitive_primitives`` list. If omitted, the agent inherits
    the pool-level default (set via ``runtime.collaborate(...)``). Each pool
    agent's cognitive state (pins, recall log) is fully private — never
    shared across the pool. See Principle 8 and Principle 9 in
    ``CONSTITUTION.md``.

    The pool does NOT provide:

    - Turn order (user code decides)
    - Topology (user code decides)
    - Stop conditions (user code decides)
    """

    def __init__(
        self,
        runtime: Runtime,
        *,
        budget_tracker: BudgetTracker | None = None,
        default_cognitive_primitives: list[str] | None = None,
        channel_history_limit: int | None = None,
        bundle_id: str | None = None,
        permission_policy: PermissionPolicy | None = None,
        approval_handler: Any = None,
    ) -> None:
        from arcana.multi_agent.channel import Channel
        from arcana.multi_agent.shared_context import SharedContext

        self._runtime = runtime
        self._budget_tracker = budget_tracker
        self._agents: dict[str, ChatSession] = {}
        self._channel = Channel(history_limit=channel_history_limit)
        self._shared = SharedContext()
        # Pool-level default; inherited by pool.add(...) when it does not
        # specify its own cognitive_primitives. None means "fall back to
        # runtime config default" (the same behaviour as a bare
        # runtime.chat() session).
        self._default_cognitive_primitives = default_cognitive_primitives
        # Shared correlation handle stamped onto every pool member's traces
        # alongside ``source_agent``.
        self._bundle_id = bundle_id or f"bundle-{uuid4().hex[:16]}"
        # Pool-level default permission policy and approval callback; each
        # agent may supply a narrower per-agent override.
        self._permission_policy = permission_policy
        self._approval_handler = approval_handler

    @property
    def bundle_id(self) -> str:
        """Trace correlation bundle id shared across all agents in this pool."""
        return self._bundle_id

    def _resolve_budget_tracker(self, budget: Budget | None) -> Any:
        """Return a per-agent tracker linked to the pool tracker when ``budget`` is set.

        Linking ``parent=self._budget_tracker`` guarantees monotonic budget
        enforcement: a per-agent cap may further restrict spending, while
        usage always rolls up into and remains bounded by the pool cap.
        """
        if budget is not None:
            from arcana.gateway.budget import BudgetTracker

            return BudgetTracker(
                max_cost_usd=budget.max_cost_usd,
                max_tokens=budget.max_tokens,
                max_time_ms=budget.max_time_ms,
                max_iterations=budget.max_iterations,
                parent=self._budget_tracker,
            )
        return self._budget_tracker

    def _resolve_approval_handler(
        self,
        agent_handler: Any,
        *,
        allow_override: bool = False,
    ) -> Any:
        """Compose approval callbacks monotonically (Runtime -> Pool -> Agent).

        When ``allow_override=False`` (default for :meth:`add`):
        - Every configured parent handler (runtime and/or pool) MUST approve
          first; if any parent rejects, execution is denied without calling
          the agent's handler.
        - If a tool already requires confirmation at the parent level (via
          runtime/pool ``permission_policy`` evaluating to ``ASK``/``DENY``, or
          via ``SideEffect.WRITE`` / ``spec.requires_confirmation``) and NO
          parent approval handler is configured, the parent fails closed — an
          agent cannot self-approve by passing ``approval_handler=lambda c, s: True``.
        - Only when the confirmation requirement was introduced solely by the
          agent's own narrower ``permission_policy`` can an agent-only handler
          approve execution.
        """
        runtime_handler = getattr(self._runtime, "_confirmation_handler", None)
        pool_handler = self._approval_handler
        parent_handlers = [h for h in (runtime_handler, pool_handler) if h is not None]

        if allow_override:
            if agent_handler is not None:
                return agent_handler
            if len(parent_handlers) == 1:
                return parent_handlers[0]
            if not parent_handlers:
                return None

        if agent_handler is None:
            if not parent_handlers:
                return None
            if len(parent_handlers) == 1:
                return parent_handlers[0]

            async def _parent_chain(tool_call: Any, spec: Any) -> bool:
                for handler in parent_handlers:
                    res = handler(tool_call, spec)
                    if inspect.isawaitable(res):
                        res = await res
                    if not res:
                        return False
                return True

            return _parent_chain

        from arcana.contracts.permission import (
            PermissionAction,
            PermissionRequest,
            narrow_permission_policy,
        )
        from arcana.contracts.tool import SideEffect

        runtime_policy = getattr(self._runtime, "_permission_policy", None)
        parent_policy = narrow_permission_policy(
            runtime_policy, self._permission_policy
        )

        async def _narrowed_approval(tool_call: Any, spec: Any) -> bool:
            if parent_handlers:
                for handler in parent_handlers:
                    res = handler(tool_call, spec)
                    if inspect.isawaitable(res):
                        res = await res
                    if not res:
                        return False
            else:
                parent_requires_confirm = (
                    getattr(spec, "side_effect", None) == SideEffect.WRITE
                    or bool(getattr(spec, "requires_confirmation", False))
                )
                if not parent_requires_confirm and parent_policy is not None:
                    parent_decision = parent_policy.evaluate(
                        PermissionRequest.from_tool_spec(spec)
                    )
                    if parent_decision.action in (
                        PermissionAction.ASK,
                        PermissionAction.DENY,
                    ):
                        parent_requires_confirm = True
                if parent_requires_confirm:
                    return False

            res = agent_handler(tool_call, spec)
            if inspect.isawaitable(res):
                res = await res
            return bool(res)

        return _narrowed_approval

    def _create_isolated_session(
        self,
        *,
        name: str,
        system: str,
        tools: list[Any] | None = None,
        provider: str | None = None,
        model: str | None = None,
        max_history: int | None = None,
        budget: Budget | None = None,
        cognitive_primitives: list[str] | None = None,
        permission_policy: PermissionPolicy | None = None,
        approval_handler: Any = None,
        extra_trace_metadata: dict[str, Any] | None = None,
        _allow_policy_override: bool = False,
    ) -> ChatSession:
        """Create a ChatSession governed by pool/per-agent budget, policy, and trace tags.

        Shared substrate used by both :meth:`add` and ``SubagentService`` so
        authority narrowing, per-task budget caps, and ``source_agent`` /
        ``bundle_id`` trace correlation live in one place.

        By default (``_allow_policy_override=False``), both ``permission_policy``
        (``DENY > ASK > ALLOW``) and ``approval_handler`` (logical AND with
        runtime/pool handlers, fail-closed when parent requires confirmation
        without a parent handler) narrow monotonically so an agent can never
        widen pool restrictions.
        """
        from arcana.contracts.permission import narrow_permission_policy

        tracker = self._resolve_budget_tracker(budget)
        if _allow_policy_override and permission_policy is not None:
            effective_policy: PermissionPolicy | None = permission_policy
        else:
            runtime_policy = getattr(self._runtime, "_permission_policy", None)
            parent_policy = narrow_permission_policy(
                runtime_policy, self._permission_policy
            )
            effective_policy = narrow_permission_policy(
                parent_policy, permission_policy
            )
        effective_approval = self._resolve_approval_handler(
            approval_handler,
            allow_override=_allow_policy_override,
        )
        trace_meta: dict[str, Any] = {"bundle_id": self._bundle_id}
        if extra_trace_metadata:
            trace_meta.update(extra_trace_metadata)

        return self._runtime._create_pool_session(
            name=name,
            system=system,
            tools=tools,
            provider=provider,
            model=model,
            max_history=max_history,
            budget_tracker=tracker,
            cognitive_primitives=cognitive_primitives,
            extra_trace_metadata=trace_meta,
            permission_policy=effective_policy,
            confirmation_callback=effective_approval,
        )

    def add(
        self,
        name: str,
        *,
        system: str = "",
        tools: list[Any] | None = None,
        provider: str | None = None,
        model: str | None = None,
        max_history: int | None = None,
        cognitive_primitives: list[str] | None = None,
        budget: Budget | None = None,
        permission_policy: PermissionPolicy | None = None,
        approval_handler: Any = None,
        extra_trace_metadata: dict[str, Any] | None = None,
    ) -> ChatSession:
        """Create a named agent (ChatSession) in the pool.

        The agent shares the pool's budget (unless ``budget`` gives it a
        per-agent cap), inherits or narrows the pool's ``permission_policy``,
        and stamps ``source_agent`` + ``bundle_id`` onto its traces.

        Args:
            name: Unique name within the pool. Raises ``ValueError`` if
                a sibling already uses it.
            system: System prompt for this agent.
            tools: Per-agent tool list. A user tool whose name collides
                with an active cognitive primitive (``recall``, ``pin``,
                ``unpin``) raises ``ValueError`` — the runtime would
                otherwise silently intercept one at the expense of the
                other.
            provider / model: Per-agent provider/model override.
            max_history: Per-agent history retention cap.
            cognitive_primitives: Per-agent override of the cognitive
                primitives this agent sees as intercepted tools. ``None``
                (default) inherits the pool-level default; ``[]``
                explicitly opts out; ``["recall", "pin"]`` explicitly
                opts in. Each agent gets its own ``PinState`` /
                recall log — cognitive state is never shared across pool
                members.
            budget: Optional per-agent budget cap linked to the pool's budget
                tracker (usage counts against both, so a per-agent cap can only
                narrow and never exceed the pool cap). When omitted, the agent
                shares the pool's budget tracker directly.
            permission_policy: Optional per-agent permission policy that
                monotonically narrows the pool default (most restrictive of
                pool and agent policy wins: ``DENY > ASK > ALLOW``).
            approval_handler: Optional per-agent approval callback for ASK /
                write tools. Composes monotonically with runtime and pool
                approval handlers (logical AND) and cannot self-approve actions
                that already require confirmation at the runtime/pool level
                when no parent handler is configured.
            extra_trace_metadata: Optional extra correlation keys merged onto
                this agent's trace metadata alongside ``source_agent`` and
                ``bundle_id``.
        """
        if name in self._agents:
            raise ValueError(f"Agent '{name}' already exists in pool")

        # Effective cognitive primitives for this agent: per-agent override
        # beats pool default; None at both levels means "inherit runtime
        # config" (handled downstream by ChatSession).
        effective_primitives: list[str] | None
        if cognitive_primitives is not None:
            effective_primitives = list(cognitive_primitives)
        elif self._default_cognitive_primitives is not None:
            effective_primitives = list(self._default_cognitive_primitives)
        else:
            effective_primitives = None

        # Tool-name / primitive-name collision is a configuration error.
        if effective_primitives and tools:
            active = _COGNITIVE_PRIMITIVE_NAMES & set(effective_primitives)
            # recall/pin implicitly activate unpin too — guard its name as well
            if "pin" in effective_primitives:
                active = active | {"unpin"}
            for tool in tools:
                tool_name = _extract_tool_name(tool)
                if tool_name and tool_name in active:
                    raise ValueError(
                        f"Agent '{name}': user-supplied tool '{tool_name}' "
                        f"collides with active cognitive primitive "
                        f"'{tool_name}'. Rename the tool or drop "
                        f"'{tool_name}' from cognitive_primitives."
                    )

        # Register in channel so it can receive messages
        self._channel.register(name)

        session = self._create_isolated_session(
            name=name,
            system=system or "You are a helpful assistant.",
            tools=tools,
            provider=provider,
            model=model,
            max_history=max_history,
            budget=budget,
            cognitive_primitives=effective_primitives,
            permission_policy=permission_policy,
            approval_handler=approval_handler,
            extra_trace_metadata=extra_trace_metadata,
        )
        self._agents[name] = session
        return session

    @property
    def channel(self) -> Channel:
        """The shared message channel."""
        return self._channel

    @property
    def shared(self) -> SharedContext:
        """The shared key-value context."""
        return self._shared

    @property
    def agents(self) -> dict[str, ChatSession]:
        """All named agents in the pool."""
        return dict(self._agents)

    async def close(self) -> None:
        """Clean up all agents."""
        self._agents.clear()
        self._channel.clear()
        self._shared.clear()

    async def __aenter__(self) -> AgentPool:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()


def _extract_tool_name(tool: Any) -> str | None:
    """Best-effort extraction of a tool's user-visible name.

    Supports ``@arcana.tool`` decorated functions (carry ``_arcana_tool_spec``),
    raw ``ToolSpec`` instances, and anything exposing ``.name`` / ``__name__``.
    Returns ``None`` if no name can be determined — the collision check
    falls back to "don't know, don't block."
    """
    spec = getattr(tool, "_arcana_tool_spec", None)
    if spec is not None and hasattr(spec, "name"):
        return spec.name  # type: ignore[no-any-return]
    name = getattr(tool, "name", None)
    if isinstance(name, str):
        return name
    fn_name = getattr(tool, "__name__", None)
    if isinstance(fn_name, str):
        return fn_name
    return None
