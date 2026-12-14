"""AgentPool -- manages named agents with shared communication primitives.

The pool provides infrastructure (Channel, SharedContext, Budget).
The user provides orchestration (who talks to whom, in what order).
The framework NEVER decides topology or turn order.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from arcana._config import Budget
    from arcana.contracts.permission import PermissionPolicy
    from arcana.gateway.budget import BudgetTracker
    from arcana.multi_agent.channel import Channel
    from arcana.multi_agent.shared_context import SharedContext
    from arcana.runtime._authority import _Authority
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
        from arcana.contracts.permission import narrow_permission_policy
        from arcana.multi_agent.channel import Channel
        from arcana.multi_agent.shared_context import SharedContext
        from arcana.runtime._authority import _Authority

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
        # agent derives a monotonically narrower child _Authority via narrow().
        self._permission_policy = permission_policy
        self._approval_handler = approval_handler

        rt_policy = getattr(runtime, "_permission_policy", None)
        rt_handler = getattr(runtime, "_confirmation_handler", None)
        parent_handlers = tuple(
            h for h in (rt_handler, approval_handler) if h is not None
        )
        self._authority: _Authority = _Authority.root(
            permission_policy=narrow_permission_policy(rt_policy, permission_policy),
            approval_handlers=parent_handlers,
            budget=budget_tracker,
            trace_tags={"bundle_id": self._bundle_id},
        )

    @property
    def bundle_id(self) -> str:
        """Trace correlation bundle id shared across all agents in this pool."""
        return self._bundle_id

    def _resolve_budget_tracker(self, budget: Budget | None) -> Any:
        """Return a per-agent tracker linked to the pool tracker when ``budget`` is set.

        Delegates to ``self._authority.narrow(budget=budget)`` so a per-agent
        cap may further restrict spending while usage always rolls up into and
        remains bounded by the pool cap.
        """
        return self._authority.narrow(budget=budget).budget

    def _resolve_approval_handler(
        self,
        agent_handler: Any,
        *,
        allow_override: bool = False,
    ) -> Any:
        """Compose approval callbacks monotonically (Runtime -> Pool -> Agent).

        Delegates to ``self._authority.narrow(approval_handler=agent_handler)``
        so parent handlers always run first (logical AND) and an absent parent
        handler fails closed on parent-mandated confirmations.
        """
        if allow_override and agent_handler is not None:
            return agent_handler
        return self._authority.narrow(approval_handler=agent_handler).approval_callback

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
        """Create a ChatSession governed by a monotonically narrowed ``_Authority``.

        Shared substrate used by both :meth:`add` and ``SubagentService`` so
        authority narrowing, per-task budget caps, and ``source_agent`` /
        ``bundle_id`` trace correlation live in one place.

        By default (``_allow_policy_override=False``), both ``permission_policy``
        (``DENY > ASK > ALLOW``) and ``approval_handler`` (logical AND with
        runtime/pool handlers, fail-closed when parent requires confirmation
        without a parent handler) narrow monotonically via ``self._authority``.
        """
        from arcana.runtime._authority import _Authority

        if _allow_policy_override and (
            permission_policy is not None or approval_handler is not None
        ):
            # Legacy SubagentService opt-in override path (still linked to pool
            # budget and pool bundle_id!).
            narrowed_budget = self._authority.narrow(budget=budget).budget
            merged_tags = dict(self._authority.trace_tags)
            if extra_trace_metadata:
                for k, v in extra_trace_metadata.items():
                    if k != "bundle_id" or "bundle_id" not in merged_tags:
                        merged_tags[k] = v
            child_authority = _Authority.root(
                permission_policy=(
                    permission_policy
                    if permission_policy is not None
                    else self._authority.effective_policy
                ),
                approval_handler=(
                    approval_handler
                    if approval_handler is not None
                    else self._authority.approval_callback
                ),
                budget=narrowed_budget,
                trace_tags=merged_tags,
            )
        else:
            child_authority = self._authority.narrow(
                permission_policy=permission_policy,
                approval_handler=approval_handler,
                budget=budget,
                trace_tags=extra_trace_metadata,
            )

        session = self._runtime._create_pool_session(
            name=name,
            system=system,
            tools=tools,
            provider=provider,
            model=model,
            max_history=max_history,
            budget_tracker=child_authority.budget,
            cognitive_primitives=cognitive_primitives,
            extra_trace_metadata=dict(child_authority.trace_tags),
            permission_policy=child_authority.effective_policy,
            confirmation_callback=child_authority.approval_callback,
        )
        session._authority = child_authority
        return session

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
