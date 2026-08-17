"""
Arcana Runtime -- the core product.

Create once, use across your application. Provides budget, tools, trace,
and LLM access as managed services.

Usage:
    # Create runtime (once, at app startup)
    runtime = arcana.Runtime(
        providers={"deepseek": "sk-xxx", "openai": "sk-proj-xxx"},
        tools=[my_search, my_calculator],
        budget=arcana.Budget(max_cost_usd=10.0),
        trace=True,
    )

    # Simple: run a task
    result = await runtime.run("Analyze this data")

    # Multi-turn chat
    async with runtime.chat() as c:
        r = await c.send("Hello")
        r = await c.send("Tell me more about X")
        print(c.total_cost_usd)

    # Advanced: manual session control
    async with runtime.session() as s:
        response = await s.llm("What should I search for?")
        data = await s.tool("web_search", query="quantum computing")
        print(s.budget.remaining_usd)
"""

from __future__ import annotations

import asyncio
import fnmatch
import logging
import os
from collections import defaultdict
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

if TYPE_CHECKING:
    from arcana.contracts.llm import Message
    from arcana.graph.nodes.llm_node import LLMNode
    from arcana.graph.nodes.tool_node import ToolNode
    from arcana.graph.state_graph import StateGraph
    from arcana.multi_agent.agent_pool import AgentPool

from pydantic import BaseModel, Field

from arcana.contracts.guardrail import GuardrailEntry
from arcana.contracts.lifecycle import RunEndStats
from arcana.contracts.llm import ModelConfig
from arcana.contracts.mcp import MCPServerConfig
from arcana.contracts.state import AgentState, ExecutionStatus
from arcana.contracts.streaming import StreamEvent

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

import re as _re  # noqa: E402

_CODE_FENCE_RE = _re.compile(
    r"^\s*```(?:json|JSON)?\s*\n(.*?)\n\s*```\s*$",
    _re.DOTALL,
)


def strip_code_fences(text: str) -> str:
    """Strip markdown code fences wrapping JSON output.

    Some providers (GLM, MiniMax) return JSON wrapped like::

        ```json
        {"key": "value"}
        ```

    This helper removes the fences so ``json.loads()`` succeeds.
    If the text does not match the fence pattern it is returned unchanged.
    """
    m = _CODE_FENCE_RE.match(text)
    if m:
        return m.group(1).strip()
    return text


# ---------------------------------------------------------------------------
# Event hook system
# ---------------------------------------------------------------------------

EventCallback = Callable[..., Any]


class _EventBus:
    """Lightweight pub/sub for runtime events."""

    def __init__(self) -> None:
        self._listeners: dict[str, list[tuple[EventCallback, str | None]]] = defaultdict(list)

    def on(
        self, event: str, callback: EventCallback, *, matcher: str | None = None
    ) -> None:
        self._listeners[event].append((callback, matcher))

    def off(self, event: str, callback: EventCallback) -> None:
        listeners = self._listeners.get(event, [])
        for pair in listeners:
            if pair[0] is callback:
                listeners.remove(pair)
                break

    async def emit(self, event_name: str, **kwargs: Any) -> None:
        # ``event_name`` (not ``event``) so callers can pass a typed payload as
        # an ``event=`` keyword without colliding with the positional name.
        # Observer hooks fail open: a raising listener is logged and ignored,
        # never allowed to crash the run or alter control flow. This is what
        # keeps lifecycle hooks observers rather than hidden planners
        # (Constitution v3.6).
        for cb, matcher in self._listeners.get(event_name, []):
            # Optional tool-name matcher (fnmatch-style): the callback only
            # fires for events whose payload carries a matching ``tool_name``
            # (tool_start/tool_end). Events without a tool name never match.
            if matcher is not None:
                tool_name = getattr(kwargs.get("event"), "tool_name", None)
                if tool_name is None or not fnmatch.fnmatchcase(tool_name, matcher):
                    continue
            try:
                result = cb(**kwargs)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                logger.warning(
                    "Runtime event hook for %r raised; ignoring "
                    "(observer hooks fail open).",
                    event_name,
                    exc_info=True,
                )


class Budget(BaseModel):
    """Budget configuration for a Runtime."""

    max_cost_usd: float = 10.0
    max_tokens: int = 500_000
    # Optional extras, enforced by the same BudgetTracker. None = no limit.
    # max_iterations is a budget constraint (exhaustion raises
    # BudgetExceededError, pause-able) — distinct from max_turns, which is
    # loop structure (exhaustion ends the run gracefully).
    max_time_ms: int | None = None
    max_iterations: int | None = None


class ChainStep(BaseModel):
    """A step in a sequential chain/pipeline."""

    name: str
    goal: str  # Prompt for this step
    system: str | None = None  # System prompt for this step
    response_format: Any = None  # type[BaseModel] | None
    tools: list[Any] | None = None  # list[Callable] | None
    provider: str | None = None  # Override provider for this step
    model: str | None = None  # Override model for this step
    on_parse_error: Any = None  # Callable[[str, Exception], BaseModel | None] | None
    budget: Budget | None = None  # Per-step budget cap (soft, within chain budget)

    model_config = {"arbitrary_types_allowed": True}


class ChainResult(BaseModel):
    """Result of a chain/pipeline execution."""

    output: Any = None  # Final step's output
    success: bool = False
    # Final chain status: "completed" | "paused" | "failed". A paused chain
    # stopped at a budget-paused step and carries the resume handle below.
    status: str = "completed"
    paused_step: str | None = None  # Name of the paused step/branch
    paused_run_id: str | None = None  # run_id for runtime.resume (manual relay)
    steps: dict[str, Any] = Field(default_factory=dict)  # name -> output
    total_tokens: int = 0
    total_cost_usd: float = 0.0


class BatchResult(BaseModel):
    """Result of a batch execution (multiple independent runs)."""

    results: list[Any] = Field(default_factory=list)  # list[RunResult]
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    succeeded: int = 0
    failed: int = 0
    # Count of results with status == "paused" (a subset of ``failed`` —
    # paused runs are not successful, but they are resumable).
    paused: int = 0


class BudgetScope:
    """Scoped budget context — runs inside deduct from both scope and runtime.

    Usage::

        async with runtime.budget_scope(max_cost_usd=0.10) as scoped:
            result = await scoped.run("Filter items", ...)
            print(scoped.budget_used_usd)
    """

    def __init__(
        self,
        runtime: Runtime,
        max_cost_usd: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self._runtime = runtime
        self._max_cost_usd = max_cost_usd
        self._max_tokens = max_tokens
        self._cost_used: float = 0.0
        self._tokens_used: int = 0

    @property
    def budget_used_usd(self) -> float:
        return self._cost_used

    @property
    def budget_remaining_usd(self) -> float | None:
        if self._max_cost_usd is None:
            return None
        return max(0.0, self._max_cost_usd - self._cost_used)

    @property
    def tokens_used(self) -> int:
        return self._tokens_used

    @property
    def tokens_remaining(self) -> int | None:
        if self._max_tokens is None:
            return None
        return max(0, self._max_tokens - self._tokens_used)

    async def run(self, goal: str, **kwargs: Any) -> RunResult:
        """Run with scoped budget enforcement."""
        from arcana.gateway.base import BudgetExceededError

        if self._max_cost_usd is not None and self._cost_used > self._max_cost_usd:
            raise BudgetExceededError("Scoped budget exhausted (cost)", budget_type="cost")
        if self._max_tokens is not None and self._tokens_used > self._max_tokens:
            raise BudgetExceededError("Scoped token budget exhausted", budget_type="tokens")

        scope_budget: Budget | None = None
        if self._max_cost_usd is not None or self._max_tokens is not None:
            remaining_cost = (self._max_cost_usd - self._cost_used if self._max_cost_usd is not None else 10.0)
            remaining_tokens = (self._max_tokens - self._tokens_used if self._max_tokens is not None else 500_000)
            scope_budget = Budget(max_cost_usd=remaining_cost, max_tokens=remaining_tokens)

        user_budget: Budget | None = kwargs.pop("budget", None)
        if user_budget and scope_budget:
            scope_budget = Budget(
                max_cost_usd=min(scope_budget.max_cost_usd, user_budget.max_cost_usd),
                max_tokens=min(scope_budget.max_tokens, user_budget.max_tokens),
            )
        elif user_budget:
            scope_budget = user_budget

        result = await self._runtime.run(goal, budget=scope_budget, **kwargs)
        self._cost_used += result.cost_usd
        self._tokens_used += result.tokens_used
        return result


class AgentConfig(BaseModel):
    """Configuration for a single agent in a team."""

    name: str
    prompt: str  # System prompt defining this agent's role/personality
    model: str | None = None  # Override model for this agent
    provider: str | None = None  # Override provider for this agent


class RuntimeConfig(BaseModel):
    """Configuration for an Arcana Runtime."""

    default_provider: str = "deepseek"
    default_model: str | None = None
    # Optional runtime-wide defaults applied to every ModelConfig the
    # runtime resolves (run / chat / stream / resume). None = keep the
    # ModelConfig defaults (timeout 30000 ms, max_tokens 4096) unchanged.
    # Reasoning models routinely exceed 30s on multi-message calls; set
    # default_timeout_ms here instead of wrapping each call site.
    default_timeout_ms: int | None = None
    default_max_tokens: int | None = None
    max_turns: int = 20
    trace_dir: str = "./traces"
    # Checkpoint storage for budget pause/resume. Only used when
    # ``on_budget_exceeded="pause"`` — the default "raise" path never
    # creates checkpoint files.
    checkpoint_dir: str = "./checkpoints"
    system_prompt: str | None = None

    # When True, trace emits PROMPT_SNAPSHOT events containing the full
    # messages/tools/model for each LLM call. Off by default: prompts can
    # carry PII / secrets and bloat trace files. Opt in for deep replay.
    trace_include_prompt_snapshots: bool = False

    # When True, TURN trace events include raw assistant text, thinking text,
    # tool-call arguments, and final answers. Off by default: ordinary traces
    # are evidence-shaped (digests + structure) without retaining user/model
    # prose. Enable only for controlled debugging or legally approved capture.
    trace_include_turn_content: bool = False

    # Developer mode — a single switch for a "trace-first" debug loop.
    # When True, implies ``trace_include_prompt_snapshots=True`` and
    # ``trace_include_turn_content=True`` so ``arcana trace explain`` can
    # reconstruct the full turn offline. Off by default because prompts,
    # responses, thinking, and tool arguments may carry PII / secrets and
    # inflate trace size. The individual flags still take precedence when
    # explicitly set True.
    dev_mode: bool = False

    def model_post_init(self, __context: Any) -> None:  # noqa: ARG002
        # dev_mode is a single switch that turns on per-flag trace verbosity.
        # It only upgrades False → True, never downgrades an explicit True.
        if self.dev_mode and not self.trace_include_prompt_snapshots:
            object.__setattr__(self, "trace_include_prompt_snapshots", True)
        if self.dev_mode and not self.trace_include_turn_content:
            object.__setattr__(self, "trace_include_turn_content", True)

    # Cognitive primitives (v0.7.0). List of primitive names to expose as
    # intercepted tools. Accepted values: "recall", "pin". When empty
    # (default), no behavioral change — no tool specs injected, no
    # handlers instantiated. Opt in per-runtime.
    cognitive_primitives: list[str] = Field(default_factory=list)

    # Hard cap on total pin token budget, as a fraction of the total
    # token window. New pins that would exceed this cap are rejected via
    # a structured PinResult; the framework never auto-unpins. See
    # Principle 9 in CONSTITUTION.md.
    pin_budget_fraction: float = 0.5

    # Provider tool-calling hints (v0.9.x, spec/v1.0.0-stability §3.5a).
    # Default empty — no behavior change. When set AND tools are bound
    # to a request, the resolved hint is rendered as an additional
    # system block separate from the user's authored system prompt.
    # Resolution: per-provider value (tool_calling_hints[name]) wins
    # over the global default (tool_calling_hint). The framework ships
    # NO defaults for any provider — content is always user-supplied
    # (Principle 4: framework provides plumbing, user owns strategy).
    # Recommended hint text per provider lives in docs/guide/providers.md.
    tool_calling_hint: str | None = None
    tool_calling_hints: dict[str, str] = Field(default_factory=dict)

    # Skills v1. Empty by default: no skill catalog is scanned and no skill
    # context is injected unless the caller configures paths. Paths may point to
    # a SKILL.md file, a directory containing SKILL.md, or a directory tree.
    skill_paths: list[str] = Field(default_factory=list)
    max_skills: int = 3


class Runtime:
    """
    Arcana Agent Runtime -- create once, use many times.

    Holds long-lived resources:
    - Provider connections (gateway registry, with automatic fallback chain)
    - Tool registry + gateway
    - Trace backend
    - Default budget policy
    - Default engine config

    Provider fallback behavior:
        When multiple providers are registered (e.g.
        ``providers={"deepseek": "sk-xxx", "openai": "sk-yyy"}``),
        the runtime automatically builds a fallback chain based on
        registration order (dict key order). The first provider is
        primary; subsequent providers serve as fallbacks. If the
        primary provider fails with a retryable error after exhausting
        retries, the request is automatically forwarded to the next
        provider in the chain.

        Use ``runtime.fallback_order`` to inspect the resolved order.

    Args:
        providers: Mapping of provider name to API key. The first key
            becomes the default provider; remaining keys form the
            automatic fallback chain in insertion order.
        namespace: Optional namespace for tenant isolation. When set,
            memory and trace are partitioned so that multiple Runtimes
            sharing the same backing stores don't see each other's data.
            When ``None`` (the default), behavior is unchanged.
    """

    def __init__(
        self,
        *,
        providers: dict[str, str | dict[str, str]] | None = None,  # {"deepseek": "sk-xxx"} or {"deepseek": {"api_key": "sk-xxx", "model": "deepseek-reasoner"}}
        tools: list[Callable] | None = None,  # type: ignore[type-arg]
        guardrails: list[Callable | GuardrailEntry] | None = None,  # type: ignore[type-arg]
        mcp_servers: list[MCPServerConfig] | None = None,
        budget: Budget | None = None,
        trace: bool = False,
        memory: bool = False,
        memory_budget_tokens: int = 800,
        config: RuntimeConfig | None = None,
        namespace: str | None = None,
        context_strategy: Any = None,  # ContextStrategy | str | None
        on_budget_exceeded: Literal["raise", "pause"] = "raise",
    ) -> None:
        if on_budget_exceeded not in ("raise", "pause"):
            raise ValueError(
                f"on_budget_exceeded must be 'raise' or 'pause', got {on_budget_exceeded!r}"
            )
        self._on_budget_exceeded = on_budget_exceeded
        self._config = config or RuntimeConfig()
        self._budget_policy = budget or Budget()
        self._namespace = namespace
        self._tool_guardrails = list(guardrails or [])

        # Parse context strategy
        from arcana.contracts.context import ContextStrategy

        if isinstance(context_strategy, str):
            self._context_strategy = ContextStrategy(mode=context_strategy)
        elif isinstance(context_strategy, ContextStrategy):
            self._context_strategy = context_strategy
        else:
            self._context_strategy = ContextStrategy()  # default adaptive

        # Setup providers (long-lived)
        self._gateway = self._setup_providers(providers or {})

        # Setup trace (long-lived) -- BEFORE tools so the shared tool gateway
        # is constructed with the trace writer and its TOOL_CALL audit events
        # (and permission / guardrail decision metadata) are actually written.
        self._trace_writer = None
        if trace:
            from arcana.trace.writer import TraceWriter

            self._trace_writer = TraceWriter(
                trace_dir=self._config.trace_dir,
                namespace=self._namespace,
            )

        # Setup tools (long-lived)
        self._tool_registry = None
        self._tool_gateway = None
        if tools:
            self._tool_registry, self._tool_gateway = self._setup_tools(tools)

        # Store MCP configs for lazy connection
        self._mcp_configs = mcp_servers or []
        self._mcp_client: Any = None  # MCPClient, set after connect_mcp()

        # Setup skill registry (optional, default off)
        self._skill_registry = self._setup_skills(self._config.skill_paths)

        # Cumulative budget tracking across runs (lock protects concurrent run() calls)
        self._totals_lock = asyncio.Lock()
        self._total_tokens_used: int = 0
        self._total_cost_usd: float = 0.0

        # Memory (cross-run context)
        self._memory_store: Any = None
        if memory:
            from arcana.memory.run_memory import RunMemoryStore

            self._memory_store = RunMemoryStore(
                default_budget_tokens=memory_budget_tokens,
                namespace=self._namespace,
            )

        # Event hooks
        self._events = _EventBus()

    # ------------------------------------------------------------------
    # Context manager (ensures cleanup of HTTP connections etc.)
    # ------------------------------------------------------------------

    async def __aenter__(self) -> Runtime:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    # ------------------------------------------------------------------
    # Event hooks
    # ------------------------------------------------------------------

    def on(
        self, event: str, callback: EventCallback, *, matcher: str | None = None
    ) -> Runtime:
        """Subscribe to runtime events. Returns self for chaining.

        Events:
            "run_start": (run_id: str, goal: str)
            "run_end": (run_id: str, result: RunResult, stats: RunEndStats)
            "error": (run_id: str, error: Exception)
            "turn_start" / "turn_end": (event: TurnStartEvent | TurnEndEvent)
            "tool_start" / "tool_end": (event: ToolStartEvent | ToolEndEvent)
            "llm_request" / "llm_response": (event: LLMRequestEvent | LLMResponseEvent)

        ``matcher`` is an optional fnmatch-style tool-name pattern
        (e.g. ``"mcp__*"``): the callback only fires for events whose
        payload carries a matching ``tool_name`` (``tool_start`` /
        ``tool_end``). Events without a tool name never match. Filtering
        is observational only -- it changes no execution semantics.

        All hooks are observers: return values are ignored and a raising
        hook is logged and swallowed (fail open).
        """
        self._events.on(event, callback, matcher=matcher)
        return self

    def off(self, event: str, callback: EventCallback) -> Runtime:
        """Unsubscribe from runtime events."""
        self._events.off(event, callback)
        return self

    async def run(
        self,
        goal: str,
        *,
        engine: str = "conversation",
        max_turns: int | None = None,
        budget: Budget | None = None,
        tools: list[Callable] | None = None,  # type: ignore[type-arg]
        skills: list[str] | None = None,
        auto_route: bool = True,
        response_format: type[BaseModel] | None = None,
        images: list[str] | None = None,
        input_handler: Callable | None = None,  # type: ignore[type-arg]
        system: str | None = None,
        context: dict[str, Any] | str | None = None,
        provider: str | None = None,
        model: str | None = None,
        on_parse_error: Callable | None = None,  # type: ignore[type-arg]
        on_budget_exceeded: Literal["raise", "pause"] | None = None,
    ) -> RunResult:
        """
        Run a task to completion.

        Args:
            goal: What to accomplish
            engine: "conversation" (V2, default) or "adaptive" (V1)
            max_turns: Override default max turns
            budget: Override default budget for this run
            tools: Additional tools for this run only
            skills: Optional skill names to force into this run's working set
                when those skills exist in ``RuntimeConfig.skill_paths``.
            auto_route: Enable intent-routing fast paths. When False, the
                conversation engine skips classifier-based direct-answer
                routing and enters the normal turn loop.
            response_format: Pydantic model class for structured output.
                When provided, the LLM response is parsed and validated
                against this model. ``result.output`` will be an instance
                of the model rather than a plain string. Tools remain
                available — the agent uses tools during reasoning and
                returns structured output on the final turn.
            images: Optional list of image inputs (URLs, file paths, or
                data URIs) to include in the initial user message.
            input_handler: Optional callback for the ask_user built-in tool.
                Can be sync or async. When None, the LLM receives a fallback
                message and proceeds with best judgment.
            system: System prompt for this run. Overrides
                ``RuntimeConfig.system_prompt``. When None, falls back to
                the config value or the engine's default.
            context: Additional context for the agent. A dict is serialized
                as JSON; a string is used as-is. Injected into the goal as
                a ``<context>`` block so the agent can reference prior step
                outputs or external data.
            provider: Override the default provider for this run only.
            model: Override the default model for this run only.
            on_parse_error: Optional callback invoked when the LLM returns
                text that cannot be parsed into the ``response_format``
                model.  Receives ``(raw_string, error)`` where *error* is
                a ``json.JSONDecodeError`` or ``pydantic.ValidationError``.
                Return a fixed ``BaseModel`` instance to recover, or
                ``None`` to preserve the failure.  Supports async.

                Does NOT fire for provider-level rejections (e.g. the
                provider does not support ``json_schema`` mode) -- those
                surface as ``ProviderError`` and are handled by provider
                capability detection / auto-downgrade.
            on_budget_exceeded: Per-run override of the Runtime's
                ``on_budget_exceeded`` policy. ``"raise"`` (default)
                propagates ``BudgetExceededError``; ``"pause"`` returns a
                resumable ``RunResult(status="paused")`` instead.
        """
        import json as _json

        if on_budget_exceeded is not None and on_budget_exceeded not in ("raise", "pause"):
            raise ValueError(
                f"on_budget_exceeded must be 'raise' or 'pause', got {on_budget_exceeded!r}"
            )

        # Auto-connect MCP on first run
        if self._mcp_configs and not self._mcp_client:
            await self.connect_mcp()

        # Inject context into goal
        if context is not None:
            if isinstance(context, dict):
                context_str = _json.dumps(context, ensure_ascii=False, indent=2)
            else:
                context_str = str(context)
            goal = f"{goal}\n\n<context>\n{context_str}\n</context>"

        # Hint when many tools are registered
        if self._tool_registry and len(self._tool_registry.list_tools()) > 5:
            logger.info(
                "Runtime has %d tools registered; consider using "
                "LazyToolRegistry to reduce prompt size.",
                len(self._tool_registry.list_tools()),
            )

        # Memory: retrieve relevant facts for this goal
        memory_context = ""
        if self._memory_store and self._memory_store.fact_count > 0:
            memory_context = self._memory_store.retrieve(goal)

        session = self._create_session(
            engine=engine,
            max_turns=max_turns,
            budget=budget,
            extra_tools=tools,
            skill_names=skills,
            auto_route=auto_route,
            memory_context=memory_context,
            response_format=response_format,
            images=images,
            input_handler=input_handler,
            system=system,
            provider=provider,
            model=model,
            on_parse_error=on_parse_error,
            on_budget_exceeded=on_budget_exceeded,
        )

        run_id = getattr(session, "run_id", "unknown")
        await self._events.emit("run_start", run_id=run_id, goal=goal)

        result: RunResult | None = None
        try:
            result = await session.run(goal)
        except (asyncio.CancelledError, KeyboardInterrupt) as exc:
            # Ensure partial budget is still tracked before re-raising
            logger.info("Run %s cancelled; recording partial budget.", run_id)
            await self._events.emit("error", run_id=run_id, error=exc)
            raise
        except Exception as exc:
            await self._events.emit("error", run_id=run_id, error=exc)
            raise
        finally:
            # Always accumulate whatever budget was used, even on cancellation.
            # Session's budget tracker has the authoritative partial usage.
            if result is not None:
                async with self._totals_lock:
                    self._total_tokens_used += result.tokens_used
                    self._total_cost_usd += result.cost_usd
            elif session.state is not None:
                # Cancelled before RunResult was built -- pull from AgentState
                async with self._totals_lock:
                    self._total_tokens_used += session.state.tokens_used
                    self._total_cost_usd += session.state.cost_usd

        # Memory: store result facts
        if self._memory_store and result.success:
            self._memory_store.store_run_result(
                goal=goal,
                answer=str(result.output) if result.output else "",
                run_id=result.run_id,
            )

        await self._events.emit(
            "run_end",
            run_id=run_id,
            result=result,
            stats=RunEndStats(
                total_turns=result.steps,
                total_tokens=result.tokens_used,
                total_cost_usd=result.cost_usd,
            ),
        )

        return result

    async def resume(
        self,
        run_id: str,
        *,
        additional_budget: Budget,
    ) -> RunResult:
        """Resume a budget-paused run with additional budget.

        Loads the latest verified checkpoint for ``run_id`` (written when a
        run paused with ``on_budget_exceeded="pause"``), restores the
        conversation and the usage already spent, and continues the turn
        loop under the same ``run_id``. The new tracker's limits are seeded
        as ``used + additional`` so prior spending counts against the total.

        Args:
            run_id: The paused run's ID (``RunResult.run_id``).
            additional_budget: Extra budget granted on top of what the run
                already spent.

        Returns:
            RunResult for the continued run (``status`` may be "completed",
            "paused" again, or "failed").

        Raises:
            ValueError: No checkpoint for ``run_id``, or the run is not in
                "paused" status.
            HashVerificationError: The checkpoint failed integrity
                verification (tampered or corrupted).
        """
        from arcana.gateway.budget import BudgetTracker
        from arcana.runtime.conversation import ConversationAgent
        from arcana.runtime.state_manager import StateManager

        state_manager = StateManager(
            trace_writer=self._trace_writer,
            checkpoint_dir=self._config.checkpoint_dir,
        )
        snapshot = await state_manager.load_snapshot(run_id)
        if snapshot is None:
            raise ValueError(f"No checkpoint found for run '{run_id}'.")
        state_manager.verify_snapshot(snapshot)  # raises HashVerificationError
        saved = snapshot.state
        if saved.status != ExecutionStatus.PAUSED:
            raise ValueError(
                f"Run '{run_id}' is not paused (status: {saved.status.value!r}); "
                "only budget-paused runs can be resumed."
            )

        # Seed the new tracker: prior usage counts, limits are used + additional.
        tracker = BudgetTracker(
            max_cost_usd=saved.cost_usd + additional_budget.max_cost_usd,
            max_tokens=saved.tokens_used + additional_budget.max_tokens,
            max_time_ms=additional_budget.max_time_ms,
            max_iterations=(
                saved.current_step + additional_budget.max_iterations
                if additional_budget.max_iterations is not None
                else None
            ),
            tokens_used=saved.tokens_used,
            cost_usd=saved.cost_usd,
            iterations_used=saved.current_step,
        )

        from arcana.context.builder import WorkingSetBuilder
        from arcana.contracts.context import TokenBudget

        ctx_system = (
            self._config.system_prompt
            or "You are a helpful assistant. Answer the user's request directly and completely."
        )
        agent = ConversationAgent(
            gateway=self._gateway,
            model_config=self._resolve_model_config(),
            tool_gateway=self._tool_gateway_for_run(None),
            budget_tracker=tracker,
            trace_writer=self._trace_writer,
            state_manager=state_manager,
            max_turns=self._config.max_turns,
            system_prompt=ctx_system,
            context_builder=WorkingSetBuilder(
                identity=ctx_system,
                token_budget=TokenBudget(total_window=128_000),
                goal=None,
                gateway=self._gateway,
            ),
            on_budget_exceeded="pause",
            event_emitter=self._events,
        )

        goal = saved.goal or ""
        await self._events.emit("run_start", run_id=run_id, goal=goal)
        try:
            state = await agent.resume(run_id)
        except Exception as exc:
            await self._events.emit("error", run_id=run_id, error=exc)
            raise

        # Persist the terminal state so a later resume() sees this run is no
        # longer paused (resume-of-completed is a clear error). A re-paused
        # run already wrote its own "budget_paused" checkpoint.
        if state.status != ExecutionStatus.PAUSED:
            from arcana.contracts.trace import TraceContext

            await state_manager.checkpoint(
                state, TraceContext(run_id=run_id), reason="run_finished"
            )

        result = RunResult(
            output=state.working_memory.get(
                "answer", state.working_memory.get("result", "")
            ),
            success=state.status.value == "completed",
            status=state.status.value,
            steps=state.current_step,
            tokens_used=state.tokens_used,
            cost_usd=state.cost_usd,
            run_id=state.run_id,
            context_report=state.last_context_report,
        )
        # Accumulate only the post-resume delta: the paused run already
        # accounted its own usage into the runtime totals.
        async with self._totals_lock:
            self._total_tokens_used += result.tokens_used - saved.tokens_used
            self._total_cost_usd += result.cost_usd - saved.cost_usd

        await self._events.emit(
            "run_end",
            run_id=run_id,
            result=result,
            stats=RunEndStats(
                total_turns=result.steps,
                total_tokens=result.tokens_used,
                total_cost_usd=result.cost_usd,
            ),
        )
        return result

    async def stream(
        self,
        goal: str,
        *,
        engine: str = "conversation",
        max_turns: int | None = None,
        input_handler: Callable | None = None,  # type: ignore[type-arg]
        system: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        auto_route: bool = True,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Stream agent execution events.

        Usage::

            async for event in runtime.stream("Analyze this"):
                print(event.event_type, event.content)

        Only the ``conversation`` engine supports streaming.
        """
        if engine != "conversation":
            raise ValueError("Streaming only supported with engine='conversation'")

        # Auto-connect MCP on first stream
        if self._mcp_configs and not self._mcp_client:
            await self.connect_mcp()

        # Memory: retrieve relevant facts (same path as run())
        memory_context = ""
        if self._memory_store and self._memory_store.fact_count > 0:
            memory_context = self._memory_store.retrieve(goal)

        from arcana.routing.classifier import RuleBasedClassifier
        from arcana.runtime.conversation import ConversationAgent

        if provider or model:
            resolved_provider = provider or self._config.default_provider
            resolved_model = model or self._config.default_model
            if not resolved_model:
                p = self._gateway.get(resolved_provider)
                if p and hasattr(p, "default_model") and isinstance(p.default_model, str):
                    resolved_model = p.default_model
                else:
                    raise ValueError(f"No default model for provider '{resolved_provider}'")
            model_config = self._build_model_config(resolved_provider, resolved_model)
        else:
            model_config = self._resolve_model_config()
        classifier = RuleBasedClassifier() if auto_route else None

        agent_kwargs: dict[str, Any] = {
            "gateway": self._gateway,
            "model_config": model_config,
            "tool_gateway": self._tool_gateway,
            "budget_tracker": self._create_budget_tracker(),
            "trace_writer": self._trace_writer,
            "intent_classifier": classifier,
            "auto_route": auto_route,
            "max_turns": max_turns or self._config.max_turns,
            "trace_include_prompt_snapshots": self._config.trace_include_prompt_snapshots,
            "trace_include_turn_content": self._config.trace_include_turn_content,
            "cognitive_primitives": list(self._config.cognitive_primitives),
            "pin_budget_fraction": self._config.pin_budget_fraction,
            "tool_calling_hint": self._config.tool_calling_hint,
            "tool_calling_hints": dict(self._config.tool_calling_hints),
            "event_emitter": self._events,
        }
        if memory_context:
            agent_kwargs["memory_context"] = memory_context
        if input_handler is not None:
            agent_kwargs["input_handler"] = input_handler
        resolved_system = system or self._config.system_prompt
        if resolved_system:
            agent_kwargs["system_prompt"] = resolved_system

        # Create WorkingSetBuilder with strategy from Runtime
        from arcana.context.builder import WorkingSetBuilder
        from arcana.contracts.context import ContextStrategy, TokenBudget

        stream_system = resolved_system or "You are a helpful assistant. Answer the user's request directly and completely."
        ctx_strategy = getattr(self, "_context_strategy", None) or ContextStrategy()
        ctx_builder = WorkingSetBuilder(
            identity=stream_system,
            token_budget=TokenBudget(total_window=128_000),
            goal=None,
            gateway=self._gateway,
            strategy=ctx_strategy,
            skill_registry=getattr(self, "_skill_registry", None),
            max_skills=self._config.max_skills,
        )
        agent_kwargs["context_builder"] = ctx_builder

        agent = ConversationAgent(**agent_kwargs)

        try:
            async for event in agent.astream(goal):
                yield event
        finally:
            state = getattr(agent, "_state", None)
            if state is not None:
                async with self._totals_lock:
                    self._total_tokens_used += state.tokens_used
                    self._total_cost_usd += state.cost_usd

    async def connect_mcp(self) -> list[str]:
        """Connect to configured MCP servers and register tools.

        Returns list of registered MCP tool names.
        """
        if not self._mcp_configs:
            return []

        from arcana.mcp.setup import setup_mcp_tools

        # Ensure we have a tool registry/gateway
        if not self._tool_registry:
            from arcana.tool_gateway.gateway import ToolGateway
            from arcana.tool_gateway.registry import ToolRegistry

            self._tool_registry = ToolRegistry()
            self._tool_gateway = ToolGateway(
                registry=self._tool_registry,
                guardrails=list(self._tool_guardrails),
                trace_writer=self._trace_writer,
            )

        self._mcp_client = await setup_mcp_tools(
            self._mcp_configs,
            self._tool_registry,
            trace_writer=self._trace_writer,
        )

        return [name for name, _ in self._mcp_client.get_all_tools()]

    async def close(self) -> None:
        """Cleanup runtime resources."""
        if self._mcp_client:
            await self._mcp_client.disconnect_all()
            self._mcp_client = None

        # Close tool gateway (releases execution backend resources)
        if self._tool_gateway is not None:
            await self._tool_gateway.close()

        # Close provider HTTP clients to release connection pools
        if self._gateway is not None:
            await self._gateway.close()

    @asynccontextmanager
    async def session(
        self,
        *,
        engine: str = "conversation",
        max_turns: int | None = None,
        budget: Budget | None = None,
        tools: list[Callable] | None = None,  # type: ignore[type-arg]
        system: str | None = None,
    ) -> AsyncGenerator[Session, None]:
        """
        Create a session for manual control.

        Usage:
            async with runtime.session() as s:
                result = await s.run("Do something")
                print(s.state)
                print(s.trace_events)
        """
        s = self._create_session(
            engine=engine,
            max_turns=max_turns,
            budget=budget,
            extra_tools=tools,
            system=system,
        )
        try:
            yield s
        finally:
            pass  # Session cleanup if needed

    @asynccontextmanager
    async def chat(
        self,
        *,
        system_prompt: str | None = None,
        max_turns_per_message: int = 10,
        budget: Budget | None = None,
        input_handler: Callable | None = None,  # type: ignore[type-arg]
        max_history: int | None = None,
    ) -> AsyncGenerator[ChatSession, None]:
        """Create a multi-turn chat session.

        Unlike ``run()`` (single goal -> result), ``chat()`` maintains
        conversation history across multiple user messages.  Each ``send()``
        is one conversation turn where the agent may use tools before
        responding.

        Args:
            max_history: Maximum number of non-system messages to retain.
                When set, older non-system messages are trimmed after each
                ``send()`` / ``stream()`` call.  System messages are always
                preserved.  ``None`` (default) means unlimited -- no trimming.

        Usage::

            async with runtime.chat() as c:
                r = await c.send("Hello")
                r = await c.send("Tell me more about X")
                print(c.total_cost_usd)
        """
        session = ChatSession(
            runtime=self,
            system_prompt=system_prompt,
            max_turns_per_message=max_turns_per_message,
            budget=budget,
            input_handler=input_handler,
            max_history=max_history,
        )
        try:
            yield session
        finally:
            pass  # Cleanup if needed

    def create_chat_session(
        self,
        *,
        system_prompt: str | None = None,
        max_turns_per_message: int = 10,
        budget: Budget | None = None,
        input_handler: Callable | None = None,  # type: ignore[type-arg]
        max_history: int | None = None,
    ) -> ChatSession:
        """Create a chat session without a context manager.

        Use this when you need to hold a session across HTTP requests
        or other boundaries where ``async with runtime.chat()`` is
        inconvenient::

            session = runtime.create_chat_session()
            r = await session.send("Hello")
            # ... later, in another request ...
            r = await session.send("Follow up")

        The session has the same API as one from ``runtime.chat()``.
        """
        return ChatSession(
            runtime=self,
            system_prompt=system_prompt,
            max_turns_per_message=max_turns_per_message,
            budget=budget,
            input_handler=input_handler,
            max_history=max_history,
        )

    async def chain(
        self,
        steps: list[ChainStep | list[ChainStep]],
        *,
        input: str = "",
        budget: Budget | None = None,
    ) -> ChainResult:
        """
        Run a pipeline of agent steps with optional parallel branches.

        Each step's output is automatically passed as context to the next.
        Use nested lists for parallel execution::

            steps=[
                ChainStep(name="filter", ...),
                [ChainStep(name="classify", ...), ChainStep(name="analyze", ...)],
                ChainStep(name="integrate", ...),
            ]

        Args:
            steps: Ordered list. Each element is a ``ChainStep`` (sequential)
                or a ``list[ChainStep]`` (parallel branch).
            input: Initial input text fed as context to the first step
            budget: Shared budget across all steps

        Budget behavior: with the default ``on_budget_exceeded="raise"``, a
        budget stop propagates ``BudgetExceededError`` out of ``chain()``
        (prior step outputs are lost — use pause mode for recoverable
        runs). With ``"pause"``, the chain stops at the paused step and
        returns a partial ``ChainResult(status="paused")`` carrying
        ``paused_step`` / ``paused_run_id`` for a manual relay via
        :meth:`resume`.
        """
        step_outputs: dict[str, Any] = {}
        total_tokens = 0
        total_cost_usd = 0.0
        current_context: str = input

        def _chain_remaining_budget() -> Budget | None:
            if budget is None:
                return None
            return Budget(
                max_cost_usd=max(0.0, budget.max_cost_usd - total_cost_usd),
                max_tokens=max(0, budget.max_tokens - total_tokens),
                # Time/iteration limits are not divisible across steps;
                # carry them through unchanged instead of dropping them.
                max_time_ms=budget.max_time_ms,
                max_iterations=budget.max_iterations,
            )

        def _min_opt(a: int | None, b: int | None) -> int | None:
            """min() over optional limits, treating None as unbounded."""
            if a is None:
                return b
            if b is None:
                return a
            return min(a, b)

        def _effective_budget(step_budget: Budget | None) -> Budget | None:
            """Compute effective budget: min(step_budget, chain_remaining)."""
            if budget is None and step_budget is None:
                return None
            chain_remaining = _chain_remaining_budget()
            if step_budget is not None and chain_remaining is not None:
                return Budget(
                    max_cost_usd=min(step_budget.max_cost_usd, chain_remaining.max_cost_usd),
                    max_tokens=min(step_budget.max_tokens, chain_remaining.max_tokens),
                    max_time_ms=_min_opt(step_budget.max_time_ms, chain_remaining.max_time_ms),
                    max_iterations=_min_opt(step_budget.max_iterations, chain_remaining.max_iterations),
                )
            return step_budget if step_budget is not None else chain_remaining

        def _parallel_budgets(parallel_steps: list[ChainStep]) -> list[Budget | None]:
            """Allocate the remaining chain budget across parallel branches.

            Parallel branches cannot each receive the full remaining chain
            budget; otherwise their combined spend may exceed the chain cap.
            When a chain budget exists, split the remaining budget evenly and
            then apply each branch's own step budget as an additional cap.
            """
            if budget is None:
                return [_effective_budget(s.budget) for s in parallel_steps]

            remaining = _chain_remaining_budget()
            if remaining is None:
                return [_effective_budget(s.budget) for s in parallel_steps]

            branch_count = len(parallel_steps)
            if branch_count == 0:
                return []
            if remaining.max_cost_usd <= 0:
                from arcana.gateway.base import BudgetExceededError

                raise BudgetExceededError(
                    "Chain cost budget exhausted before parallel group",
                    budget_type="cost",
                )
            if remaining.max_tokens < branch_count:
                from arcana.gateway.base import BudgetExceededError

                raise BudgetExceededError(
                    "Chain token budget too small for parallel group",
                    budget_type="tokens",
                )

            cost_share = remaining.max_cost_usd / branch_count
            token_base = remaining.max_tokens // branch_count
            token_remainder = remaining.max_tokens % branch_count

            allocated: list[Budget | None] = []
            for index, step in enumerate(parallel_steps):
                branch_budget = Budget(
                    max_cost_usd=cost_share,
                    max_tokens=token_base + (1 if index < token_remainder else 0),
                    max_time_ms=remaining.max_time_ms,
                    max_iterations=remaining.max_iterations,
                )
                if step.budget is not None:
                    branch_budget = Budget(
                        max_cost_usd=min(step.budget.max_cost_usd, branch_budget.max_cost_usd),
                        max_tokens=min(step.budget.max_tokens, branch_budget.max_tokens),
                        max_time_ms=_min_opt(step.budget.max_time_ms, branch_budget.max_time_ms),
                        max_iterations=_min_opt(step.budget.max_iterations, branch_budget.max_iterations),
                    )
                allocated.append(branch_budget)
            return allocated

        for step_or_group in steps:
            if isinstance(step_or_group, list):
                # Parallel execution
                parallel_steps = step_or_group
                parallel_budgets = _parallel_budgets(parallel_steps)

                async def _run_parallel(s: ChainStep, ctx: str, eff_budget: Budget | None) -> tuple[str, RunResult]:
                    ctx_val: dict[str, Any] | str | None = ctx if ctx else None
                    r = await self.run(
                        s.goal, system=s.system, response_format=s.response_format,
                        tools=s.tools, budget=eff_budget, context=ctx_val,
                        provider=s.provider, model=s.model,
                        on_parse_error=s.on_parse_error,
                    )
                    return s.name, r

                results = await asyncio.gather(
                    *[
                        _run_parallel(s, current_context, eff_budget)
                        for s, eff_budget in zip(parallel_steps, parallel_budgets, strict=True)
                    ],
                )

                failed = False
                paused: tuple[str, str] | None = None  # (branch name, run_id)
                context_parts: list[str] = []
                for name, result in results:
                    step_outputs[name] = result.output
                    total_tokens += result.tokens_used
                    total_cost_usd += result.cost_usd
                    if result.status == "paused" and paused is None:
                        # Multiple branches may pause in the same group; the
                        # first one (in branch order) carries the contract.
                        paused = (name, result.run_id)
                    elif not result.success:
                        failed = True
                    if result.output is not None:
                        if isinstance(result.output, BaseModel):
                            output_str = result.output.model_dump_json(indent=2)
                        else:
                            output_str = str(result.output)
                        context_parts.append(f"[{name}]:\n{output_str}")

                # A paused branch is recoverable and carries the resume
                # handle, so it takes precedence over plain failures.
                if paused is not None:
                    return ChainResult(
                        output=None, success=False, status="paused",
                        paused_step=paused[0], paused_run_id=paused[1],
                        steps=step_outputs,
                        total_tokens=total_tokens, total_cost_usd=total_cost_usd,
                    )
                if failed:
                    return ChainResult(
                        output=None, success=False, status="failed", steps=step_outputs,
                        total_tokens=total_tokens, total_cost_usd=total_cost_usd,
                    )
                current_context = "\n\n".join(context_parts)
            else:
                # Sequential execution
                step = step_or_group
                ctx: dict[str, Any] | str | None = current_context if current_context else None

                result = await self.run(
                    step.goal, system=step.system, response_format=step.response_format,
                    tools=step.tools, budget=_effective_budget(step.budget), context=ctx,
                    provider=step.provider, model=step.model,
                    on_parse_error=step.on_parse_error,
                )

                step_outputs[step.name] = result.output
                total_tokens += result.tokens_used
                total_cost_usd += result.cost_usd

                if result.status == "paused":
                    # Stop the chain but keep the resume handle: the caller
                    # can runtime.resume(paused_run_id, ...) and relay the
                    # output into a fresh chain for the remaining steps.
                    return ChainResult(
                        output=result.output, success=False, status="paused",
                        paused_step=step.name, paused_run_id=result.run_id,
                        steps=step_outputs,
                        total_tokens=total_tokens, total_cost_usd=total_cost_usd,
                    )
                if not result.success:
                    return ChainResult(
                        output=result.output, success=False, status="failed",
                        steps=step_outputs,
                        total_tokens=total_tokens, total_cost_usd=total_cost_usd,
                    )

                if result.output is not None:
                    if isinstance(result.output, BaseModel):
                        current_context = result.output.model_dump_json(indent=2)
                    else:
                        current_context = str(result.output)
                else:
                    current_context = ""

        output: Any
        if steps:
            last = steps[-1]
            if isinstance(last, list):
                output = {s.name: step_outputs[s.name] for s in last}
            else:
                output = step_outputs.get(last.name)
        else:
            output = None

        return ChainResult(
            output=output, success=True, steps=step_outputs,
            total_tokens=total_tokens, total_cost_usd=total_cost_usd,
        )

    # ------------------------------------------------------------------
    # Batch execution
    # ------------------------------------------------------------------

    async def run_batch(
        self,
        tasks: list[dict[str, Any]],
        *,
        concurrency: int = 5,
    ) -> BatchResult:
        """Run multiple independent tasks concurrently.

        Each task dict must have a ``"goal"`` key and may include any
        keyword arguments accepted by :meth:`run` (``tools``, ``system``,
        ``provider``, ``model``, ``response_format``, etc.).

        Individual failures do not crash the batch -- the corresponding
        ``RunResult`` will have ``success=False``.

        Args:
            tasks: List of task dicts, each with ``"goal"`` key and
                optional kwargs matching ``run()`` parameters.
            concurrency: Maximum number of concurrent runs (default 5).

        Returns:
            BatchResult with all results preserving input order.
        """
        if not tasks:
            return BatchResult()

        semaphore = asyncio.Semaphore(concurrency)

        async def _guarded_run(task: dict[str, Any]) -> RunResult:
            goal = task.pop("goal") if "goal" in task else task.get("goal", "")
            # Rebuild task dict without 'goal' for kwargs
            kwargs = {k: v for k, v in task.items() if k != "goal"}
            async with semaphore:
                try:
                    return await self.run(goal, **kwargs)
                except Exception as exc:
                    logger.warning("Batch task failed: %s", exc)
                    return RunResult(
                        output=str(exc),
                        success=False,
                        status="failed",
                    )

        # Copy each task dict so pop doesn't mutate caller's data
        results = await asyncio.gather(
            *[_guarded_run(dict(t)) for t in tasks],
        )

        total_tokens = sum(r.tokens_used for r in results)
        total_cost = sum(r.cost_usd for r in results)
        succeeded = sum(1 for r in results if r.success)
        failed = sum(1 for r in results if not r.success)
        paused = sum(1 for r in results if r.status == "paused")

        return BatchResult(
            results=list(results),
            total_tokens=total_tokens,
            total_cost_usd=total_cost,
            succeeded=succeeded,
            failed=failed,
            paused=paused,
        )

    # ------------------------------------------------------------------
    # Budget scoping
    # ------------------------------------------------------------------

    @asynccontextmanager
    async def budget_scope(
        self,
        max_cost_usd: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncGenerator[BudgetScope, None]:
        """Create a scoped budget context.

        Runs inside the scope deduct from both the scope budget and
        the runtime's global budget. When the scope is exhausted,
        only runs inside the scope are affected.
        """
        scope = BudgetScope(self, max_cost_usd=max_cost_usd, max_tokens=max_tokens)
        yield scope

    # ------------------------------------------------------------------
    # Graph node factories
    # ------------------------------------------------------------------

    def make_llm_node(self, *, system_prompt: str | None = None) -> LLMNode:
        """Create an LLMNode pre-wired with this Runtime's gateway and model config."""
        from arcana.graph.nodes.llm_node import LLMNode

        model_config = self._resolve_model_config()
        return LLMNode(
            self._gateway,
            model_config=model_config,
            system_prompt=system_prompt,
        )

    def make_tool_node(self) -> ToolNode:
        """Create a ToolNode pre-wired with this Runtime's tool gateway."""
        from arcana.graph.nodes.tool_node import ToolNode

        if self._tool_gateway is None:
            raise ValueError(
                "No tools registered. Pass tools= to Runtime() before calling make_tool_node()."
            )
        return ToolNode(self._tool_gateway)

    # ------------------------------------------------------------------
    # Graph factory
    # ------------------------------------------------------------------

    def graph(self, state_schema: type | None = None) -> StateGraph:
        """
        Create a StateGraph connected to this Runtime's resources.

        The graph uses Runtime's gateway for LLM calls and Runtime's
        tool_gateway for tool execution when called from node functions.

        Args:
            state_schema: Pydantic model for graph state (optional)

        Returns:
            StateGraph ready for node/edge configuration

        Example::

            graph = runtime.graph(state_schema=MyState)
            graph.add_node("search", search_fn)
            graph.add_edge(START, "search")
            app = graph.compile()
            result = await app.ainvoke(initial_state)
        """
        from arcana.graph.state_graph import StateGraph

        return StateGraph(state_schema=state_schema)

    # ------------------------------------------------------------------
    # Multi-agent collaboration
    # ------------------------------------------------------------------

    def collaborate(
        self,
        *,
        budget: Budget | None = None,
        cognitive_primitives: list[str] | None = None,
        channel_history_limit: int | None = None,
    ) -> AgentPool:
        """Create a collaboration pool for multi-agent communication.

        Returns an :class:`AgentPool` that provides shared communication
        primitives. The pool itself is an async context manager — enter it
        with ``async with`` to get automatic cleanup on exit. The user is
        responsible for orchestration; the framework does not impose
        topology, turn order, or stop conditions.

        Args:
            budget: Optional pool-level budget; all agents in the pool
                share one ``BudgetTracker``.
            cognitive_primitives: Pool-level default for
                :ref:`cognitive primitives <cognitive-primitives>` (v0.7.0+).
                Each :meth:`AgentPool.add` call inherits this list unless it
                supplies its own ``cognitive_primitives`` argument. ``None``
                (default) falls back to ``RuntimeConfig.cognitive_primitives``.
            channel_history_limit: Optional bound on the pool ``Channel``'s
                retained message history (v0.8.1+). ``None`` (default) keeps
                unbounded history -- fine for short-lived pools, but
                long-running pools should set a positive ``int`` to bound
                memory. ``0`` disables history retention. Negative values
                raise ``ValueError``. Delivery queues are unaffected; only
                the read-only ``channel.history`` view is bounded.

        Usage::

            async with runtime.collaborate(cognitive_primitives=["pin"]) as pool:
                planner = pool.add("planner", system="You plan")
                # executor opts out even though the pool enables pin
                executor = pool.add("executor", system="You execute",
                                    cognitive_primitives=[])

                plan = await planner.send("Make a plan for: ...")
                result = await executor.send(f"Execute: {plan.content}")

        This is a synchronous factory. Do not ``await`` the return value.
        """
        from arcana.gateway.budget import BudgetTracker
        from arcana.multi_agent.agent_pool import AgentPool

        budget_tracker = None
        if budget:
            budget_tracker = BudgetTracker(
                max_cost_usd=budget.max_cost_usd,
                max_tokens=budget.max_tokens,
                max_time_ms=budget.max_time_ms,
                max_iterations=budget.max_iterations,
            )

        return AgentPool(
            self,
            budget_tracker=budget_tracker,
            default_cognitive_primitives=cognitive_primitives,
            channel_history_limit=channel_history_limit,
        )

    def _create_pool_session(
        self,
        *,
        name: str,
        system: str,
        tools: list[Any] | None = None,
        provider: str | None = None,
        model: str | None = None,
        max_history: int | None = None,
        budget_tracker: Any = None,
        cognitive_primitives: list[str] | None = None,
        extra_trace_metadata: dict[str, Any] | None = None,
        permission_policy: Any = None,
        confirmation_callback: Callable | None = None,  # type: ignore[type-arg]
    ) -> ChatSession:
        """Create a ChatSession for use in an AgentPool or subagent service.

        Internal helper -- shares the caller's BudgetTracker and supports
        per-agent provider/model/tools/cognitive_primitives overrides.
        ``extra_trace_metadata`` stamps additional correlation keys
        (bundle_id / delegated_by_run_id) onto every emitted trace event.
        ``permission_policy`` / ``confirmation_callback`` govern the per-agent
        tool gateway (subagent authority narrowing + approval).
        """
        return ChatSession(
            runtime=self,
            system_prompt=system,
            max_history=max_history,
            _budget_tracker=budget_tracker,
            _provider=provider,
            _model=model,
            _tools=tools,
            _cognitive_primitives=cognitive_primitives,
            _pool_agent_name=name,
            _extra_trace_metadata=extra_trace_metadata,
            _permission_policy=permission_policy,
            _confirmation_callback=confirmation_callback,
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def budget_remaining_usd(self) -> float | None:
        """Remaining USD budget, or None if no budget limit is set."""
        if self._budget_policy.max_cost_usd is None:
            return None
        return max(0.0, self._budget_policy.max_cost_usd - self._total_cost_usd)

    @property
    def budget_used_usd(self) -> float:
        """Total USD spent across all runs."""
        return self._total_cost_usd

    @property
    def tokens_remaining(self) -> int | None:
        """Remaining token budget, or None if no token limit is set."""
        if self._budget_policy.max_tokens is None:
            return None
        return max(0, self._budget_policy.max_tokens - self._total_tokens_used)

    @property
    def tokens_used(self) -> int:
        """Total tokens used across all runs."""
        return self._total_tokens_used

    @property
    def providers(self) -> list[str]:
        """List registered provider names."""
        return list(self._gateway.list_providers())

    @property
    def fallback_order(self) -> list[str]:
        """Return the provider fallback order for the default provider.

        The first element is the default (primary) provider. Subsequent
        elements are fallback providers in the order they will be tried
        when the primary exhausts retries on a retryable error.
        """
        default = self._gateway.default_provider
        if default is None:
            return []
        chain = self._gateway.get_fallback_chain(default)
        return [default, *chain]

    @property
    def tools(self) -> list[str]:
        """List registered tool names."""
        if self._tool_registry:
            return list(self._tool_registry.list_tools())
        return []

    @property
    def namespace(self) -> str | None:
        """The namespace for tenant isolation, or None."""
        return self._namespace

    @property
    def memory(self) -> Any:
        """Access the memory store (if enabled)."""
        return self._memory_store

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _setup_providers(self, providers: dict[str, str | dict[str, str]]) -> Any:
        """Setup provider registry from {name: api_key} or {name: {api_key, model}} dict."""
        from arcana.gateway.providers.openai_compatible import (
            OpenAICompatibleProvider,
            create_deepseek_provider,
            create_gemini_provider,
            create_glm_provider,
            create_kimi_provider,
            create_minimax_provider,
            create_ollama_provider,
        )
        from arcana.gateway.registry import ModelGatewayRegistry

        gateway = ModelGatewayRegistry()

        factory_map: dict[str, Callable[[str], Any]] = {
            "deepseek": lambda key: create_deepseek_provider(key),
            "gemini": lambda key: create_gemini_provider(key),
            "kimi": lambda key: create_kimi_provider(key),
            "glm": lambda key: create_glm_provider(key),
            "minimax": lambda key: create_minimax_provider(key),
            "ollama": lambda _: create_ollama_provider(),
            "openai": lambda key: OpenAICompatibleProvider(
                provider_name="openai",
                api_key=key,
                base_url="https://api.openai.com/v1",
                default_model="gpt-4o-mini",
            ),
        }

        # Handle Anthropic separately (needs SDK)
        def _create_anthropic(key: str) -> Any:
            from arcana.gateway.providers.anthropic import AnthropicProvider

            return AnthropicProvider(api_key=key)

        factory_map["anthropic"] = _create_anthropic

        for name, config_value in providers.items():
            if isinstance(config_value, dict):
                api_key = config_value.get("api_key", "")
                model_override = config_value.get("model")
            else:
                api_key = config_value
                model_override = None

            # Resolve from env if empty
            if not api_key:
                env_var = f"{name.upper()}_API_KEY"
                api_key = os.environ.get(env_var, "")

            if name in factory_map:
                provider_instance = factory_map[name](api_key)
                # Override default model if specified
                if model_override and hasattr(provider_instance, "_default_model"):
                    provider_instance._default_model = model_override
                gateway.register(name, provider_instance)
            elif isinstance(config_value, dict) and config_value.get("base_url"):
                # Custom OpenAI-compatible provider with explicit base_url
                from arcana.gateway.providers.openai_compatible import ProviderProfile

                def _as_bool(v: str | bool, default: bool) -> bool:
                    """Coerce config-supplied profile flags (typed ``str | bool``
                    because the providers dict allows both) to a clean ``bool``.
                    Strings like ``"true"``/``"false"`` come from env-style
                    config; anything unrecognised falls back to ``default``."""
                    if isinstance(v, bool):
                        return v
                    if isinstance(v, str):
                        s = v.strip().lower()
                        if s in {"true", "1", "yes", "on"}:
                            return True
                        if s in {"false", "0", "no", "off", ""}:
                            return False
                    return default

                custom_profile = ProviderProfile(
                    tool_calls=_as_bool(config_value.get("tool_calls", True), True),
                    json_schema=_as_bool(config_value.get("json_schema", False), False),
                    json_mode=_as_bool(config_value.get("json_mode", True), True),
                    stream_options=_as_bool(config_value.get("stream_options", False), False),
                )
                provider_instance = OpenAICompatibleProvider(
                    provider_name=name,
                    api_key=api_key,
                    base_url=config_value["base_url"],
                    default_model=config_value.get("model"),
                    profile=custom_profile,
                )
                gateway.register(name, provider_instance)
            else:
                raise ValueError(
                    f"Unknown provider '{name}'. "
                    f"Supported: {list(factory_map.keys())}. "
                    f"For custom providers, pass a dict with 'base_url': "
                    f"providers={{'{name}': {{'api_key': '...', 'base_url': '...', 'model': '...'}}}}"
                )

        if providers:
            gateway.set_default(self._config.default_provider)

            # Auto-build fallback chain: default provider falls back to the
            # remaining registered providers in dict insertion order.
            provider_names = list(providers.keys())
            default = self._config.default_provider
            fallbacks = [n for n in provider_names if n != default]
            if fallbacks:
                gateway.set_fallback_chain(default, fallbacks)
                logger.info(
                    "Provider fallback chain: %s -> %s",
                    default,
                    " -> ".join(fallbacks),
                )

        return gateway

    def _setup_tools(
        self, tools: list[Callable]  # type: ignore[type-arg]
    ) -> tuple[Any, Any]:
        """Setup tool registry + gateway from decorated functions."""
        from arcana.sdk import _FunctionToolProvider
        from arcana.tool_gateway.gateway import ToolGateway
        from arcana.tool_gateway.registry import ToolRegistry

        registry = ToolRegistry()
        for func in tools:
            # Support Tool wrapper instances
            if hasattr(func, "_fn"):
                func = func._fn
            spec = getattr(func, "_arcana_tool_spec", None)
            if spec is None:
                continue
            registry.register(_FunctionToolProvider(spec=spec, func=func))

        gateway = ToolGateway(
            registry=registry,
            guardrails=list(self._tool_guardrails),
            trace_writer=self._trace_writer,
        )
        return registry, gateway

    def _setup_skills(self, skill_paths: list[str]) -> Any:
        """Load configured SKILL.md files into a registry, or return None."""
        if not skill_paths:
            return None
        from arcana.contracts.skill import SkillRegistry

        registry = SkillRegistry.from_paths(skill_paths, scope="project")
        return registry if registry.total_count > 0 else None

    def _tool_gateway_for_run(
        self,
        extra_tools: list[Callable] | None = None,  # type: ignore[type-arg]
    ) -> Any:
        """Return a run-scoped gateway containing runtime and per-run tools."""
        if not extra_tools:
            return self._tool_gateway

        from arcana.sdk import _FunctionToolProvider
        from arcana.tool_gateway.gateway import ToolGateway
        from arcana.tool_gateway.registry import ToolRegistry

        registry = ToolRegistry()
        base_gateway = self._tool_gateway

        if base_gateway is not None:
            for name in base_gateway.registry.list_tools():
                provider = base_gateway.registry.get(name)
                if provider is not None:
                    registry.register(provider)

        registered_extra = False
        for func in extra_tools:
            if hasattr(func, "_fn"):
                func = func._fn
            spec = getattr(func, "_arcana_tool_spec", None)
            if spec is None:
                continue
            registry.register(_FunctionToolProvider(spec=spec, func=func))
            registered_extra = True

        if not registered_extra:
            return self._tool_gateway

        if base_gateway is None:
            return ToolGateway(
                registry=registry,
                trace_writer=self._trace_writer,
                guardrails=list(self._tool_guardrails),
            )

        return ToolGateway(
            registry=registry,
            trace_writer=base_gateway.trace_writer,
            granted_capabilities=set(base_gateway.granted_capabilities),
            permission_policy=base_gateway.permission_policy,
            confirmation_callback=base_gateway.confirmation_callback,
            guardrails=list(base_gateway.guardrails),
            backend=base_gateway.backend,
            idempotency_cache_limit=base_gateway._idempotency_cache_limit,
        )

    def _create_session(
        self,
        engine: str = "conversation",
        max_turns: int | None = None,
        budget: Budget | None = None,
        extra_tools: list[Callable] | None = None,  # type: ignore[type-arg]
        skill_names: list[str] | None = None,
        auto_route: bool = True,
        memory_context: str = "",
        response_format: type[BaseModel] | None = None,
        images: list[str] | None = None,
        input_handler: Callable | None = None,  # type: ignore[type-arg]
        system: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        on_parse_error: Callable | None = None,  # type: ignore[type-arg]
        on_budget_exceeded: str | None = None,
    ) -> Session:
        """Create a new session with per-run resources."""
        return Session(
            runtime=self,
            engine=engine,
            max_turns=max_turns or self._config.max_turns,
            budget=budget or self._budget_policy,
            extra_tools=extra_tools,
            skill_names=skill_names,
            auto_route=auto_route,
            memory_context=memory_context,
            response_format=response_format,
            images=images,
            input_handler=input_handler,
            system=system,
            provider=provider,
            model=model,
            on_parse_error=on_parse_error,
            on_budget_exceeded=on_budget_exceeded,
        )

    def _create_budget_tracker(self) -> Any:
        """Create a fresh BudgetTracker from the runtime's budget policy."""
        from arcana.gateway.budget import BudgetTracker

        return BudgetTracker(
            max_cost_usd=self._budget_policy.max_cost_usd,
            max_tokens=self._budget_policy.max_tokens,
            max_time_ms=self._budget_policy.max_time_ms,
            max_iterations=self._budget_policy.max_iterations,
        )

    def _resolve_model_config(self) -> ModelConfig:
        """Get default ModelConfig.

        Resolution order:
        1. RuntimeConfig.default_model (user-provided)
        2. Provider's default_model attribute
        3. Raise ValueError -- never guess a hardcoded model name
        """
        provider_name = self._config.default_provider
        model_id = self._config.default_model
        if not model_id:
            provider = self._gateway.get(provider_name)
            if (
                provider
                and hasattr(provider, "default_model")
                and isinstance(provider.default_model, str)
            ):
                model_id = provider.default_model
            else:
                msg = (
                    f"No default model configured for provider '{provider_name}'. "
                    "Pass default_model in RuntimeConfig or register a provider with a default_model."
                )
                raise ValueError(msg)
        return self._build_model_config(provider_name, model_id)

    def _build_model_config(self, provider_name: str, model_id: str) -> ModelConfig:
        """Build a ModelConfig, applying runtime-level LLM call defaults.

        ``RuntimeConfig.default_timeout_ms`` / ``default_max_tokens``
        override the ModelConfig defaults (30000 ms / 4096 tokens) when
        set. When ``default_max_tokens`` is None, reasoning models get a
        larger default (``utils/models.DEFAULT_REASONING_MAX_TOKENS``) so
        their thinking budget is not starved; otherwise the ModelConfig
        defaults apply unchanged.
        Explicitly constructed ModelConfig instances are never touched.
        """
        from arcana.utils.models import default_max_tokens_for

        overrides: dict[str, Any] = {}
        if self._config.default_timeout_ms is not None:
            overrides["timeout_ms"] = self._config.default_timeout_ms
        if self._config.default_max_tokens is not None:
            overrides["max_tokens"] = self._config.default_max_tokens
        elif (reasoning_mt := default_max_tokens_for(model_id)) is not None:
            overrides["max_tokens"] = reasoning_mt
        return ModelConfig(provider=provider_name, model_id=model_id, **overrides)


class Session:
    """
    Per-run execution context.

    Holds run-scoped resources:
    - run_id
    - per-run budget tracker
    - per-run trace context
    - per-run state
    """

    def __init__(
        self,
        runtime: Runtime,
        engine: str = "conversation",
        max_turns: int = 20,
        budget: Budget | None = None,
        extra_tools: list[Callable] | None = None,  # type: ignore[type-arg]
        skill_names: list[str] | None = None,
        auto_route: bool = True,
        memory_context: str = "",
        response_format: type[BaseModel] | None = None,
        images: list[str] | None = None,
        input_handler: Callable | None = None,  # type: ignore[type-arg]
        system: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        on_parse_error: Callable | None = None,  # type: ignore[type-arg]
        on_budget_exceeded: str | None = None,
    ) -> None:
        self._runtime = runtime
        self._engine = engine
        self._max_turns = max_turns
        self._budget_config = budget or Budget()
        self._extra_tools = extra_tools
        self._skill_names = list(skill_names or [])
        self._auto_route = auto_route
        self._memory_context = memory_context
        self._response_format = response_format
        self._images = images
        self._input_handler = input_handler
        self._system = system
        self._provider_override = provider
        self._model_override = model
        self._on_parse_error = on_parse_error
        self._on_budget_exceeded = on_budget_exceeded

        # Per-run resources
        self.run_id = str(uuid4())
        self.state: AgentState | None = None

        # Per-run budget tracker
        from arcana.gateway.budget import BudgetTracker

        self.budget = BudgetTracker(
            max_cost_usd=self._budget_config.max_cost_usd,
            max_tokens=self._budget_config.max_tokens,
            max_time_ms=self._budget_config.max_time_ms,
            max_iterations=self._budget_config.max_iterations,
        )

    async def run(self, goal: str) -> RunResult:
        """Run a task in this session."""
        import json as _json

        # Merge tools: runtime tools + session extra tools
        tool_gateway = self._runtime._tool_gateway_for_run(self._extra_tools)

        if self._provider_override or self._model_override:
            resolved_provider = self._provider_override or self._runtime._config.default_provider
            resolved_model_id = self._model_override or self._runtime._config.default_model
            if not resolved_model_id:
                p = self._runtime._gateway.get(resolved_provider)
                if p and hasattr(p, "default_model") and isinstance(p.default_model, str):
                    resolved_model_id = p.default_model
                else:
                    raise ValueError(f"No default model for provider '{resolved_provider}'")
            model_config = self._runtime._build_model_config(resolved_provider, resolved_model_id)
        else:
            model_config = self._runtime._resolve_model_config()

        # Convert Pydantic model to JSON schema for the LLM request
        response_format_schema: dict[str, Any] | None = None
        if self._response_format is not None:
            response_format_schema = self._response_format.model_json_schema()

        if self._engine == "conversation":
            from arcana.routing.classifier import RuleBasedClassifier
            from arcana.runtime.conversation import ConversationAgent
            from arcana.sdk import build_content_blocks

            classifier = RuleBasedClassifier() if self._auto_route else None

            # Build kwargs; pass memory_context through to WorkingSetBuilder
            agent_kwargs: dict[str, Any] = {
                "gateway": self._runtime._gateway,
                "model_config": model_config,
                "tool_gateway": tool_gateway,
                "budget_tracker": self.budget,
                "trace_writer": self._runtime._trace_writer,
                "intent_classifier": classifier,
                "auto_route": self._auto_route,
                "max_turns": self._max_turns,
                "trace_include_prompt_snapshots": self._runtime._config.trace_include_prompt_snapshots,
                "trace_include_turn_content": self._runtime._config.trace_include_turn_content,
                "cognitive_primitives": list(self._runtime._config.cognitive_primitives),
                "pin_budget_fraction": self._runtime._config.pin_budget_fraction,
                "tool_calling_hint": self._runtime._config.tool_calling_hint,
                "tool_calling_hints": dict(self._runtime._config.tool_calling_hints),
                "event_emitter": self._runtime._events,
            }
            # Budget pause/resume: only when pause is enabled does the run
            # get a StateManager (checkpoint persistence) and the agent's
            # graceful-pause behavior. The default "raise" path wires
            # nothing new and creates no checkpoint files.
            on_budget_exceeded = getattr(self, "_on_budget_exceeded", None) or getattr(
                # getattr: tests construct Runtime/Session via __new__ with
                # hand-set attributes; default is the historical "raise".
                self._runtime, "_on_budget_exceeded", "raise"
            )
            agent_kwargs["on_budget_exceeded"] = on_budget_exceeded
            if on_budget_exceeded == "pause":
                from arcana.runtime.state_manager import StateManager

                agent_kwargs["state_manager"] = StateManager(
                    trace_writer=self._runtime._trace_writer,
                    checkpoint_dir=self._runtime._config.checkpoint_dir,
                )
            # Resolve system prompt: run(system=) > RuntimeConfig > default
            resolved_system = self._system or self._runtime._config.system_prompt
            if resolved_system:
                agent_kwargs["system_prompt"] = resolved_system
            if self._memory_context:
                agent_kwargs["memory_context"] = self._memory_context
            if response_format_schema is not None:
                agent_kwargs["response_format_schema"] = response_format_schema
            if self._input_handler is not None:
                agent_kwargs["input_handler"] = self._input_handler

            # Build multimodal content blocks when images are provided
            user_content = build_content_blocks(goal, self._images)
            if isinstance(user_content, list):
                agent_kwargs["initial_user_content"] = user_content

            # Create WorkingSetBuilder with strategy from Runtime
            from arcana.context.builder import WorkingSetBuilder
            from arcana.contracts.context import ContextStrategy, TokenBudget

            ctx_system = resolved_system or "You are a helpful assistant. Answer the user's request directly and completely."
            ctx_strategy = getattr(self._runtime, "_context_strategy", None) or ContextStrategy()
            ctx_builder = WorkingSetBuilder(
                identity=ctx_system,
                token_budget=TokenBudget(total_window=128_000),
                goal=None,
                gateway=self._runtime._gateway,
                strategy=ctx_strategy,
                skill_registry=getattr(self._runtime, "_skill_registry", None),
                explicit_skills=self._skill_names,
                max_skills=self._runtime._config.max_skills,
            )
            agent_kwargs["context_builder"] = ctx_builder

            agent = ConversationAgent(**agent_kwargs)
            self.state = await agent.run(goal)

        else:
            # V1: Agent + AdaptivePolicy
            from arcana.contracts.runtime import RuntimeConfig as V1Config
            from arcana.routing.classifier import RuleBasedClassifier
            from arcana.runtime.agent import Agent
            from arcana.runtime.policies.adaptive import AdaptivePolicy
            from arcana.runtime.reducers.default import DefaultReducer

            v1_agent = Agent(
                policy=AdaptivePolicy(),
                reducer=DefaultReducer(),
                gateway=self._runtime._gateway,
                config=V1Config(max_steps=self._max_turns),
                tool_gateway=tool_gateway,
                budget_tracker=self.budget,
                trace_writer=self._runtime._trace_writer,
                intent_classifier=RuleBasedClassifier() if self._auto_route else None,
                auto_route=self._auto_route,
            )
            self.state = await v1_agent.run(goal)

        raw_output = self.state.working_memory.get(
            "answer", self.state.working_memory.get("result", "")
        )
        # Strip completion markers that the LLM may include
        clean_output = raw_output.replace("[DONE]", "").replace("[done]", "").strip() if isinstance(raw_output, str) else raw_output

        # Parse and validate structured output when response_format is set
        parsed_model = None
        if self._response_format is not None:
            # Normalise: if raw_output is already a dict (e.g. provider
            # pre-parsed), skip json.loads; otherwise parse the string.
            if isinstance(clean_output, dict):
                parsed_json = clean_output
            elif isinstance(clean_output, str):
                try:
                    parsed_json = _json.loads(strip_code_fences(clean_output))
                except _json.JSONDecodeError as parse_error:
                    parsed_json = None
                    _first_parse_error: Exception = parse_error
                else:
                    _first_parse_error = None  # type: ignore[assignment]
            else:
                parsed_json = None
                _first_parse_error = TypeError(
                    f"Expected str or dict, got {type(clean_output).__name__}"
                )

            # Validate against response_format (always, whether from
            # json.loads or from a pre-parsed dict).
            if parsed_json is not None:
                try:
                    parsed_model = self._response_format.model_validate(parsed_json)
                    # Backward compat: output holds the validated model too
                    clean_output = parsed_model
                except Exception as validate_error:
                    parsed_json = None
                    _first_parse_error = validate_error

            # If we still don't have a parsed model, try the error callback
            if parsed_model is None:
                if self._on_parse_error is not None:
                    try:
                        if asyncio.iscoroutinefunction(self._on_parse_error):
                            fixed = await self._on_parse_error(
                                clean_output, _first_parse_error,
                            )
                        else:
                            fixed = self._on_parse_error(
                                clean_output, _first_parse_error,
                            )
                        # Ensure callback result is a model, not a raw dict
                        if fixed is not None:
                            if isinstance(fixed, dict):
                                fixed = self._response_format.model_validate(fixed)
                            elif not isinstance(fixed, BaseModel):
                                fixed = self._response_format.model_validate(fixed)
                            return RunResult(
                                output=fixed,
                                parsed=fixed,
                                success=True,
                                status=self.state.status.value,
                                steps=self.state.current_step,
                                tokens_used=self.state.tokens_used,
                                cost_usd=self.state.cost_usd,
                                run_id=self.state.run_id,
                                context_report=self.state.last_context_report,
                            )
                    except Exception:
                        logger.debug("on_parse_error callback failed", exc_info=True)
                return RunResult(
                    output=clean_output,
                    parsed=None,
                    success=False,
                    status=self.state.status.value,
                    steps=self.state.current_step,
                    tokens_used=self.state.tokens_used,
                    cost_usd=self.state.cost_usd,
                    run_id=self.state.run_id,
                    context_report=self.state.last_context_report,
                )

        return RunResult(
            output=clean_output,
            parsed=parsed_model,
            success=self.state.status.value == "completed",
            status=self.state.status.value,
            steps=self.state.current_step,
            tokens_used=self.state.tokens_used,
            cost_usd=self.state.cost_usd,
            run_id=self.state.run_id,
            context_report=self.state.last_context_report,
        )


class RunResult(BaseModel):
    """Result of a runtime run."""

    output: Any = None
    parsed: Any = None
    success: bool = False
    # Final execution status: "completed" | "paused" | "failed". Derived
    # from the agent state; ``success`` stays True iff "completed".
    status: str = "completed"
    steps: int = 0
    tokens_used: int = 0
    cost_usd: float = 0.0
    run_id: str = ""
    context_report: Any = None  # ContextReport | None (Any to avoid circular import)


class ChatResponse(BaseModel):
    """Response from a single chat turn."""

    content: str = ""
    tool_calls_made: int = 0
    tokens_used: int = 0
    cost_usd: float = 0.0
    context_report: Any = None  # ContextReport | None


class _PoolTaggedTraceWriter:
    """Trace-writer wrapper that stamps ``metadata["source_agent"]`` (and any
    additional correlation keys) on every event emitted by a pool-member or
    subagent :class:`ChatSession`.

    Does not introduce a new ``TraceEvent`` field — the pool name and any
    extra correlation keys (e.g. ``bundle_id`` / ``delegated_by_run_id`` for
    the experimental subagent service) live inside the existing ``metadata``
    dict so v0.6.0/v0.7.0 trace readers continue to work unchanged.
    Pre-existing ``metadata`` keys are never overwritten (if an upstream call
    already set a key, we keep it; otherwise we write our own).

    Only :meth:`write` is customised; every other attribute is proxied to
    the wrapped ``TraceWriter``.
    """

    __slots__ = ("_inner", "_source_agent", "_extra_metadata")

    def __init__(
        self,
        inner: Any,
        source_agent: str,
        extra_metadata: dict[str, Any] | None = None,
    ) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_source_agent", source_agent)
        object.__setattr__(self, "_extra_metadata", dict(extra_metadata or {}))

    def write(self, event: Any) -> None:
        # Mutate metadata in place (TraceEvent is a regular pydantic model,
        # not frozen). Keep existing key if caller already tagged it.
        try:
            meta = event.metadata
            if "source_agent" not in meta:
                meta["source_agent"] = self._source_agent
            for key, value in self._extra_metadata.items():
                if key not in meta:
                    meta[key] = value
        except AttributeError:
            # Not a TraceEvent-shaped object; nothing to tag.
            pass
        self._inner.write(event)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class ChatSession:
    """Multi-turn conversational session.

    Unlike Session (single goal -> result), ChatSession maintains conversation
    history across multiple user messages. Each ``send()`` is one conversation
    turn where the agent may use tools before responding.

    The LLM sees the full conversation history (subject to context compression)
    and can use tools across turns. Budget accumulates across the entire chat.
    """

    def __init__(
        self,
        runtime: Runtime,
        *,
        system_prompt: str | None = None,
        max_turns_per_message: int = 10,
        budget: Budget | None = None,
        input_handler: Callable | None = None,  # type: ignore[type-arg]
        max_history: int | None = None,
        _budget_tracker: Any = None,  # Pre-existing BudgetTracker (for pool sharing)
        _provider: str | None = None,  # Provider override (for pool agents)
        _model: str | None = None,  # Model override (for pool agents)
        _tools: list[Any] | None = None,  # Per-session tools (for pool agents)
        _cognitive_primitives: list[str] | None = None,  # Per-session cognitive primitives override
        _pool_agent_name: str | None = None,  # Pool agent name for trace source_agent metadata
        _extra_trace_metadata: dict[str, Any] | None = None,  # Extra correlation keys stamped on trace events
        _permission_policy: Any = None,  # PermissionPolicy | None -- governs per-session tools
        _confirmation_callback: Callable | None = None,  # type: ignore[type-arg]  # Approval handler for ASK/write tools
    ) -> None:
        self._runtime = runtime
        self._system_prompt = system_prompt or "You are a helpful assistant."
        self._max_turns = max_turns_per_message
        self._budget_config = budget or runtime._budget_policy
        self._input_handler = input_handler
        self._max_history: int | None = max_history  # None = unlimited (backward compat)
        self._session_id = str(uuid4())
        self._provider_override = _provider
        self._model_override = _model
        self._per_session_tools = _tools
        # None → inherit from runtime._config.cognitive_primitives
        # []   → explicit opt-out
        # [...] → explicit opt-in list (overrides runtime default)
        self._cognitive_primitives_override = _cognitive_primitives
        # Pool membership (None for non-pool sessions)
        self._pool_agent_name = _pool_agent_name
        # Extra trace correlation metadata (empty for plain sessions; the
        # experimental subagent service stamps bundle_id / delegated_by_run_id)
        self._extra_trace_metadata = dict(_extra_trace_metadata or {})
        # run_id of the most recent send()/stream(); internal only -- read by
        # the experimental subagent service for delegation/trace correlation.
        self._last_run_id = ""
        # Optional per-session permission policy + approval handler, applied to
        # the per-session tool gateway (used by the experimental subagent
        # service to narrow a subagent's authority and gate high-authority
        # tools behind approval). None = no policy / legacy behavior.
        self._permission_policy = _permission_policy
        self._confirmation_callback = _confirmation_callback

        # Persistent state across send() calls
        from arcana.contracts.llm import Message, MessageRole

        self._messages: list[Message] = [
            Message(role=MessageRole.SYSTEM, content=self._system_prompt),
        ]

        # Shared budget tracker for the entire chat session
        if _budget_tracker is not None:
            self._budget_tracker = _budget_tracker
        else:
            from arcana.gateway.budget import BudgetTracker

            self._budget_tracker = BudgetTracker(
                max_cost_usd=self._budget_config.max_cost_usd,
                max_tokens=self._budget_config.max_tokens,
                max_time_ms=self._budget_config.max_time_ms,
                max_iterations=self._budget_config.max_iterations,
            )

        self._total_tokens = 0
        self._total_cost_usd = 0.0
        self._turn_count = 0

    def _trim_history(self) -> None:
        """Trim message history to max_history non-system messages.

        System messages are always preserved. When ``max_history`` is ``None``
        (default), no trimming occurs.
        """
        if self._max_history is None:
            return
        from arcana.contracts.llm import MessageRole

        system_msgs = [m for m in self._messages if m.role == MessageRole.SYSTEM]
        non_system = [m for m in self._messages if m.role != MessageRole.SYSTEM]
        if len(non_system) <= self._max_history:
            return
        if self._max_history == 0:
            self._messages = system_msgs
        else:
            self._messages = system_msgs + non_system[-self._max_history:]

    async def send(
        self,
        message: str,
        *,
        images: list[str] | None = None,
    ) -> ChatResponse:
        """Send a message and get the agent's response.

        Delegates to ``ConversationAgent`` for the full turn loop, gaining
        all V2 features: ask_user, lazy tools, diagnostics, fidelity
        compression, thinking assessment, and rich
        streaming events.

        Args:
            message: The user's message text.
            images: Optional list of image inputs (URLs, file paths, or
                data URIs) to include with this message.

        Returns:
            ChatResponse with the agent's reply and usage metrics.
        """
        from arcana.contracts.llm import Message, MessageRole
        from arcana.contracts.streaming import StreamEventType

        # 1. Append user message to persistent history
        if images:
            from arcana.sdk import build_content_blocks

            content_blocks = build_content_blocks(message, images)
            user_message = Message(role=MessageRole.USER, content=content_blocks)
        else:
            user_message = Message(role=MessageRole.USER, content=message)
        self._messages.append(user_message)
        self._turn_count += 1

        # Run-level observer hooks for the chat path. Keyed by session_id
        # (the stable conversation handle); per-turn run_ids ride on the
        # turn_start/turn_end events. Emission is fail-open via _EventBus.
        events = self._runtime._events
        await events.emit("run_start", run_id=self._session_id, goal=message)

        try:
            # 2. Build ConversationAgent for this send()
            agent = self._build_agent(message)

            # 3. Run agent (consume all stream events)
            tool_calls_made = 0
            async for event in agent.astream(message):
                if event.event_type == StreamEventType.TOOL_END:
                    tool_calls_made += 1

            # 4. Extract results from agent state
            state = agent._state
            turn_tokens = state.tokens_used if state else 0
            turn_cost = state.cost_usd if state else 0.0
            answer = state.working_memory.get("answer", "") if state else ""
            self._last_run_id = state.run_id if state else ""

            # 5. Update persistent state from agent's final messages
            self._messages = agent.final_messages

            # ConversationAgent does not append the final answer to messages
            # when the turn is assessed as "completed" (it stores it in
            # working_memory instead). For multi-turn chat we need the
            # assistant reply in the history so the next send() sees it.
            if answer:
                from arcana.contracts.llm import Message, MessageRole

                last_is_assistant = (
                    self._messages
                    and self._messages[-1].role == MessageRole.ASSISTANT
                )
                if not last_is_assistant:
                    self._messages.append(
                        Message(role=MessageRole.ASSISTANT, content=answer)
                    )

            self._total_tokens += turn_tokens
            self._total_cost_usd += turn_cost

            # 6. Trim history
            self._trim_history()

            # 7. Build response
            context_report = state.last_context_report if state else None

            response = ChatResponse(
                content=answer,
                tool_calls_made=tool_calls_made,
                tokens_used=turn_tokens,
                cost_usd=turn_cost,
                context_report=context_report,
            )
        except Exception as exc:
            # Roll back the user message appended in step 1. The agent works
            # on a copy of the history, so on failure the only mutation to
            # persistent history is that message -- leaving it would dangle
            # a user turn with no assistant reply and duplicate it on retry.
            if self._messages and self._messages[-1] is user_message:
                self._messages.pop()
            await events.emit("error", run_id=self._session_id, error=exc)
            raise

        await events.emit(
            "run_end",
            run_id=self._session_id,
            result=response,
            stats=RunEndStats(
                total_turns=state.current_step if state else 0,
                total_tokens=turn_tokens,
                total_cost_usd=turn_cost,
            ),
        )
        return response

    async def stream(self, message: str) -> AsyncGenerator[StreamEvent, None]:
        """Stream version of send(). Yields events including the response.

        Delegates to ``ConversationAgent`` for the full turn loop, gaining
        all V2 features. Yields ``StreamEvent`` objects for LLM chunks,
        tool results, and the final response. After this generator is
        exhausted the message history is updated just like ``send()``.
        """
        from arcana.contracts.llm import Message, MessageRole

        # 1. Append user message to persistent history
        user_message = Message(role=MessageRole.USER, content=message)
        self._messages.append(user_message)
        self._turn_count += 1

        # 2. Build ConversationAgent for this send
        agent = self._build_agent(message)

        # 3. Stream events from agent. Same rollback as send(): the agent
        # works on a copy of the history, so an abort mid-stream — error,
        # cancellation, or the consumer closing the generator before
        # completion — leaves exactly one mutation, the appended user
        # message. Roll it back so it cannot dangle unanswered.
        try:
            async for event in agent.astream(message):
                yield event
        except (GeneratorExit, asyncio.CancelledError):
            # Abandonment, not an error: no full reply was delivered. Roll
            # back and re-raise (GeneratorExit must propagate for generator
            # cleanup); no error event for these.
            if self._messages and self._messages[-1] is user_message:
                self._messages.pop()
            raise
        except Exception as exc:
            if self._messages and self._messages[-1] is user_message:
                self._messages.pop()
            await self._runtime._events.emit(
                "error", run_id=self._session_id, error=exc
            )
            raise

        # 4. Update persistent state
        state = agent._state
        turn_tokens = state.tokens_used if state else 0
        turn_cost = state.cost_usd if state else 0.0
        self._last_run_id = state.run_id if state else ""

        self._messages = agent.final_messages

        # Ensure final assistant answer is in message history (see send())
        answer = state.working_memory.get("answer", "") if state else ""
        if answer:
            from arcana.contracts.llm import Message, MessageRole

            last_is_assistant = (
                self._messages
                and self._messages[-1].role == MessageRole.ASSISTANT
            )
            if not last_is_assistant:
                self._messages.append(
                    Message(role=MessageRole.ASSISTANT, content=answer)
                )

        self._total_tokens += turn_tokens
        self._total_cost_usd += turn_cost

        # 5. Trim history
        self._trim_history()

    # ------------------------------------------------------------------
    # Agent builder
    # ------------------------------------------------------------------

    def _build_agent(self, goal: str) -> Any:
        """Build a ConversationAgent for a single send/stream call."""
        from arcana.context.builder import WorkingSetBuilder
        from arcana.contracts.context import ContextStrategy, TokenBudget
        from arcana.runtime.conversation import ConversationAgent

        # Resolve model config: per-session override > runtime default
        if self._provider_override or self._model_override:
            resolved_provider = self._provider_override or self._runtime._config.default_provider

            # If provider was overridden but model wasn't, query the new provider's default
            resolved_model: str | None
            if self._provider_override and not self._model_override:
                p = self._runtime._gateway.get(self._provider_override)
                if p and hasattr(p, "default_model") and isinstance(p.default_model, str):
                    resolved_model = p.default_model
                else:
                    raise ValueError(f"No default model for provider '{self._provider_override}'")
            else:
                resolved_model = self._model_override or self._runtime._config.default_model

            if not resolved_model:
                p = self._runtime._gateway.get(resolved_provider)
                if p and hasattr(p, "default_model") and isinstance(p.default_model, str):
                    resolved_model = p.default_model
                else:
                    raise ValueError(f"No default model for provider '{resolved_provider}'")
            model_config = self._runtime._build_model_config(resolved_provider, resolved_model)
        else:
            model_config = self._runtime._resolve_model_config()

        # Resolve context window from provider
        context_window = 128_000
        provider = self._runtime._gateway.get(model_config.provider)
        if provider and hasattr(provider, "profile") and provider.profile:
            context_window = getattr(
                provider.profile, "context_window", context_window,
            )

        context_builder = WorkingSetBuilder(
            identity=self._system_prompt,
            token_budget=TokenBudget(total_window=context_window),
            goal=goal,
            gateway=self._runtime._gateway,
            strategy=(
                getattr(self._runtime, "_context_strategy", None)
                or ContextStrategy()
            ),
            skill_registry=getattr(self._runtime, "_skill_registry", None),
            max_skills=self._runtime._config.max_skills,
        )

        # For pool / subagent sessions, wrap the shared TraceWriter so every
        # emitted event gets stamped with metadata["source_agent"] =
        # <pool_name> plus any extra correlation keys (bundle_id /
        # delegated_by_run_id for the experimental subagent service). The
        # wrapper is duck-typed to TraceWriter; widen the annotation so mypy
        # accepts both the bare writer and the wrapped variant.
        trace_writer: Any = self._runtime._trace_writer
        if (
            self._pool_agent_name or self._extra_trace_metadata
        ) and trace_writer is not None:
            trace_writer = _PoolTaggedTraceWriter(
                trace_writer,
                self._pool_agent_name or "",
                extra_metadata=self._extra_trace_metadata,
            )

        agent_kwargs: dict[str, Any] = {
            "gateway": self._runtime._gateway,
            "model_config": model_config,
            "budget_tracker": self._budget_tracker,
            "trace_writer": trace_writer,
            "max_turns": self._max_turns,
            "system_prompt": self._system_prompt,
            "context_builder": context_builder,
            "initial_messages": list(self._messages),  # Copy
            "input_handler": self._input_handler,
            "trace_include_prompt_snapshots": self._runtime._config.trace_include_prompt_snapshots,
            "trace_include_turn_content": self._runtime._config.trace_include_turn_content,
            "cognitive_primitives": list(self._resolve_cognitive_primitives()),
            "pin_budget_fraction": self._runtime._config.pin_budget_fraction,
            "tool_calling_hint": self._runtime._config.tool_calling_hint,
            "tool_calling_hints": dict(self._runtime._config.tool_calling_hints),
            "event_emitter": self._runtime._events,
        }

        # Tool gateway: per-session tools override > runtime tools
        tool_gw = self._resolve_tool_gateway()
        if tool_gw:
            agent_kwargs["tool_gateway"] = tool_gw

        return ConversationAgent(**agent_kwargs)

    def _resolve_cognitive_primitives(self) -> list[str]:
        """Resolve the effective cognitive_primitives list for this session.

        Per-session override takes priority over the runtime default. An
        explicit empty list (``[]``) opts this session out even when the
        runtime default enables primitives.
        """
        if self._cognitive_primitives_override is not None:
            return list(self._cognitive_primitives_override)
        return list(self._runtime._config.cognitive_primitives)

    def _resolve_tool_gateway(self) -> Any:
        """Resolve the tool gateway for this session.

        Per-session tools (from pool.add) take priority; if none, falls
        back to the runtime's shared tool gateway. When a per-session
        permission policy or confirmation handler is set (subagent service),
        they are applied to the per-session gateway so the session's tool
        calls are governed and high-authority tools gate behind approval.
        """
        if self._per_session_tools is not None:
            from arcana.sdk import _FunctionToolProvider
            from arcana.tool_gateway.gateway import ToolGateway
            from arcana.tool_gateway.registry import ToolRegistry

            registry = ToolRegistry()
            for func in self._per_session_tools:
                if hasattr(func, "_fn"):
                    func = func._fn
                spec = getattr(func, "_arcana_tool_spec", None)
                if spec is None:
                    continue
                registry.register(_FunctionToolProvider(spec=spec, func=func))
            return ToolGateway(
                registry=registry,
                trace_writer=self._runtime._trace_writer,
                guardrails=list(self._runtime._tool_guardrails),
                permission_policy=self._permission_policy,
                confirmation_callback=self._confirmation_callback,
            )
        return self._runtime._tool_gateway

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def total_cost_usd(self) -> float:
        """Total cost across all send() calls in this session."""
        return self._total_cost_usd

    @property
    def total_tokens(self) -> int:
        """Total tokens used across all send() calls in this session."""
        return self._total_tokens

    @property
    def message_count(self) -> int:
        """Number of messages in the conversation (including system prompt)."""
        return len(self._messages)

    @property
    def history(self) -> list[dict[str, str]]:
        """Return conversation history as a list of role/content dicts.

        Only includes user and assistant messages (excludes system, tool).
        """
        result = []
        for msg in self._messages:
            role = msg.role if isinstance(msg.role, str) else msg.role.value
            if role in ("user", "assistant"):
                content = msg.content if isinstance(msg.content, str) else ""
                result.append({"role": role, "content": content})
        return result

    @property
    def session_id(self) -> str:
        """Unique identifier for this chat session."""
        return self._session_id

    @property
    def turn_count(self) -> int:
        """Number of completed send() turns in this session.

        Incremented at the start of each ``send()``; not affected by
        ``seed_history()`` (the seed is pre-existing history, not a
        turn this session executed).
        """
        return self._turn_count

    @property
    def max_history(self) -> int | None:
        """Configured non-system message retention limit, or ``None`` if unlimited.

        Mirrors the constructor's ``max_history`` argument. ``None`` (default)
        retains unlimited history; an integer caps non-system messages and
        triggers trimming inside ``send()``.
        """
        return self._max_history

    def seed_history(
        self,
        messages: list[Message] | list[dict[str, Any]],
    ) -> None:
        """Inject prior conversation messages into this session's history.

        Restores a chat session from external storage — e.g. cold-start a
        chatbot with a user's previous conversation. Seeded messages are
        appended after the session's system prompt and before any future
        ``send()`` content. Calling twice extends.

        Accepts ``Message`` instances (canonical) or dict entries of the
        form ``{"role": <str>, "content": <str>}`` for convenience. Roles
        ``user``, ``assistant``, ``tool`` are accepted and seeded;
        ``system`` entries in the seed are skipped — the session's system
        prompt is owned by the constructor (``system_prompt=...``).

        Args:
            messages: Prior conversation history. Each entry must be a
                ``Message`` or a dict with non-empty ``role`` and
                ``content``.

        Raises:
            ValueError: If an entry has an unknown role, an unsupported
                type, or empty content.

        Notes:
            - Idempotent only by user discipline — calling twice extends.
            - Does not increment ``turn_count`` (those count turns this
              session executed, not pre-existing history).
            - Mid-stream seeding (after ``send()`` has been called) is
              allowed but may collide with active compression state.
              The user owns that timing call.
            - Emits an ``EventType.HISTORY_SEEDED`` trace event with
              seed message count, role counts, and a content digest.
        """
        from arcana.contracts.llm import Message, MessageRole

        if not messages:
            return

        appended: list[Message] = []
        role_counts: dict[str, int] = {}
        skipped_system = 0

        for entry in messages:
            if isinstance(entry, Message):
                msg = entry
            elif isinstance(entry, dict):
                role_value = entry.get("role")
                content = entry.get("content")
                if not role_value:
                    raise ValueError(
                        f"seed_history: dict entry missing 'role'; got {entry!r}"
                    )
                if content is None or content == "":
                    raise ValueError(
                        f"seed_history: dict entry has empty 'content'; got {entry!r}"
                    )
                try:
                    role = MessageRole(role_value)
                except ValueError as exc:
                    raise ValueError(
                        f"seed_history: unknown role {role_value!r}; "
                        f"valid: user / assistant / system / tool"
                    ) from exc
                msg = Message(role=role, content=content)
            else:
                raise ValueError(
                    f"seed_history: entries must be Message or dict; "
                    f"got {type(entry).__name__}"
                )

            if msg.role == MessageRole.SYSTEM:
                skipped_system += 1
                continue

            role_str = msg.role.value if hasattr(msg.role, "value") else str(msg.role)
            role_counts[role_str] = role_counts.get(role_str, 0) + 1
            appended.append(msg)

        if not appended:
            return

        self._messages.extend(appended)
        self._trim_history()

        if self._runtime._trace_writer is not None:
            from arcana.contracts.trace import EventType, TraceEvent
            from arcana.utils.hashing import canonical_hash

            digest_payload = [
                {
                    "role": (
                        m.role.value if hasattr(m.role, "value") else str(m.role)
                    ),
                    "content": (
                        m.content
                        if isinstance(m.content, str)
                        else "<content_blocks>"
                    ),
                }
                for m in appended
            ]
            self._runtime._trace_writer.write(
                TraceEvent(
                    run_id=self._session_id,
                    event_type=EventType.HISTORY_SEEDED,
                    metadata={
                        "seed_count": len(appended),
                        "role_counts": role_counts,
                        "skipped_system": skipped_system,
                        "content_digest": canonical_hash(digest_payload),
                        "message_count_after": len(self._messages),
                    },
                )
            )
