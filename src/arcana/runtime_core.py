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

if TYPE_CHECKING:
    from arcana.graph.nodes.llm_node import LLMNode
    from arcana.graph.nodes.tool_node import ToolNode
    from arcana.graph.state_graph import StateGraph
    from arcana.multi_agent.agent_pool import AgentPool

from pydantic import BaseModel

from arcana._config import _UNSET
from arcana._config import AgentConfig as AgentConfig
from arcana._config import BatchResult as BatchResult
from arcana._config import Budget as Budget
from arcana._config import ChainResult as ChainResult
from arcana._config import ChainStep as ChainStep
from arcana._config import RuntimeConfig as RuntimeConfig
from arcana.contracts.guardrail import GuardrailEntry
from arcana.contracts.lifecycle import RunEndStats
from arcana.contracts.llm import ModelConfig
from arcana.contracts.mcp import MCPServerConfig
from arcana.contracts.state import ExecutionStatus
from arcana.contracts.streaming import StreamEvent
from arcana.utils.text import strip_code_fences as strip_code_fences

logger = logging.getLogger(__name__)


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
        providers: dict[str, str | dict[str, Any]] | None = None,  # {"deepseek": "sk-xxx"} or {"kimi": {"api_key": "...", "base_url": "...", "model": "...", "temperature": 1.0, "max_retries": 0}}
        tools: list[Callable] | None = None,  # type: ignore[type-arg]
        guardrails: list[Callable | GuardrailEntry] | None = None,  # type: ignore[type-arg]
        confirmation_handler: Callable[..., Any] | None = None,
        permission_policy: Any = None,  # PermissionPolicy | None
        mcp_servers: list[MCPServerConfig] | None = None,
        budget: Budget | None = None,
        trace: bool = False,
        memory: bool = False,
        memory_budget_tokens: int = 800,
        config: RuntimeConfig | None = None,
        namespace: str | None = None,
        context_strategy: Any = None,  # ContextStrategy | str | None
        on_budget_exceeded: Literal["raise", "pause"] = "raise",
        storage: Any = None,  # StorageBackend | None
    ) -> None:
        if on_budget_exceeded not in ("raise", "pause"):
            raise ValueError(
                f"on_budget_exceeded must be 'raise' or 'pause', got {on_budget_exceeded!r}"
            )
        self._on_budget_exceeded = on_budget_exceeded
        self._storage = storage
        self._config = config or RuntimeConfig()
        self._budget_policy = budget or Budget()
        self._namespace = namespace
        self._tool_guardrails = list(guardrails or [])
        self._confirmation_handler = confirmation_handler
        self._permission_policy = permission_policy

        # Parse context strategy
        from arcana.contracts.context import ContextStrategy

        if isinstance(context_strategy, str):
            self._context_strategy = ContextStrategy(mode=context_strategy)
        elif isinstance(context_strategy, ContextStrategy):
            self._context_strategy = context_strategy
        else:
            self._context_strategy = ContextStrategy()  # default adaptive

        # Setup trace (long-lived) -- BEFORE providers and tools so both LLM
        # providers (LLM_CALL events) and the shared tool gateway (TOOL_CALL
        # events + permission / guardrail audit metadata) receive the writer.
        self._trace_writer = None
        if trace:
            from arcana.trace.writer import TraceWriter

            self._trace_writer = TraceWriter(
                trace_dir=self._config.trace_dir,
                namespace=self._namespace,
            )

        # Setup providers (long-lived)
        self._gateway = self._setup_providers(providers or {})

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
        confirmation_handler: Callable[..., Any] | None = None,
        system: str | None = None,
        context: dict[str, Any] | str | None = None,
        provider: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        on_parse_error: Callable | None = None,  # type: ignore[type-arg]
        on_budget_exceeded: Literal["raise", "pause"] | None = None,
        max_context_tokens: Any = _UNSET,
    ) -> RunResult:
        """
        Run a task to completion.

        Args:
            goal: What to accomplish
            engine: "conversation" (V2, default) or "adaptive" (deprecated V1,
                scheduled for removal in v2.0.0)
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
            confirmation_handler=confirmation_handler,
            system=system,
            provider=provider,
            model=model,
            temperature=temperature,
            on_parse_error=on_parse_error,
            on_budget_exceeded=on_budget_exceeded,
            max_context_tokens=max_context_tokens,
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
        conversation, model/provider/system/response_format config, and the
        usage already spent, and continues the turn loop under the same
        ``run_id``. The new tracker's limits are seeded as ``used + additional``
        so prior spending counts against the total.

        Note:
            Per-call ``run(tools=...)`` extra tools and per-call
            ``run(max_turns=...)`` overrides are not persisted in checkpoints.
            Register shared tools on ``Runtime(tools=...)`` and control resumed
            turn limits via ``RuntimeConfig(max_turns=...)`` or
            ``additional_budget.max_iterations``.

        Args:
            run_id: The paused run's ID (``RunResult.run_id``).
            additional_budget: Extra budget granted on top of what the run
                already spent.

        Returns:
            RunResult for the continued run (``status`` may be "completed",
            "paused" again, or "failed").

        Raises:
            ValueError: No checkpoint for ``run_id``, the run is not in
                "paused" status, or the checkpoint's original provider is not
                registered on this ``Runtime``.
            HashVerificationError: The checkpoint failed integrity
                verification (tampered or corrupted).
        """
        from arcana._agent_factory import (
            CheckpointOptions,
            RunOptions,
            assemble_agent_for_runtime,
        )
        from arcana.gateway.budget import BudgetTracker
        from arcana.runtime.state_manager import StateManager

        # Auto-connect MCP on resume (same as run()/stream()) so MCP tools
        # bound before pause or crash are available on a fresh Runtime.
        if self._mcp_configs and not self._mcp_client:
            await self.connect_mcp()

        state_manager = StateManager(
            trace_writer=self._trace_writer,
            checkpoint_dir=self._config.checkpoint_dir,
            storage=getattr(self, "_storage", None),
        )
        snapshot = await state_manager.load_snapshot(run_id)
        if snapshot is None:
            raise ValueError(f"No checkpoint found for run '{run_id}'.")
        state_manager.verify_snapshot(snapshot)  # raises HashVerificationError
        saved = snapshot.state
        if saved.status != ExecutionStatus.PAUSED:
            raise ValueError(
                f"Run '{run_id}' is not paused (status: {saved.status.value!r}); "
                "only paused runs can be resumed."
            )

        # Seed the new tracker: prior usage counts, limits are used + additional.
        tracker = BudgetTracker(
            max_cost_usd=(
                saved.cost_usd + additional_budget.max_cost_usd
                if additional_budget.max_cost_usd is not None
                else None
            ),
            max_tokens=(
                saved.tokens_used + additional_budget.max_tokens
                if additional_budget.max_tokens is not None
                else None
            ),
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

        saved_cfg = saved.working_memory.get("_arcana_run_config")
        if not isinstance(saved_cfg, dict):
            saved_cfg = {}

        # Restore per-run model/provider/system/response_format config captured at pause.
        saved_provider = saved_cfg.get("provider")
        saved_model = saved_cfg.get("model_id")
        if isinstance(saved_provider, str) and saved_provider:
            if self._gateway.get(saved_provider) is None:
                registered = self._gateway.list_providers()
                raise ValueError(
                    f"Cannot resume run '{run_id}': checkpoint requires provider "
                    f"'{saved_provider}' (model '{saved_model or 'default'}'), which is "
                    f"not registered on this Runtime (registered: {registered}). "
                    f"Register '{saved_provider}' before calling resume()."
                )
            if isinstance(saved_model, str) and saved_model:
                resumed_model_config = self._build_model_config(saved_provider, saved_model)
            else:
                resumed_model_config = self._resolve_model_config().model_copy(
                    update={"provider": saved_provider}
                )
        else:
            resumed_model_config = self._resolve_model_config()
            if isinstance(saved_model, str) and saved_model:
                resumed_model_config = resumed_model_config.model_copy(
                    update={"model_id": saved_model}
                )

        cfg_overrides: dict[str, Any] = {}
        if isinstance(saved_cfg.get("temperature"), (int, float)):
            cfg_overrides["temperature"] = float(saved_cfg["temperature"])
        if isinstance(saved_cfg.get("max_tokens"), int) and saved_cfg["max_tokens"] > 0:
            cfg_overrides["max_tokens"] = saved_cfg["max_tokens"]
        if isinstance(saved_cfg.get("timeout_ms"), int) and saved_cfg["timeout_ms"] > 0:
            cfg_overrides["timeout_ms"] = saved_cfg["timeout_ms"]
        if cfg_overrides:
            resumed_model_config = resumed_model_config.model_copy(update=cfg_overrides)

        saved_system = saved_cfg.get("system_prompt")
        ctx_system = (
            saved_system
            if isinstance(saved_system, str) and saved_system
            else None
        )
        saved_response_schema = saved_cfg.get("response_format_schema")
        if not isinstance(saved_response_schema, dict):
            saved_response_schema = None

        saved_skills_raw = saved_cfg.get("skills")
        saved_skills = (
            [s for s in saved_skills_raw if isinstance(s, str)]
            if isinstance(saved_skills_raw, list)
            else None
        )
        saved_auto_route = saved_cfg.get("auto_route")
        effective_auto_route = (
            saved_auto_route if isinstance(saved_auto_route, bool) else True
        )
        saved_max_turns = saved_cfg.get("max_turns")
        base_max_turns = (
            saved_max_turns
            if isinstance(saved_max_turns, int) and saved_max_turns > 0
            else self._config.max_turns
        )
        effective_max_turns = base_max_turns
        if additional_budget.max_iterations is not None:
            effective_max_turns = max(
                effective_max_turns,
                saved.current_step + additional_budget.max_iterations,
            )

        resumed_tool_gateway = self._tool_gateway_for_run(None)
        saved_tools_raw = saved_cfg.get("tools")
        if isinstance(saved_tools_raw, list) and saved_tools_raw:
            available_tools = (
                set(resumed_tool_gateway.registry.list_tools())
                if resumed_tool_gateway is not None
                else set()
            )
            missing_tools = sorted(
                t
                for t in saved_tools_raw
                if isinstance(t, str) and t not in available_tools
            )
            if missing_tools:
                import warnings as _warnings

                msg = (
                    f"Resuming run '{run_id}' without tool(s) that were bound before "
                    f"pause: {missing_tools}. Register them on Runtime(tools=...) "
                    "if the resumed run still needs them."
                )
                logger.warning(msg)
                _warnings.warn(msg, UserWarning, stacklevel=2)

        saved_max_ctx: Any = (
            saved_cfg["max_context_tokens"]
            if "max_context_tokens" in saved_cfg
            else _UNSET
        )

        agent = assemble_agent_for_runtime(
            self,
            model_config=resumed_model_config,
            tool_gateway=resumed_tool_gateway,
            budget_tracker=tracker,
            checkpoint_options=CheckpointOptions(state_manager=state_manager),
            run_options=RunOptions(
                max_turns=effective_max_turns,
                system_prompt=ctx_system,
                auto_route=effective_auto_route,
                response_format_schema=saved_response_schema,
                on_budget_exceeded="pause",
                explicit_skills=saved_skills,
                max_context_tokens=saved_max_ctx,
            ),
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
        budget: Budget | None = None,
        tools: list[Callable] | None = None,  # type: ignore[type-arg]
        skills: list[str] | None = None,
        input_handler: Callable | None = None,  # type: ignore[type-arg]
        confirmation_handler: Callable[..., Any] | None = None,
        system: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        auto_route: bool = True,
        response_format: type[BaseModel] | None = None,
        on_parse_error: Callable | None = None,  # type: ignore[type-arg]
        on_budget_exceeded: Literal["raise", "pause"] | None = None,
        max_context_tokens: Any = _UNSET,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Stream agent execution events.

        Usage::

            async for event in runtime.stream("Analyze this"):
                print(event.event_type, event.content)

        Only the ``conversation`` engine supports streaming. Mirrors ``run()``
        semantics for ``on_budget_exceeded="pause"`` (emits ``RUN_COMPLETE``
        with ``status="paused"`` and a resumable ``run_id``) and final-answer
        ``response_format`` validation (``RUN_COMPLETE.content`` is validated
        JSON and ``metadata["structured_output"]`` holds the parsed dict).
        """
        if engine != "conversation":
            raise ValueError("Streaming only supported with engine='conversation'")

        if on_budget_exceeded is not None and on_budget_exceeded not in ("raise", "pause"):
            raise ValueError(
                f"on_budget_exceeded must be 'raise' or 'pause', got {on_budget_exceeded!r}"
            )
        effective_on_budget = on_budget_exceeded or self._on_budget_exceeded

        # Auto-connect MCP on first stream
        if self._mcp_configs and not self._mcp_client:
            await self.connect_mcp()

        # Memory: retrieve relevant facts (same path as run())
        memory_context = ""
        if self._memory_store and self._memory_store.fact_count > 0:
            memory_context = self._memory_store.retrieve(goal)

        from arcana._agent_factory import (
            CheckpointOptions,
            RunOptions,
            assemble_agent_for_runtime,
        )
        from arcana.contracts.streaming import StreamEventType
        from arcana.routing.classifier import RuleBasedClassifier

        if provider or model or temperature is not None:
            resolved_provider = provider or self._config.default_provider
            resolved_model = model or self._config.default_model
            if not resolved_model:
                p = self._gateway.get(resolved_provider)
                if p and hasattr(p, "default_model") and isinstance(p.default_model, str):
                    resolved_model = p.default_model
                else:
                    raise ValueError(f"No default model for provider '{resolved_provider}'")
            model_config = self._build_model_config(
                resolved_provider, resolved_model, temperature=temperature
            )
        else:
            model_config = self._resolve_model_config()
        classifier = RuleBasedClassifier() if auto_route else None

        if budget is not None:
            from arcana.gateway.budget import BudgetTracker

            budget_tracker = BudgetTracker(
                max_cost_usd=budget.max_cost_usd,
                max_tokens=budget.max_tokens,
                max_time_ms=budget.max_time_ms,
                max_iterations=budget.max_iterations,
            )
        else:
            budget_tracker = self._create_budget_tracker()

        state_manager: Any = None
        if effective_on_budget == "pause":
            from arcana.runtime.state_manager import StateManager

            state_manager = StateManager(
                trace_writer=self._trace_writer,
                checkpoint_dir=self._config.checkpoint_dir,
                storage=getattr(self, "_storage", None),
            )

        response_format_schema: dict[str, Any] | None = (
            response_format.model_json_schema() if response_format is not None else None
        )
        tool_gateway = self._tool_gateway_for_run(
            tools, confirmation_handler=confirmation_handler
        )

        agent = assemble_agent_for_runtime(
            self,
            model_config=model_config,
            tool_gateway=tool_gateway,
            budget_tracker=budget_tracker,
            checkpoint_options=CheckpointOptions(state_manager=state_manager),
            run_options=RunOptions(
                max_turns=max_turns or self._config.max_turns,
                system_prompt=system,
                auto_route=auto_route,
                intent_classifier=classifier,
                response_format_schema=response_format_schema,
                on_budget_exceeded=effective_on_budget,
                memory_context=memory_context or None,
                input_handler=input_handler,
                explicit_skills=skills,
                max_context_tokens=max_context_tokens,
            ),
        )

        try:
            async for event in agent.astream(goal):
                if (
                    event.event_type == StreamEventType.RUN_COMPLETE
                    and response_format is not None
                    and event.status == "completed"
                ):
                    event = await self._validate_stream_structured_output(
                        event,
                        response_format=response_format,
                        on_parse_error=on_parse_error,
                    )
                yield event
        finally:
            state = getattr(agent, "_state", None)
            if state is not None:
                async with self._totals_lock:
                    self._total_tokens_used += state.tokens_used
                    self._total_cost_usd += state.cost_usd

    @staticmethod
    async def _validate_stream_structured_output(
        event: StreamEvent,
        *,
        response_format: type[BaseModel],
        on_parse_error: Callable | None = None,  # type: ignore[type-arg]
    ) -> StreamEvent:
        """Validate ``RUN_COMPLETE.content`` against ``response_format`` (mirrors Session.run)."""
        import json as _json

        from pydantic import ValidationError as _ValidationError

        raw = event.content or ""
        clean = raw.replace("[DONE]", "").replace("[done]", "").strip()
        parsed_model: BaseModel | None = None
        parse_err: Exception | None = None

        try:
            parsed_json = _json.loads(strip_code_fences(clean))
            parsed_model = response_format.model_validate(parsed_json)
        except (_json.JSONDecodeError, _ValidationError, TypeError) as exc:
            parse_err = exc

        if parsed_model is None and on_parse_error is not None and parse_err is not None:
            try:
                recovered = on_parse_error(clean, parse_err)
                if asyncio.iscoroutine(recovered):
                    recovered = await recovered
                if isinstance(recovered, response_format):
                    parsed_model = recovered
                elif isinstance(recovered, dict):
                    parsed_model = response_format.model_validate(recovered)
            except Exception as cb_exc:
                parse_err = cb_exc

        if parsed_model is not None:
            return event.model_copy(
                update={
                    "content": parsed_model.model_dump_json(),
                    "metadata": {
                        **event.metadata,
                        "structured_output": parsed_model.model_dump(mode="json"),
                    },
                }
            )

        return event.model_copy(
            update={
                "status": "failed",
                "error": str(parse_err) if parse_err is not None else "Structured output validation failed",
            }
        )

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
                permission_policy=self._permission_policy,
                confirmation_callback=self._confirmation_handler,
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
        mcp_client = getattr(self, "_mcp_client", None)
        if mcp_client is not None:
            await mcp_client.disconnect_all()
            self._mcp_client = None

        # Close tool gateway (releases execution backend resources)
        tool_gateway = getattr(self, "_tool_gateway", None)
        if tool_gateway is not None:
            await tool_gateway.close()

        # Close provider HTTP clients to release connection pools
        gateway = getattr(self, "_gateway", None)
        if gateway is not None:
            await gateway.close()

        # NOTE: Do NOT close self._storage here — storage is passed in by the
        # caller (`Runtime(storage=...)`), who owns its lifecycle (and may share
        # it across multiple Runtime instances or inspect checkpoints after close).

    @asynccontextmanager
    async def session(
        self,
        *,
        engine: str = "conversation",
        max_turns: int | None = None,
        budget: Budget | None = None,
        tools: list[Callable] | None = None,  # type: ignore[type-arg]
        system: str | None = None,
        temperature: float | None = None,
        confirmation_handler: Callable[..., Any] | None = None,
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
            temperature=temperature,
            confirmation_handler=confirmation_handler,
        )
        try:
            yield s
        finally:
            pass  # Session cleanup if needed

    def _warn_if_chat_pause_unsupported(self) -> None:
        """Warn once when chat() is opened on a Runtime configured with pause mode."""
        if self._on_budget_exceeded == "pause" and not getattr(
            self, "_warned_chat_pause", False
        ):
            import warnings as _warnings

            self._warned_chat_pause = True
            _warnings.warn(
                "Runtime(on_budget_exceeded='pause') is not yet supported by "
                "ChatSession; budget exhaustion in chat() will raise "
                "BudgetExceededError. Use Runtime.run() or Runtime.stream() "
                "for pause/resume.",
                UserWarning,
                stacklevel=3,
            )

    @asynccontextmanager
    async def chat(
        self,
        *,
        system_prompt: str | None = None,
        max_turns_per_message: int = 10,
        budget: Budget | None = None,
        input_handler: Callable | None = None,  # type: ignore[type-arg]
        confirmation_handler: Callable[..., Any] | None = None,
        max_history: int | None = None,
    ) -> AsyncGenerator[ChatSession, None]:
        """Create a multi-turn chat session.

        Unlike ``run()`` (single goal -> result), ``chat()`` maintains
        conversation history across multiple user messages.  Each ``send()``
        is one conversation turn where the agent may use tools before
        responding.

        Note:
            ``on_budget_exceeded="pause"`` is not yet supported on ``ChatSession``;
            opening a chat on a pause-configured Runtime emits a one-time warning
            and raises ``BudgetExceededError`` on budget exhaustion.

        Args:
            confirmation_handler: Optional sync or async ``(tool_call, spec) -> bool``
                callback approving ``side_effect="write"`` or ``ASK`` tools.
                Overrides ``Runtime(confirmation_handler=...)`` for this chat.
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
        self._warn_if_chat_pause_unsupported()
        effective_confirm = (
            confirmation_handler
            if confirmation_handler is not None
            else self._confirmation_handler
        )
        session = ChatSession(
            runtime=self,
            system_prompt=system_prompt,
            max_turns_per_message=max_turns_per_message,
            budget=budget,
            input_handler=input_handler,
            max_history=max_history,
            _permission_policy=self._permission_policy,
            _confirmation_callback=effective_confirm,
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
        confirmation_handler: Callable[..., Any] | None = None,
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
        self._warn_if_chat_pause_unsupported()
        effective_confirm = (
            confirmation_handler
            if confirmation_handler is not None
            else self._confirmation_handler
        )
        return ChatSession(
            runtime=self,
            system_prompt=system_prompt,
            max_turns_per_message=max_turns_per_message,
            budget=budget,
            input_handler=input_handler,
            max_history=max_history,
            _permission_policy=self._permission_policy,
            _confirmation_callback=effective_confirm,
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

    def make_llm_node(
        self,
        *,
        system_prompt: str | None = None,
        budget: Budget | None = None,
    ) -> LLMNode:
        """Create an LLMNode pre-wired with this Runtime's gateway, budget, and trace."""
        from arcana.graph.nodes.llm_node import LLMNode
        from arcana.utils.deprecation import emit_deprecation_warning

        emit_deprecation_warning(
            "Runtime.make_llm_node() (arcana.graph) is deprecated as of v1.4.0 "
            "and will be split into the standalone 'arcana-graph' package in v2.0.0. "
            "Migrate to 'arcana-graph', Runtime.chain(), or plain Python control flow."
        )

        model_config = self._resolve_model_config()
        if budget is not None:
            from arcana.gateway.budget import BudgetTracker

            tracker = BudgetTracker(
                max_cost_usd=budget.max_cost_usd,
                max_tokens=budget.max_tokens,
                max_time_ms=budget.max_time_ms,
                max_iterations=budget.max_iterations,
            )
        else:
            tracker = self._create_budget_tracker()
        return LLMNode(
            self._gateway,
            model_config=model_config,
            system_prompt=system_prompt,
            budget_tracker=tracker,
        )

    def make_tool_node(self) -> ToolNode:
        """Create a ToolNode pre-wired with this Runtime's tool gateway."""
        from arcana.graph.nodes.tool_node import ToolNode
        from arcana.utils.deprecation import emit_deprecation_warning

        emit_deprecation_warning(
            "Runtime.make_tool_node() (arcana.graph) is deprecated as of v1.4.0 "
            "and will be split into the standalone 'arcana-graph' package in v2.0.0. "
            "Migrate to 'arcana-graph', Runtime.chain(), or plain Python control flow."
        )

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
        from arcana.utils.deprecation import emit_deprecation_warning

        emit_deprecation_warning(
            "Runtime.graph() (arcana.graph / StateGraph) is deprecated as of v1.4.0 "
            "and will be split into the standalone 'arcana-graph' package in v2.0.0. "
            "Migrate to 'arcana-graph', Runtime.chain(), or plain Python control flow."
        )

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
        bundle_id: str | None = None,
        permission_policy: Any = None,
        approval_handler: Any = None,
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
            bundle_id: Optional trace correlation bundle id shared across all
                pool members (auto-generated when omitted).
            permission_policy: Optional pool-level default ``PermissionPolicy``
                inherited (or narrowed via override) by pool agents.
            approval_handler: Optional pool-level approval callback for ASK /
                write tools inside pool sessions.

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
            bundle_id=bundle_id,
            permission_policy=permission_policy,
            approval_handler=approval_handler,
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

    def _setup_providers(self, providers: dict[str, str | dict[str, Any]]) -> Any:
        """Setup provider registry from ``{name: api_key}`` or ``{name: {config...}}``.

        Supported per-provider dict keys (honored uniformly for BOTH built-in
        and custom providers — never silently ignored):
        - ``api_key``: API key string (falls back to ``<NAME>_API_KEY`` env var)
        - ``model``: default model override
        - ``base_url``: custom API base URL override
        - ``temperature``: optional provider-level default temperature
        - ``max_retries``: SDK-level retry count (default ``0``)
        - ``extra_headers``: optional dict of extra HTTP headers
        - ``tool_calls``, ``json_schema``, ``json_mode``, ``streaming``,
          ``stream_options``: capability profile overrides
        """
        from arcana.gateway.providers.openai_compatible import (
            PROFILES,
            OpenAICompatibleProvider,
            ProviderProfile,
            create_deepseek_provider,
            create_gemini_provider,
            create_glm_provider,
            create_kimi_provider,
            create_minimax_provider,
            create_ollama_provider,
        )
        from arcana.gateway.registry import ModelGatewayRegistry

        gateway = ModelGatewayRegistry()
        tw = self._trace_writer

        def _as_bool(v: Any, default: bool) -> bool:
            if isinstance(v, bool):
                return v
            if isinstance(v, str):
                s = v.strip().lower()
                if s in {"true", "1", "yes", "on"}:
                    return True
                if s in {"false", "0", "no", "off", ""}:
                    return False
            return default

        def _build_profile(name: str, cfg: dict[str, Any]) -> ProviderProfile:
            if name in PROFILES:
                base = ProviderProfile(**PROFILES[name].__dict__)
            else:
                base = ProviderProfile(json_schema=False, stream_options=False)
            for flag in ("tool_calls", "json_schema", "json_mode", "streaming", "stream_options"):
                if flag in cfg and cfg[flag] is not None:
                    setattr(base, flag, _as_bool(cfg[flag], getattr(base, flag)))
            return base

        builtin_openai_compat: dict[str, Callable[..., Any]] = {
            "deepseek": create_deepseek_provider,
            "gemini": create_gemini_provider,
            "kimi": create_kimi_provider,
            "glm": create_glm_provider,
            "minimax": create_minimax_provider,
            "ollama": create_ollama_provider,
        }

        for name, config_value in providers.items():
            cfg_dict: dict[str, Any] = config_value if isinstance(config_value, dict) else {}
            api_key = str(cfg_dict.get("api_key", "")) if isinstance(config_value, dict) else str(config_value)
            model_override = cfg_dict.get("model")
            base_url_override = cfg_dict.get("base_url")
            temp_override = cfg_dict.get("temperature")
            if isinstance(temp_override, str) and temp_override.strip():
                temp_override = float(temp_override)
            elif not isinstance(temp_override, (int, float)):
                temp_override = None
            else:
                temp_override = float(temp_override)

            raw_retries = cfg_dict.get("max_retries", 0)
            max_retries = int(raw_retries) if raw_retries is not None else 0
            extra_headers = cfg_dict.get("extra_headers")
            if not isinstance(extra_headers, dict):
                extra_headers = None

            # Resolve from env if empty
            if not api_key and name != "ollama":
                env_var = f"{name.upper()}_API_KEY"
                api_key = os.environ.get(env_var, "")

            if name == "anthropic":
                from arcana.gateway.providers.anthropic import AnthropicProvider

                provider_instance: Any = AnthropicProvider(
                    api_key=api_key,
                    trace_writer=tw,
                    base_url=str(base_url_override) if base_url_override else None,
                    default_model=str(model_override) if model_override else None,
                    default_temperature=temp_override,
                    max_retries=max_retries,
                )
                gateway.register(name, provider_instance)
            elif name == "openai":
                provider_instance = OpenAICompatibleProvider(
                    provider_name="openai",
                    api_key=api_key,
                    base_url=str(base_url_override) if base_url_override else "https://api.openai.com/v1",
                    default_model=str(model_override) if model_override else "gpt-4.1-mini",
                    supported_models=["gpt-4.1-mini", "gpt-4.1", "gpt-4o-mini", "gpt-5", "o3", "o4-mini"],
                    trace_writer=tw,
                    extra_headers=extra_headers,
                    profile=_build_profile("openai", cfg_dict),
                    default_temperature=temp_override,
                    max_retries=max_retries,
                )
                gateway.register(name, provider_instance)
            elif name in builtin_openai_compat:
                factory = builtin_openai_compat[name]
                kw: dict[str, Any] = {
                    "trace_writer": tw,
                    "default_temperature": temp_override,
                    "max_retries": max_retries,
                    "extra_headers": extra_headers,
                    "profile": _build_profile(name, cfg_dict),
                }
                if base_url_override:
                    kw["base_url"] = str(base_url_override)
                if model_override:
                    kw["default_model"] = str(model_override)
                if name == "ollama":
                    provider_instance = factory(**kw)
                else:
                    provider_instance = factory(api_key, **kw)
                gateway.register(name, provider_instance)
            elif isinstance(config_value, dict) and base_url_override:
                provider_instance = OpenAICompatibleProvider(
                    provider_name=name,
                    api_key=api_key,
                    base_url=str(base_url_override),
                    default_model=str(model_override) if model_override else None,
                    trace_writer=tw,
                    extra_headers=extra_headers,
                    profile=_build_profile(name, cfg_dict),
                    default_temperature=temp_override,
                    max_retries=max_retries,
                )
                gateway.register(name, provider_instance)
            else:
                supported = [*builtin_openai_compat.keys(), "openai", "anthropic"]
                raise ValueError(
                    f"Unknown provider '{name}'. "
                    f"Supported: {supported}. "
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
        from arcana.tool_gateway.function_tool import _FunctionToolProvider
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
            permission_policy=self._permission_policy,
            confirmation_callback=self._confirmation_handler,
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
        *,
        confirmation_handler: Callable[..., Any] | None = None,
    ) -> Any:
        """Return a run-scoped gateway containing runtime and per-run tools."""
        effective_confirm = (
            confirmation_handler
            if confirmation_handler is not None
            else getattr(self, "_confirmation_handler", None)
        )
        permission_policy = getattr(self, "_permission_policy", None)

        if not extra_tools and confirmation_handler is None:
            return self._tool_gateway

        from arcana.tool_gateway.function_tool import _FunctionToolProvider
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
        for func in extra_tools or []:
            if hasattr(func, "_fn"):
                func = func._fn
            spec = getattr(func, "_arcana_tool_spec", None)
            if spec is None:
                continue
            registry.register(_FunctionToolProvider(spec=spec, func=func))
            registered_extra = True

        if not registered_extra and confirmation_handler is None:
            return self._tool_gateway

        if base_gateway is None:
            if not registered_extra:
                return None
            return ToolGateway(
                registry=registry,
                trace_writer=self._trace_writer,
                permission_policy=permission_policy,
                confirmation_callback=effective_confirm,
                guardrails=list(self._tool_guardrails),
            )

        from arcana.contracts.permission import narrow_permission_policy
        from arcana.tool_gateway.gateway import _compose_confirmation_callbacks

        return ToolGateway(
            registry=registry,
            trace_writer=base_gateway.trace_writer,
            granted_capabilities=set(base_gateway.granted_capabilities),
            permission_policy=narrow_permission_policy(
                base_gateway.permission_policy, permission_policy
            ),
            confirmation_callback=_compose_confirmation_callbacks(
                base_gateway.confirmation_callback, confirmation_handler
            ),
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
        confirmation_handler: Callable[..., Any] | None = None,
        system: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        on_parse_error: Callable | None = None,  # type: ignore[type-arg]
        on_budget_exceeded: str | None = None,
        max_context_tokens: Any = _UNSET,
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
            confirmation_handler=confirmation_handler,
            system=system,
            provider=provider,
            model=model,
            temperature=temperature,
            on_parse_error=on_parse_error,
            on_budget_exceeded=on_budget_exceeded,
            max_context_tokens=max_context_tokens,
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

    def _build_model_config(
        self,
        provider_name: str,
        model_id: str,
        *,
        temperature: float | None = None,
    ) -> ModelConfig:
        """Build a ModelConfig, applying runtime-level LLM call defaults.

        ``RuntimeConfig.default_temperature`` / ``default_timeout_ms`` /
        ``default_max_tokens`` apply when set. Temperature precedence is:
        explicit ``temperature`` > ``RuntimeConfig.default_temperature`` >
        provider ``_default_temperature`` > ``None`` (omitted from API params).
        When ``default_max_tokens`` is None, reasoning models identified via
        :func:`arcana.utils.models.default_max_tokens_for` receive
        ``DEFAULT_REASONING_MAX_TOKENS`` so thinking does not starve output.
        """
        from arcana.utils.models import default_max_tokens_for, default_timeout_ms_for

        overrides: dict[str, Any] = {}
        effective_temp = temperature
        if effective_temp is None:
            effective_temp = self._config.default_temperature
        if effective_temp is None and getattr(self, "_gateway", None) is not None:
            provider = self._gateway.get(provider_name)
            prov_temp = getattr(provider, "_default_temperature", None)
            if isinstance(prov_temp, (int, float)):
                effective_temp = float(prov_temp)
        if effective_temp is not None:
            overrides["temperature"] = effective_temp

        if self._config.default_timeout_ms is not None:
            overrides["timeout_ms"] = self._config.default_timeout_ms
        elif (reasoning_timeout := default_timeout_ms_for(model_id)) is not None:
            overrides["timeout_ms"] = reasoning_timeout

        if self._config.default_max_tokens is not None:
            overrides["max_tokens"] = self._config.default_max_tokens
        elif (reasoning_mt := default_max_tokens_for(model_id)) is not None:
            overrides["max_tokens"] = reasoning_mt
        return ModelConfig(provider=provider_name, model_id=model_id, **overrides)

# Re-exported from internal modules for backward compatibility and stable surface.
from arcana._chat_session import (  # noqa: E402
    ChatResponse as ChatResponse,
)
from arcana._chat_session import (  # noqa: E402
    ChatSession as ChatSession,
)
from arcana._chat_session import (  # noqa: E402
    _PoolTaggedTraceWriter as _PoolTaggedTraceWriter,
)
from arcana._session import (  # noqa: E402
    RunResult as RunResult,
)
from arcana._session import (  # noqa: E402
    Session as Session,
)
