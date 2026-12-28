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
import re
import threading
from collections import defaultdict
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from arcana.graph.nodes.llm_node import LLMNode
    from arcana.graph.nodes.tool_node import ToolNode
    from arcana.graph.state_graph import StateGraph
    from arcana.multi_agent.agent_pool import AgentPool
    from arcana.runtime._authority import _Authority

from pydantic import BaseModel

from arcana._config import _UNSET
from arcana._config import AgentConfig as AgentConfig
from arcana._config import BatchResult as BatchResult
from arcana._config import Budget as Budget
from arcana._config import ChainResult as ChainResult
from arcana._config import ChainStep as ChainStep
from arcana._config import RuntimeConfig as RuntimeConfig
from arcana._orchestration import BudgetScope as BudgetScope
from arcana._orchestration import execute_batch, execute_chain, execute_resume
from arcana._provider_setup import (
    build_model_config,
    resolve_model_config,
    resolve_override_model_config,
    setup_providers,
)
from arcana.contracts.guardrail import GuardrailEntry
from arcana.contracts.lifecycle import RunEndStats
from arcana.contracts.llm import ModelConfig
from arcana.contracts.mcp import MCPServerConfig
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
        from arcana.runtime._authority import _Authority

        self._authority: _Authority = _Authority.root(
            permission_policy=self._permission_policy,
            approval_handler=self._confirmation_handler,
        )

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

        # Cumulative budget tracking across runs, chats, streams, and resumes.
        # ``_totals_sync_lock`` (threading.Lock) guards both async callers and
        # synchronous ``reset_budget()`` / property reads without race windows.
        self._totals_lock = asyncio.Lock()
        self._totals_sync_lock = threading.Lock()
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
                self._record_usage(result.tokens_used, result.cost_usd)
            elif session.state is not None:
                # Cancelled before RunResult was built -- pull from AgentState
                self._record_usage(session.state.tokens_used, session.state.cost_usd)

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
        response_format: type[BaseModel] | None = None,
        on_parse_error: Callable[[str, Exception], Any] | None = None,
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
            response_format: Optional Pydantic model class for structured output.
                When provided, enforces its JSON schema if none was persisted in
                the checkpoint and parses the completed output into
                ``result.parsed`` (and ``result.output``), matching ``run()``.
            on_parse_error: Optional sync or async recovery callback
                ``(raw_string, error) -> BaseModel | dict | None`` invoked if
                structured-output validation fails on completion.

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
        return await execute_resume(
            self,
            run_id,
            additional_budget=additional_budget,
            response_format=response_format,
            on_parse_error=on_parse_error,
        )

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
            model_config = resolve_override_model_config(
                config=self._config,
                gateway=self._gateway,
                provider=provider,
                model=model,
                temperature=temperature,
                build_fn=self._build_model_config,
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
                self._record_usage(state.tokens_used, state.cost_usd)

    @staticmethod
    async def _validate_stream_structured_output(
        event: StreamEvent,
        *,
        response_format: type[BaseModel],
        on_parse_error: Callable | None = None,  # type: ignore[type-arg]
    ) -> StreamEvent:
        """Validate ``RUN_COMPLETE.content`` against ``response_format`` (mirrors Session.run)."""
        from arcana.runtime._structured_output import validate_structured_output

        outcome = await validate_structured_output(
            event.content or "",
            response_format,
            on_parse_error=on_parse_error,
        )
        if outcome.model is not None:
            return event.model_copy(
                update={
                    "content": outcome.model.model_dump_json(),
                    "metadata": {
                        **event.metadata,
                        "structured_output": outcome.model.model_dump(mode="json"),
                    },
                }
            )

        return event.model_copy(
            update={
                "status": "failed",
                "error": (
                    str(outcome.error)
                    if outcome.error is not None
                    else "Structured output validation failed"
                ),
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
        chat_authority = self._derive_call_authority(
            confirmation_handler=confirmation_handler,
        )
        session = ChatSession(
            runtime=self,
            system_prompt=system_prompt,
            max_turns_per_message=max_turns_per_message,
            budget=budget,
            input_handler=input_handler,
            max_history=max_history,
            _authority=chat_authority,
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
        chat_authority = self._derive_call_authority(
            confirmation_handler=confirmation_handler,
        )
        return ChatSession(
            runtime=self,
            system_prompt=system_prompt,
            max_turns_per_message=max_turns_per_message,
            budget=budget,
            input_handler=input_handler,
            max_history=max_history,
            _authority=chat_authority,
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
        return await execute_chain(self, steps, input=input, budget=budget)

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
        return await execute_batch(self, tasks, concurrency=concurrency)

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
        authority: Any = None,
    ) -> ChatSession:
        """Create a ChatSession for use in an AgentPool or subagent service.

        Internal helper -- shares the caller's BudgetTracker and supports
        per-agent provider/model/tools/cognitive_primitives overrides.
        ``extra_trace_metadata`` stamps additional correlation keys
        (bundle_id / delegated_by_run_id) onto every emitted trace event.
        ``authority`` (preferred) or ``permission_policy`` /
        ``confirmation_callback`` govern the per-agent tool gateway.
        """
        effective_authority = authority
        if effective_authority is None:
            effective_authority = self._authority.narrow(
                permission_policy=permission_policy,
                approval_handler=confirmation_callback,
                budget=budget_tracker,
                trace_tags=extra_trace_metadata,
            )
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
            _authority=effective_authority,
        )

    def _get_totals_sync_lock(self) -> threading.Lock:
        """Return the thread lock for cumulative totals (lazy-safe for __new__ doubles)."""
        lock = getattr(self, "_totals_sync_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._totals_sync_lock = lock
        return lock

    def _record_usage(self, tokens: int, cost_usd: float) -> None:
        """Thread-safely roll up token and USD usage into cumulative Runtime totals."""
        safe_tokens = (
            tokens if isinstance(tokens, int) and not isinstance(tokens, bool) else 0
        )
        safe_cost = (
            float(cost_usd)
            if isinstance(cost_usd, (int, float)) and not isinstance(cost_usd, bool)
            else 0.0
        )
        if safe_tokens == 0 and safe_cost == 0.0:
            return
        with self._get_totals_sync_lock():
            self._total_tokens_used += safe_tokens
            self._total_cost_usd += safe_cost

    def reset_budget(self) -> None:
        """Reset cumulative runtime spend reporting counters to zero.

        Resets the Runtime's cumulative reporting counters (``budget_used_usd``,
        ``tokens_used``, ``budget_remaining_usd``, ``tokens_remaining``) under a
        thread lock. Note: these counters are reporting-only (each new ``run()``
        creates a fresh per-run :class:`BudgetTracker` from the Runtime's
        :class:`Budget` policy), and resetting them does not reset already-open
        :class:`ChatSession` or :class:`BudgetScope` instances.

        Synchronous and thread-safe by design so sync helpers or background
        schedulers can call ``rt.reset_budget()`` directly without ``await``.
        """
        with self._get_totals_sync_lock():
            self._total_cost_usd = 0.0
            self._total_tokens_used = 0

    def register_tool(self, tool: Any, *, replace: bool = False) -> str:
        """Register a tool on this live Runtime and return its canonical name.

        Lazily initializes the runtime's ``ToolRegistry`` and ``ToolGateway``
        (preserving ``permission_policy``, ``confirmation_handler``,
        ``guardrails``, and ``trace_writer``) if the runtime was constructed
        with no initial tools.

        Accepts:
            1. A ``ToolProvider`` instance (duck-typed via ``.spec`` and
               ``.execute``), e.g. ``MCPToolProvider`` or a custom provider.
            2. An :class:`arcana.Tool` wrapper instance.
            3. An ``@arcana.tool``-decorated function or plain Python callable.
               Note: plain callables default to ``SideEffect.READ`` with
               ``requires_confirmation=False``; decorate write/destructive
               functions with ``@arcana.tool(side_effect=..., requires_confirmation=True)``.

        Args:
            tool: The tool provider, wrapper, decorated function, or callable.
            replace: If ``False`` (default), raises ``ValueError`` when a tool
                with the same name is already registered so existing confirmation
                gates or side-effect declarations cannot be silently downgraded.
                Pass ``replace=True`` to intentionally overwrite an existing tool.

        Returns:
            The canonical registered tool name (``str``).

        Raises:
            TypeError: If ``tool`` is not a supported tool type.
            ValueError: If the tool name is invalid (e.g. ``<lambda>`` or
                provider-incompatible characters), collides with a built-in
                reserved tool name (``ask_user``, ``recall``, ``pin``, ``unpin``),
                or already exists when ``replace=False``.
        """
        provider = self._coerce_tool_provider(tool, allow_plain_callable=True)
        if provider is None:
            raise TypeError(
                f"Unsupported tool object of type {type(tool).__name__!r}. "
                "Expected a ToolProvider, arcana.Tool, @arcana.tool function, "
                "or callable."
            )

        name = str(provider.spec.name)
        if (
            not name
            or len(name) > 64
            or name.startswith(".")
            or name.endswith(".")
            or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", name)
        ):
            raise ValueError(
                f"Invalid tool name {name!r}. Tool names must be 1-64 characters "
                "matching [a-zA-Z0-9_.-] (pass a named function or @arcana.tool(name=...) "
                "instead of a lambda)."
            )
        if name in {"ask_user", "recall", "pin", "unpin"}:
            raise ValueError(
                f"Tool name {name!r} is reserved for Arcana built-in tools."
            )

        if self._tool_gateway is None:
            from arcana.tool_gateway.registry import ToolRegistry

            if self._tool_registry is None:
                self._tool_registry = ToolRegistry()
            self._tool_gateway = self._build_gateway_from_authority(
                self._authority,
                registry=self._tool_registry,
            )
        elif self._tool_registry is None:
            self._tool_registry = self._tool_gateway.registry

        existing = self._tool_gateway.registry.get(name)
        if existing is not None:
            if not replace:
                raise ValueError(
                    f"Tool {name!r} is already registered. "
                    "Pass replace=True to overwrite it."
                )
            old_spec = existing.spec
            new_spec = provider.spec
            _se_rank = {"none": 0, "read": 1, "write": 2}
            old_rank = _se_rank.get(
                old_spec.side_effect.value
                if hasattr(old_spec.side_effect, "value")
                else str(old_spec.side_effect).lower(),
                2,
            )
            new_rank = _se_rank.get(
                new_spec.side_effect.value
                if hasattr(new_spec.side_effect, "value")
                else str(new_spec.side_effect).lower(),
                2,
            )
            if (
                old_spec.requires_confirmation and not new_spec.requires_confirmation
            ) or new_rank < old_rank:
                logger.warning(
                    "Replacing tool '%s' lowers safety declaration "
                    "(side_effect=%s -> %s, requires_confirmation=%s -> %s).",
                    name,
                    old_spec.side_effect,
                    new_spec.side_effect,
                    old_spec.requires_confirmation,
                    new_spec.requires_confirmation,
                )

        self._tool_gateway.registry.register(provider)
        if self._tool_registry is not self._tool_gateway.registry:
            self._tool_registry.register(provider)
        return name

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def budget_remaining_usd(self) -> float | None:
        """Remaining USD budget, or None if no budget limit is set."""
        if self._budget_policy.max_cost_usd is None:
            return None
        with self._get_totals_sync_lock():
            used = self._total_cost_usd
        return max(0.0, self._budget_policy.max_cost_usd - used)

    @property
    def budget_used_usd(self) -> float:
        """Total USD spent across all runs, chats, streams, and resumes."""
        with self._get_totals_sync_lock():
            return self._total_cost_usd

    @property
    def tokens_remaining(self) -> int | None:
        """Remaining token budget, or None if no token limit is set."""
        if self._budget_policy.max_tokens is None:
            return None
        with self._get_totals_sync_lock():
            used = self._total_tokens_used
        return max(0, self._budget_policy.max_tokens - used)

    @property
    def tokens_used(self) -> int:
        """Total tokens used across all runs, chats, streams, and resumes."""
        with self._get_totals_sync_lock():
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
    def tool_names(self) -> list[str]:
        """List registered tool names from the runtime's tool gateway."""
        if self._tool_gateway is not None:
            return list(self._tool_gateway.registry.list_tools())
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
        """Setup provider registry from ``{name: api_key}`` or ``{name: {config...}}``."""
        return setup_providers(
            providers,
            default_provider=self._config.default_provider,
            trace_writer=self._trace_writer,
        )

    @staticmethod
    def _build_callable_tool_spec(func: Callable[..., Any]) -> Any:
        """Synthesize a ``ToolSpec`` for a plain Python callable without importing sdk."""
        import inspect
        from enum import Enum
        from types import UnionType
        from typing import Union, get_args, get_origin, get_type_hints

        from arcana.contracts.tool import SideEffect, ToolSpec

        def _ann_to_schema(ann: Any) -> dict[str, Any]:
            if ann is inspect.Parameter.empty:
                return {"type": "string"}
            origin = get_origin(ann)
            args = get_args(ann)
            if origin is Union or origin is UnionType:
                non_none = [a for a in args if a is not type(None)]
                if len(non_none) == 1:
                    inner = _ann_to_schema(non_none[0])
                    if len(non_none) != len(args):
                        inner = {**inner, "nullable": True}
                    return inner
                return {"anyOf": [_ann_to_schema(a) for a in args]}
            if origin is list or ann is list:
                schema: dict[str, Any] = {"type": "array"}
                if args:
                    schema["items"] = _ann_to_schema(args[0])
                return schema
            if origin is dict or ann is dict:
                schema = {"type": "object"}
                if len(args) == 2:
                    schema["additionalProperties"] = _ann_to_schema(args[1])
                return schema
            if origin is Literal:
                return {"enum": list(args)}
            if isinstance(ann, type) and issubclass(ann, Enum):
                return {"enum": [m.value for m in ann]}
            if isinstance(ann, type) and issubclass(ann, BaseModel):
                return ann.model_json_schema()
            simple_map: dict[type, str] = {
                str: "string",
                int: "integer",
                float: "number",
                bool: "boolean",
            }
            if ann in simple_map:
                return {"type": simple_map[ann]}
            return {"type": "string"}

        tool_name = getattr(func, "__name__", None) or type(func).__name__
        tool_desc = getattr(func, "__doc__", None) or f"Tool: {tool_name}"
        sig = inspect.signature(func)
        try:
            hints = get_type_hints(func)
        except Exception:
            hints = {}

        properties: dict[str, Any] = {}
        required: list[str] = []
        for param_name, param in sig.parameters.items():
            if param_name in ("self", "cls"):
                continue
            annotation = hints.get(param_name, param.annotation)
            properties[param_name] = _ann_to_schema(annotation)
            if param.default is inspect.Parameter.empty:
                required.append(param_name)

        input_schema: dict[str, Any] = {"type": "object", "properties": properties}
        if required:
            input_schema["required"] = required

        return ToolSpec(
            name=tool_name,
            description=tool_desc,
            input_schema=input_schema,
            side_effect=SideEffect.READ,
        )

    @classmethod
    def _coerce_tool_provider(
        cls,
        tool: Any,
        *,
        allow_plain_callable: bool = False,
    ) -> Any:
        """Convert a ``ToolProvider``, ``Tool``, ``@tool`` fn, or callable into a provider."""
        from arcana.tool_gateway.function_tool import _FunctionToolProvider

        # 1. Duck-typed ToolProvider (e.g., MCPToolProvider or custom ToolProvider)
        if hasattr(tool, "spec") and callable(getattr(tool, "execute", None)):
            spec_obj = getattr(tool, "spec", None)
            if getattr(spec_obj, "name", None):
                return tool

        # 2. arcana.Tool wrapper instance
        if hasattr(tool, "_fn") and callable(tool._fn):
            func = tool._fn
            spec = getattr(tool, "_spec", None) or getattr(
                func, "_arcana_tool_spec", None
            )
            if spec is None:
                if not allow_plain_callable:
                    return None
                spec = cls._build_callable_tool_spec(func)
            return _FunctionToolProvider(spec=spec, func=func)

        # 3. @arcana.tool-decorated function
        spec = getattr(tool, "_arcana_tool_spec", None)
        if spec is not None:
            func = getattr(tool, "_arcana_tool_func", tool)
            return _FunctionToolProvider(spec=spec, func=func)

        # 4. Plain Python callable (supported by register_tool())
        if allow_plain_callable and callable(tool):
            spec = cls._build_callable_tool_spec(tool)
            return _FunctionToolProvider(spec=spec, func=tool)

        return None

    def _derive_call_authority(
        self,
        *,
        confirmation_handler: Callable[..., Any] | None = None,
        permission_policy: Any = None,
    ) -> Any:
        """Derive a call-level ``_Authority`` from ``self._authority``.

        - Whenever ``Runtime`` already defines a ``confirmation_handler``, the
          call-level handler is monotonically composed via
          ``self._authority.narrow(...)`` (logical AND: a per-call handler can
          never bypass a Runtime-level denial, even when ``Runtime`` has no
          initial tools).
        - When ``Runtime`` has NO ``confirmation_handler`` and a direct top-level
          call (``run`` / ``stream`` / ``chat``) supplies one, that handler acts
          as the top-level caller's interactive approver while still narrowing
          ``permission_policy`` monotonically.
        """
        from arcana.contracts.permission import narrow_permission_policy
        from arcana.runtime._authority import _Authority

        if confirmation_handler is None or self._authority.has_approval_handler:
            return self._authority.narrow(
                permission_policy=permission_policy,
                approval_handler=confirmation_handler,
            )
        return _Authority.root(
            permission_policy=narrow_permission_policy(
                self._authority.effective_policy, permission_policy
            ),
            approval_handler=confirmation_handler,
            allowed_tools=self._authority.allowed_tools,
            budget=self._authority.budget,
            trace_tags=self._authority.trace_tags,
        )

    def _build_gateway_from_authority(
        self,
        authority: Any,
        *,
        registry: Any = None,
        extra_tools: list[Any] | None = None,
        replace_tools: bool = False,
        trace_writer: Any = None,
    ) -> Any:
        """Single authority-driven ``ToolGateway`` factory for all Runtime entry points."""
        from arcana.tool_gateway.gateway import ToolGateway
        from arcana.tool_gateway.registry import ToolRegistry

        base_gateway = self._tool_gateway
        effective_tw = trace_writer if trace_writer is not None else self._trace_writer

        if registry is None:
            registry = ToolRegistry()
            if not replace_tools and base_gateway is not None:
                for name in base_gateway.registry.list_tools():
                    provider = base_gateway.registry.get(name)
                    if provider is not None:
                        registry.register(provider)
            for tool in extra_tools or []:
                provider = self._coerce_tool_provider(tool, allow_plain_callable=False)
                if provider is None:
                    continue
                registry.register(provider)

        from arcana.contracts.permission import narrow_permission_policy

        effective_policy = (
            narrow_permission_policy(
                base_gateway.permission_policy, authority.effective_policy
            )
            if base_gateway is not None and not replace_tools
            else authority.effective_policy
        )

        return ToolGateway(
            registry=registry,
            trace_writer=(
                effective_tw
                if trace_writer is not None or base_gateway is None
                else base_gateway.trace_writer
            ),
            granted_capabilities=(
                set(base_gateway.granted_capabilities)
                if base_gateway is not None and not replace_tools
                else set()
            ),
            permission_policy=effective_policy,
            confirmation_callback=authority.approval_callback,
            guardrail_confirmation_callback=authority.guardrail_approval_callback,
            guardrails=(
                list(base_gateway.guardrails)
                if base_gateway is not None and not replace_tools
                else list(self._tool_guardrails)
            ),
            backend=(
                base_gateway.backend
                if base_gateway is not None and not replace_tools
                else None
            ),
            idempotency_cache_limit=(
                base_gateway._idempotency_cache_limit
                if base_gateway is not None and not replace_tools
                else 1024
            ),
        )

    def _setup_tools(
        self, tools: list[Callable]  # type: ignore[type-arg]
    ) -> tuple[Any, Any]:
        """Setup tool registry + gateway from decorated functions, Tool, or ToolProviders."""
        from arcana.tool_gateway.registry import ToolRegistry

        registry = ToolRegistry()
        for tool in tools:
            provider = self._coerce_tool_provider(tool, allow_plain_callable=False)
            if provider is None:
                continue
            registry.register(provider)

        gateway = self._build_gateway_from_authority(
            self._authority,
            registry=registry,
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
        """Return a run-scoped gateway containing runtime and per-run tools via ``_Authority``."""
        if not extra_tools and confirmation_handler is None:
            return self._tool_gateway

        valid_extras: list[Any] = []
        for tool in extra_tools or []:
            provider = self._coerce_tool_provider(tool, allow_plain_callable=False)
            if provider is not None:
                valid_extras.append(provider)

        if not valid_extras and confirmation_handler is None:
            return self._tool_gateway

        if self._tool_gateway is None and not valid_extras:
            return None

        run_authority = self._derive_call_authority(
            confirmation_handler=confirmation_handler,
        )
        return self._build_gateway_from_authority(
            run_authority,
            extra_tools=valid_extras,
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
        """Get default ModelConfig."""
        return resolve_model_config(
            config=self._config,
            gateway=self._gateway,
            build_fn=self._build_model_config,
        )

    def _build_model_config(
        self,
        provider_name: str,
        model_id: str,
        *,
        temperature: float | None = None,
    ) -> ModelConfig:
        """Build a ModelConfig, applying runtime-level LLM call defaults."""
        return build_model_config(
            provider_name,
            model_id,
            config=self._config,
            gateway=getattr(self, "_gateway", None),
            temperature=temperature,
        )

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
