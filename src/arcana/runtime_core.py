"""Arcana Runtime -- the core product.

Create once, use across your application. Provides budget, tools, trace,
and LLM access as managed services.

Usage:
    runtime = arcana.Runtime(
        providers={"deepseek": "sk-xxx", "openai": "sk-proj-xxx"},
        tools=[my_search, my_calculator],
        budget=arcana.Budget(max_cost_usd=10.0),
        trace=True,
    )
    result = await runtime.run("Analyze this data")
"""

from __future__ import annotations

import asyncio
import threading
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
from arcana._events import EventCallback as EventCallback
from arcana._events import _EventBus as _EventBus
from arcana._execution import (
    build_llm_node,
    build_state_graph,
    build_tool_node,
    create_collaborate_pool,
    create_pool_session,
    execute_run,
)
from arcana._orchestration import BudgetScope as BudgetScope
from arcana._orchestration import execute_batch, execute_chain, execute_resume
from arcana._provider_setup import (
    build_model_config,
    resolve_model_config,
    setup_providers,
)
from arcana._provider_setup import (
    resolve_override_model_config as resolve_override_model_config,
)
from arcana._streaming import stream_runtime_run, validate_stream_structured_output
from arcana._tool_setup import (
    build_callable_tool_spec,
    build_gateway_from_authority,
    coerce_tool_provider,
    connect_mcp,
    derive_call_authority,
    register_tool,
    setup_tools,
    tool_gateway_for_run,
)
from arcana.contracts.guardrail import GuardrailEntry
from arcana.contracts.lifecycle import RunEndStats as RunEndStats
from arcana.contracts.llm import ModelConfig
from arcana.contracts.mcp import MCPServerConfig
from arcana.contracts.streaming import StreamEvent
from arcana.utils.text import strip_code_fences as strip_code_fences


class Runtime:
    """Arcana Agent Runtime -- create once, use many times.

    Holds long-lived resources: provider gateway registry (with automatic
    fallback chain in dict registration order), tool registry and gateway,
    trace writer, default budget policy, optional cross-run memory store,
    and default engine configuration.

    Args:
        providers: Mapping of provider name to API key or provider config dict.
            First key is the default provider; remaining keys form the fallback
            chain (inspect via ``runtime.fallback_order``).
        namespace: Optional namespace for tenant isolation across memory and
            trace backing stores.
    """

    def __init__(
        self,
        *,
        providers: dict[str, str | dict[str, Any]] | None = None,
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
        """Subscribe to fail-open observer runtime events. Returns self.

        Supports ``run_start``, ``run_end``, ``error``, ``turn_start``/``turn_end``,
        ``tool_start``/``tool_end``, and ``llm_request``/``llm_response``.
        Optional fnmatch ``matcher`` filters tool events by ``tool_name``.
        """
        self._events.on(event, callback, matcher=matcher)
        return self

    def off(self, event: str, callback: EventCallback) -> Runtime:
        """Unsubscribe from runtime events."""
        self._events.off(event, callback)
        return self

    # ------------------------------------------------------------------
    # Execution entry points
    # ------------------------------------------------------------------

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
        """Run a task to completion and return a :class:`RunResult`.

        Supports per-run budget/model/tool/skill/system overrides, structured
        output via ``response_format`` (with optional ``on_parse_error``
        recovery), multimodal ``images``, interactive ``input_handler`` /
        ``confirmation_handler``, and ``on_budget_exceeded="pause"``.
        """
        return await execute_run(
            self,
            goal,
            engine=engine,
            max_turns=max_turns,
            budget=budget,
            tools=tools,
            skills=skills,
            auto_route=auto_route,
            response_format=response_format,
            images=images,
            input_handler=input_handler,
            confirmation_handler=confirmation_handler,
            system=system,
            context=context,
            provider=provider,
            model=model,
            temperature=temperature,
            on_parse_error=on_parse_error,
            on_budget_exceeded=on_budget_exceeded,
            max_context_tokens=max_context_tokens,
        )

    async def resume(
        self,
        run_id: str,
        *,
        additional_budget: Budget,
        response_format: type[BaseModel] | None = None,
        on_parse_error: Callable[[str, Exception], Any] | None = None,
    ) -> RunResult:
        """Resume a budget-paused run from its latest verified checkpoint.

        Restores conversation state, model/provider/system/response_format
        config, and prior spend, seeding new tracker limits as
        ``used + additional_budget``. Raises ``ValueError`` if no paused
        checkpoint exists or the provider is unregistered, and
        ``HashVerificationError`` on integrity failure.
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
        """Stream agent execution events (``conversation`` engine only).

        Mirrors ``run()`` semantics for ``on_budget_exceeded="pause"`` and
        final-answer ``response_format`` validation.
        """
        inner = stream_runtime_run(
            self,
            goal,
            engine=engine,
            max_turns=max_turns,
            budget=budget,
            tools=tools,
            skills=skills,
            input_handler=input_handler,
            confirmation_handler=confirmation_handler,
            system=system,
            provider=provider,
            model=model,
            temperature=temperature,
            auto_route=auto_route,
            response_format=response_format,
            on_parse_error=on_parse_error,
            on_budget_exceeded=on_budget_exceeded,
            max_context_tokens=max_context_tokens,
        )
        try:
            async for event in inner:
                yield event
        finally:
            await inner.aclose()

    @staticmethod
    async def _validate_stream_structured_output(
        event: StreamEvent,
        *,
        response_format: type[BaseModel],
        on_parse_error: Callable | None = None,  # type: ignore[type-arg]
    ) -> StreamEvent:
        """Validate ``RUN_COMPLETE.content`` against ``response_format`` (mirrors Session.run)."""
        return await validate_stream_structured_output(
            event,
            response_format=response_format,
            on_parse_error=on_parse_error,
        )

    async def connect_mcp(self) -> list[str]:
        """Connect to configured MCP servers and return registered tool names."""
        return await connect_mcp(self)

    async def close(self) -> None:
        """Cleanup runtime resources (MCP connections, tool gateway, provider clients)."""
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
        # caller (`Runtime(storage=...)`), who owns its lifecycle.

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
        """Create a managed :class:`Session` for manual execution control."""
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
        """Create a multi-turn :class:`ChatSession` context manager."""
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
        """Create a :class:`ChatSession` without a context manager (e.g. across HTTP requests)."""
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

    # ------------------------------------------------------------------
    # Orchestration & budget scoping
    # ------------------------------------------------------------------

    async def chain(
        self,
        steps: list[ChainStep | list[ChainStep]],
        *,
        input: str = "",
        budget: Budget | None = None,
    ) -> ChainResult:
        """Run a sequential/parallel pipeline of :class:`ChainStep` tasks."""
        return await execute_chain(self, steps, input=input, budget=budget)

    async def run_batch(
        self,
        tasks: list[dict[str, Any]],
        *,
        concurrency: int = 5,
    ) -> BatchResult:
        """Run multiple independent task dicts concurrently with bounded concurrency."""
        return await execute_batch(self, tasks, concurrency=concurrency)

    @asynccontextmanager
    async def budget_scope(
        self,
        max_cost_usd: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncGenerator[BudgetScope, None]:
        """Create a scoped budget context deducting from both scope and runtime."""
        scope = BudgetScope(self, max_cost_usd=max_cost_usd, max_tokens=max_tokens)
        yield scope

    # ------------------------------------------------------------------
    # Graph node factories (deprecated in v1.4.0, split in v2.0.0)
    # ------------------------------------------------------------------

    def make_llm_node(
        self,
        *,
        system_prompt: str | None = None,
        budget: Budget | None = None,
    ) -> LLMNode:
        """Create an LLMNode pre-wired with this Runtime's gateway, budget, and trace."""
        return build_llm_node(self, system_prompt=system_prompt, budget=budget)

    def make_tool_node(self) -> ToolNode:
        """Create a ToolNode pre-wired with this Runtime's tool gateway."""
        return build_tool_node(self)

    def graph(self, state_schema: type | None = None) -> StateGraph:
        """Create a :class:`StateGraph` connected to this Runtime's resources."""
        return build_state_graph(state_schema=state_schema)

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
        """Create a synchronous :class:`AgentPool` factory for multi-agent collaboration."""
        return create_collaborate_pool(
            self,
            budget=budget,
            cognitive_primitives=cognitive_primitives,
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
        """Create a ChatSession for use in an AgentPool or subagent service."""
        return create_pool_session(
            self,
            name=name,
            system=system,
            tools=tools,
            provider=provider,
            model=model,
            max_history=max_history,
            budget_tracker=budget_tracker,
            cognitive_primitives=cognitive_primitives,
            extra_trace_metadata=extra_trace_metadata,
            permission_policy=permission_policy,
            confirmation_callback=confirmation_callback,
            authority=authority,
        )

    # ------------------------------------------------------------------
    # Cumulative budget accounting & live tool registration
    # ------------------------------------------------------------------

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
        """Synchronously and thread-safely reset cumulative runtime spend counters to zero."""
        with self._get_totals_sync_lock():
            self._total_cost_usd = 0.0
            self._total_tokens_used = 0

    def register_tool(self, tool: Any, *, replace: bool = False) -> str:
        """Register a ToolProvider, Tool, ``@tool`` function, or callable on this live Runtime.

        Lazily initializes the tool registry and authority-driven gateway when
        absent. Rejects invalid or reserved names, and raises ``ValueError`` on
        duplicates unless ``replace=True``. Returns the canonical tool name.
        """
        return register_tool(self, tool, replace=replace)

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
        """Return the provider fallback order for the default provider."""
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
    # Internal delegation helpers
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
        return build_callable_tool_spec(func)

    @classmethod
    def _coerce_tool_provider(
        cls,
        tool: Any,
        *,
        allow_plain_callable: bool = False,
    ) -> Any:
        """Convert a ``ToolProvider``, ``Tool``, ``@tool`` fn, or callable into a provider."""
        return coerce_tool_provider(tool, allow_plain_callable=allow_plain_callable)

    def _derive_call_authority(
        self,
        *,
        confirmation_handler: Callable[..., Any] | None = None,
        permission_policy: Any = None,
    ) -> Any:
        """Derive a call-level ``_Authority`` monotonically from ``self._authority``."""
        return derive_call_authority(
            self,
            confirmation_handler=confirmation_handler,
            permission_policy=permission_policy,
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
        return build_gateway_from_authority(
            self,
            authority,
            registry=registry,
            extra_tools=extra_tools,
            replace_tools=replace_tools,
            trace_writer=trace_writer,
        )

    def _setup_tools(
        self, tools: list[Callable]  # type: ignore[type-arg]
    ) -> tuple[Any, Any]:
        """Setup tool registry + gateway from decorated functions, Tool, or ToolProviders."""
        return setup_tools(self, tools)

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
        return tool_gateway_for_run(
            self,
            extra_tools,
            confirmation_handler=confirmation_handler,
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
