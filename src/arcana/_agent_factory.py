"""Unified ConversationAgent & WorkingSetBuilder assembly factory (PR 1.2).

Every production entry point (``Session``, ``ChatSession``, ``Runtime.resume``,
``Runtime.stream``) constructs ``ConversationAgent`` exclusively through this
module so runtime-level settings (context strategy, skill registry, cognitive
primitives, trace verbosity flags, tool-calling hints, model defaults, and
context-window resolution) can never drift across entry points.

Layering: lives in L2 below ``runtime_core`` and ``sdk`` — must never import
``arcana.runtime_core`` or ``arcana.sdk`` at runtime.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from arcana._config import _UNSET, RuntimeConfig
from arcana.context.builder import WorkingSetBuilder
from arcana.contracts.context import ContextStrategy, TokenBudget
from arcana.contracts.llm import ModelConfig
from arcana.runtime import conversation as _conversation_mod
from arcana.utils.models import get_model_capabilities

if TYPE_CHECKING:
    from arcana.runtime.conversation import ConversationAgent

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's request directly and completely."
)
DEFAULT_CONTEXT_WINDOW = 128_000
DEFAULT_MAX_CONTEXT_TOKENS = 200_000

# Module-level fallback tracker for one-time uncapped-window warnings when no
# runtime-scoped set is supplied.
_GLOBAL_WARNED_WINDOW_KEYS: set[tuple[str, int, int]] = set()


@dataclass(frozen=True)
class TraceOptions:
    """Trace-related configuration for a ConversationAgent."""

    trace_writer: Any = None
    include_prompt_snapshots: bool | None = None
    include_turn_content: bool | None = None


@dataclass(frozen=True)
class CheckpointOptions:
    """Checkpoint configuration for a ConversationAgent."""

    state_manager: Any = None
    interval: int = 5
    on_error: bool = True
    budget_thresholds: tuple[float, ...] | None = None


@dataclass(frozen=True)
class RunOptions:
    """Per-run execution options for assembling a ConversationAgent."""

    max_turns: int | None = None
    system_prompt: str | None = None
    auto_route: bool = True
    intent_classifier: Any = None
    response_format_schema: dict[str, Any] | None = None
    on_budget_exceeded: str = "raise"
    memory_context: str | None = None
    initial_user_content: list[Any] | None = None
    initial_messages: list[Any] | None = None
    input_handler: Any = None
    explicit_skills: list[str] | None = None
    cognitive_primitives: list[str] | None = None
    pin_budget_fraction: float | None = None
    tool_calling_hint: str | None = None
    tool_calling_hints: dict[str, str] | None = None
    default_timeout_ms: int | None = None
    default_max_tokens: int | None = None
    max_context_tokens: Any = _UNSET
    explicit_context_window: int | None = None
    goal_for_context: str | None = None


def resolve_context_window(
    model_config: ModelConfig | None,
    *,
    explicit_window: int | None = None,
    max_context_tokens: int | None = DEFAULT_MAX_CONTEXT_TOKENS,
    budget_max_tokens: int | None = None,
    warned_keys: set[tuple[str, int, int]] | None = None,
) -> int:
    """Resolve the effective context window for WorkingSetBuilder.

    Resolution order:
    1. ``explicit_window`` (if provided and > 0)
    2. ``get_model_capabilities(model_config.model_id).context_window``
    3. ``128_000`` fallback

    Then applies ``min(base_window, max_context_tokens)`` unless
    ``max_context_tokens is None`` (explicit opt-in to full model window).
    When uncapped and ``budget_max_tokens`` is smaller than the resolved window,
    emits a one-time ``UserWarning`` so the cost trade-off is never silent.
    """
    if explicit_window is not None and explicit_window > 0:
        base_window = explicit_window
    else:
        cap_window: int | None = None
        if (
            model_config is not None
            and isinstance(getattr(model_config, "model_id", None), str)
            and model_config.model_id
        ):
            cap_window = get_model_capabilities(model_config.model_id).context_window
        base_window = cap_window if (cap_window is not None and cap_window > 0) else DEFAULT_CONTEXT_WINDOW

    if max_context_tokens is not None:
        return min(base_window, max_context_tokens)

    # Explicit opt-in to full model window: warn once if budget cannot cover it.
    if budget_max_tokens is not None and budget_max_tokens < base_window:
        model_label = model_config.model_id if model_config is not None else "unknown"
        key = (model_label, base_window, budget_max_tokens)
        tracker = warned_keys if warned_keys is not None else _GLOBAL_WARNED_WINDOW_KEYS
        if key not in tracker:
            tracker.add(key)
            warnings.warn(
                f"max_context_tokens=None exposes a {base_window:,}-token context window "
                f"for model '{model_label}', which exceeds Budget.max_tokens="
                f"{budget_max_tokens:,}. Raise Budget.max_tokens or set an explicit "
                "max_context_tokens cap to avoid unexpected budget exhaustion.",
                UserWarning,
                stacklevel=3,
            )

    return base_window


def build_conversation_agent(
    *,
    gateway: Any,
    model_config: ModelConfig | None,
    runtime_config: RuntimeConfig,
    tool_gateway: Any = None,
    budget_tracker: Any = None,
    context_strategy: ContextStrategy | None = None,
    skill_registry: Any = None,
    event_emitter: Any = None,
    trace_options: TraceOptions | None = None,
    checkpoint_options: CheckpointOptions | None = None,
    run_options: RunOptions | None = None,
    channel: Any = None,
    warned_window_keys: set[tuple[str, int, int]] | None = None,
) -> ConversationAgent:
    """Construct a fully configured ``ConversationAgent`` + ``WorkingSetBuilder``."""
    trace_opts = trace_options or TraceOptions()
    ckpt_opts = checkpoint_options or CheckpointOptions()
    run_opts = run_options or RunOptions()

    resolved_system = (
        run_opts.system_prompt
        or runtime_config.system_prompt
        or DEFAULT_SYSTEM_PROMPT
    )
    resolved_max_turns = (
        run_opts.max_turns
        if run_opts.max_turns is not None
        else runtime_config.max_turns
    )

    effective_max_ctx: int | None = (
        runtime_config.max_context_tokens
        if run_opts.max_context_tokens is _UNSET
        else run_opts.max_context_tokens
    )
    budget_max_tokens = getattr(budget_tracker, "max_tokens", None)
    context_window = resolve_context_window(
        model_config,
        explicit_window=run_opts.explicit_context_window,
        max_context_tokens=effective_max_ctx,
        budget_max_tokens=budget_max_tokens if isinstance(budget_max_tokens, int) else None,
        warned_keys=warned_window_keys,
    )

    cognitive_primitives = (
        list(run_opts.cognitive_primitives)
        if run_opts.cognitive_primitives is not None
        else list(runtime_config.cognitive_primitives)
    )

    context_builder = WorkingSetBuilder(
        identity=resolved_system,
        token_budget=TokenBudget(total_window=context_window),
        goal=run_opts.goal_for_context,
        gateway=gateway,
        strategy=context_strategy or ContextStrategy(),
        skill_registry=skill_registry,
        explicit_skills=run_opts.explicit_skills,
        max_skills=runtime_config.max_skills,
        recall_enabled="recall" in cognitive_primitives,
    )

    trace_prompt_snapshots = (
        trace_opts.include_prompt_snapshots
        if trace_opts.include_prompt_snapshots is not None
        else runtime_config.trace_include_prompt_snapshots
    )
    trace_turn_content = (
        trace_opts.include_turn_content
        if trace_opts.include_turn_content is not None
        else runtime_config.trace_include_turn_content
    )
    pin_budget_fraction = (
        run_opts.pin_budget_fraction
        if run_opts.pin_budget_fraction is not None
        else runtime_config.pin_budget_fraction
    )
    tool_calling_hint = (
        run_opts.tool_calling_hint
        if run_opts.tool_calling_hint is not None
        else runtime_config.tool_calling_hint
    )
    tool_calling_hints = (
        dict(run_opts.tool_calling_hints)
        if run_opts.tool_calling_hints is not None
        else dict(runtime_config.tool_calling_hints)
    )
    default_timeout_ms = (
        run_opts.default_timeout_ms
        if run_opts.default_timeout_ms is not None
        else runtime_config.default_timeout_ms
    )
    default_max_tokens = (
        run_opts.default_max_tokens
        if run_opts.default_max_tokens is not None
        else runtime_config.default_max_tokens
    )

    agent = _conversation_mod.ConversationAgent(
        gateway=gateway,
        model_config=model_config,
        tool_gateway=tool_gateway,
        budget_tracker=budget_tracker,
        trace_writer=trace_opts.trace_writer,
        intent_classifier=run_opts.intent_classifier,
        max_turns=resolved_max_turns,
        system_prompt=resolved_system,
        context_window=context_window,
        memory_context=run_opts.memory_context,
        state_manager=ckpt_opts.state_manager,
        checkpoint_interval=ckpt_opts.interval,
        checkpoint_on_error=ckpt_opts.on_error,
        checkpoint_budget_thresholds=(
            list(ckpt_opts.budget_thresholds)
            if ckpt_opts.budget_thresholds is not None
            else None
        ),
        response_format_schema=run_opts.response_format_schema,
        initial_user_content=run_opts.initial_user_content,
        input_handler=run_opts.input_handler,
        context_builder=context_builder,
        initial_messages=run_opts.initial_messages,
        channel=channel,
        auto_route=run_opts.auto_route,
        trace_include_prompt_snapshots=trace_prompt_snapshots,
        trace_include_turn_content=trace_turn_content,
        cognitive_primitives=cognitive_primitives,
        pin_budget_fraction=pin_budget_fraction,
        tool_calling_hint=tool_calling_hint,
        tool_calling_hints=tool_calling_hints,
        event_emitter=event_emitter,
        on_budget_exceeded=run_opts.on_budget_exceeded,
        default_timeout_ms=default_timeout_ms,
        default_max_tokens=default_max_tokens,
    )
    # Record explicit per-run max_context_tokens override so checkpoint snapshots
    # can preserve it across pause/resume.
    if run_opts.max_context_tokens is not _UNSET:
        agent._max_context_tokens_override = run_opts.max_context_tokens
        agent._has_max_context_tokens_override = True
    return agent


def assemble_agent_for_runtime(
    runtime: Any,
    *,
    model_config: ModelConfig | None,
    tool_gateway: Any = None,
    budget_tracker: Any = None,
    trace_writer: Any = _UNSET,
    checkpoint_options: CheckpointOptions | None = None,
    run_options: RunOptions | None = None,
    channel: Any = None,
) -> ConversationAgent:
    """Assemble a ``ConversationAgent`` from a ``Runtime`` instance.

    Uses ``getattr`` defensively for attributes that unit-test doubles created
    via ``Runtime.__new__(Runtime)`` may omit.
    """
    runtime_config: RuntimeConfig = getattr(runtime, "_config", None) or RuntimeConfig()
    effective_trace_writer = (
        getattr(runtime, "_trace_writer", None)
        if trace_writer is _UNSET
        else trace_writer
    )
    warned_keys = getattr(runtime, "_warned_window_keys", None)
    if warned_keys is None:
        warned_keys = set()
        try:
            runtime._warned_window_keys = warned_keys
        except Exception:  # noqa: BLE001 — read-only mock doubles
            pass

    return build_conversation_agent(
        gateway=runtime._gateway,
        model_config=model_config,
        runtime_config=runtime_config,
        tool_gateway=tool_gateway,
        budget_tracker=budget_tracker,
        context_strategy=getattr(runtime, "_context_strategy", None),
        skill_registry=getattr(runtime, "_skill_registry", None),
        event_emitter=getattr(runtime, "_events", None),
        trace_options=TraceOptions(trace_writer=effective_trace_writer),
        checkpoint_options=checkpoint_options,
        run_options=run_options,
        channel=channel,
        warned_window_keys=warned_keys,
    )
