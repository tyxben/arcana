"""ConversationAgent -- V2 execution model.

LLM-native conversation loop that replaces the Policy -> Step -> Reducer chain
with a single thin abstraction: LLM Turn -> Runtime Events -> State.

See specs/v2-architecture/conversation-loop.md for the full design.

Public surface of this module:

* ``ConversationAgent`` -- the runtime engine. Listed in ``__all__``.

Symbols imported here for internal use (notably ``Message`` and
``MessageRole``) are **not** part of this module's public API. They are
re-exported from ``arcana.contracts.llm`` (canonical) and ``arcana``
(top-level convenience). Importing them via
``from arcana.runtime.conversation import Message`` works in CPython
today but is not stability-promised; future internal refactors may
remove the line. See ``specs/v1.0.0-stability.md`` §3.2.
"""

from __future__ import annotations

__all__ = ["ConversationAgent"]

import asyncio
import inspect
import logging
import time
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from arcana.contracts.llm import (
    ContentBlock,
    LLMRequest,
    LLMResponse,
    Message,
    MessageRole,
    ModelConfig,
    ToolCallRequest,
)
from arcana.contracts.state import AgentState, ExecutionStatus
from arcana.contracts.streaming import StreamEvent
from arcana.contracts.tool import ASK_USER_TOOL_NAME, ToolResult
from arcana.contracts.trace import TraceContext
from arcana.contracts.turn import TurnAssessment, TurnFacts
from arcana.gateway.base import BudgetExceededError
from arcana.runtime._checkpoint_host import _CheckpointHostMixin
from arcana.runtime._conversation_checkpoint import (
    build_run_log_header,
    pause_for_budget,
    resume_conversation,
    serialize_messages,
    should_checkpoint,
    sync_checkpoint_working_memory,
)
from arcana.runtime._conversation_trace import (
    digest_text,
    minimized_turn_assessment,
    minimized_turn_facts,
    turn_trace_metadata,
)
from arcana.runtime._direct_answer import (
    _MIN_CLAMPED_OUTPUT_TOKENS,
    _is_tiny_turn0_token_cap,
    can_use_direct_answer,
    check_post_turn_budget_overshoot,
    clamp_config_max_tokens,
    drain_compression_usages,
    emit_max_tokens_clamp_trace,
    estimate_preflight_input_tokens,
    estimate_raw_input_tokens,
    normalize_zero_usage_response,
    resolve_agent_model_config,
    run_direct_answer_stream,
    run_preflight_budget_check,
    settle_turn_usage,
    should_direct_answer,
)
from arcana.runtime._event_dispatcher import _EventDispatcher
from arcana.runtime._run_log import _RunLog
from arcana.runtime._structured_output import try_parse_json_object
from arcana.runtime._tool_runner import (
    _fit_recall_json_within_limit as _fit_recall_json_within_limit,
)
from arcana.runtime._tool_runner import (
    _ToolCallTracker,
    _ToolTurnBox,
    add_tool_messages,
    ask_user_tool_schema,
    cognitive_tool_schemas,
    diagnose_tool_failure,
    estimate_tool_tokens,
    execute_tools,
    handle_cognitive_tool_call,
    inject_tool_calling_hint,
    prepare_initial_tools,
    run_turn_tools,
    seed_seen_tool_calls,
)
from arcana.runtime._turn_assessment import assess_turn, parse_turn
from arcana.utils.hashing import canonical_hash

if TYPE_CHECKING:
    from arcana.contracts.channel import ExecutionChannel
    from arcana.gateway.budget import BudgetTracker
    from arcana.gateway.registry import ModelGatewayRegistry
    from arcana.routing.classifier import IntentClassifier
    from arcana.runtime.state_manager import StateManager
    from arcana.tool_gateway.gateway import ToolGateway
    from arcana.tool_gateway.lazy_registry import LazyToolRegistry
    from arcana.trace.writer import TraceWriter

logger = logging.getLogger(__name__)

# Default system prompt — no artificial markers. The LLM stops when it's done.
_DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's request directly and completely."
)


@dataclass
class _LLMCallBox:
    """Mutable holder returned alongside streamed ``StreamEvent`` deltas."""

    response: LLMResponse | None = None
    latency_ms: int = 0


class ConversationAgent(_CheckpointHostMixin):
    """V2 agent using LLM-native conversation as the execution model.

    The LLM drives the conversation. The runtime provides:
    - Tool execution, cognitive primitives & circuit breaking (``_tool_runner``)
    - Unified trace / lifecycle / stream dispatch (``_EventDispatcher``)
    - Direct-answer fast path (``_direct_answer``)
    - Budget enforcement (via ``BudgetTracker``)
    - Completion detection (``_assess_turn``)
    """

    def __init__(
        self,
        *,
        gateway: ModelGatewayRegistry,
        model_config: ModelConfig | None = None,
        tool_gateway: ToolGateway | None = None,
        budget_tracker: BudgetTracker | None = None,
        trace_writer: TraceWriter | None = None,
        intent_classifier: IntentClassifier | None = None,
        max_turns: int = 20,
        system_prompt: str = _DEFAULT_SYSTEM_PROMPT,
        context_window: int | None = None,
        memory_context: str | None = None,
        state_manager: StateManager | None = None,
        checkpoint_interval: int = 5,
        checkpoint_on_error: bool = True,
        checkpoint_budget_thresholds: list[float] | None = None,
        response_format_schema: dict[str, Any] | None = None,
        initial_user_content: list[ContentBlock] | None = None,
        input_handler: Callable[..., Any] | None = None,
        context_builder: Any | None = None,  # WorkingSetBuilder | None
        initial_messages: list[Message] | None = None,
        channel: ExecutionChannel | None = None,
        auto_route: bool = True,
        trace_include_prompt_snapshots: bool = False,
        trace_include_turn_content: bool = False,
        cognitive_primitives: list[str] | None = None,
        pin_budget_fraction: float = 0.5,
        tool_calling_hint: str | None = None,
        tool_calling_hints: dict[str, str] | None = None,
        event_emitter: Any = None,
        on_budget_exceeded: str = "raise",
        default_timeout_ms: int | None = None,
        default_max_tokens: int | None = None,
    ) -> None:
        if on_budget_exceeded not in ("raise", "pause"):
            raise ValueError(
                f"on_budget_exceeded must be 'raise' or 'pause', got {on_budget_exceeded!r}"
            )
        self._on_budget_exceeded = on_budget_exceeded
        self._default_timeout_ms = default_timeout_ms
        self._default_max_tokens = default_max_tokens
        self.gateway = gateway
        self.model_config = model_config
        self.tool_gateway = tool_gateway
        self.budget_tracker = budget_tracker
        self.trace_writer = trace_writer
        self.intent_classifier = intent_classifier
        self.max_turns = max_turns
        self.system_prompt = system_prompt
        self._auto_route = auto_route
        self._channel = channel

        self._trace_include_prompt_snapshots = trace_include_prompt_snapshots
        self._trace_include_turn_content = trace_include_turn_content

        from arcana.runtime.ask_user import AskUserHandler

        self._has_input_handler = input_handler is not None
        self._ask_user_handler = AskUserHandler(input_handler)
        self._initial_messages = initial_messages
        self._response_format_schema = response_format_schema
        self._initial_user_content: list[ContentBlock] | None = initial_user_content

        self._state_manager = state_manager
        self._checkpoint_interval = checkpoint_interval
        self._checkpoint_on_error = checkpoint_on_error
        self._checkpoint_budget_thresholds = checkpoint_budget_thresholds or [0.5, 0.75, 0.9]
        self._last_checkpoint_budget_ratio = 0.0

        self._lazy_registry: LazyToolRegistry | None = None
        if tool_gateway is not None:
            from arcana.tool_gateway.lazy_registry import LazyToolRegistry as _LTR

            self._lazy_registry = _LTR(tool_gateway.registry)

        if context_builder is not None:
            self._context_builder = context_builder
        else:
            from arcana.context.builder import WorkingSetBuilder
            from arcana.contracts.context import TokenBudget
            from arcana.utils.models import get_model_capabilities

            if context_window is not None:
                resolved_window = context_window
            elif (
                model_config is not None
                and isinstance(getattr(model_config, "model_id", None), str)
                and model_config.model_id
            ):
                cap_window = get_model_capabilities(model_config.model_id).context_window
                resolved_window = min(cap_window or 128_000, 200_000)
            else:
                resolved_window = 128_000

            self._context_builder = WorkingSetBuilder(
                identity=system_prompt,
                token_budget=TokenBudget(total_window=resolved_window),
                goal=None,
                gateway=gateway,
                recall_enabled="recall" in set(cognitive_primitives or ()),
            )
        self._memory_context = memory_context
        self._max_context_tokens_override: Any = None
        self._has_max_context_tokens_override: bool = False
        # Observed provider prompt_tokens / heuristic ratio for bidirectional
        # pre-flight calibration (clamped within [0.25, 2.5]).
        self._observed_token_ratio: float = 1.0
        self._last_preflight_raw_tokens: int = 0

        self._ask_user_token_cost = self._estimate_tool_tokens([self._ask_user_tool_schema()])
        self._tool_calling_hint = tool_calling_hint
        self._tool_calling_hints = dict(tool_calling_hints) if tool_calling_hints else {}

        from arcana.runtime.cognitive import CognitiveHandler

        self._cognitive_handler = CognitiveHandler(
            enabled=set(cognitive_primitives or []),
            pin_budget_fraction=pin_budget_fraction,
            total_token_window=self._context_builder.budget.total_window,
        )
        self._cognitive_token_cost = self._estimate_tool_tokens(self._cognitive_tool_schemas())
        if hasattr(self._context_builder, "set_pin_state"):
            self._context_builder.set_pin_state(self._cognitive_handler.pin_state)
        if hasattr(self._context_builder, "set_event_emitter"):
            self._context_builder.set_event_emitter(event_emitter)

        self._event_emitter = event_emitter
        self._events = _EventDispatcher(self)

        self._state: AgentState | None = None
        self._current_turn: int = 0
        self._run_log: _RunLog | None = None

    # ------------------------------------------------------------------
    # Properties & public API
    # ------------------------------------------------------------------

    @property
    def channel(self) -> ExecutionChannel | None:
        """Execution channel for Brain/Hands separation (None = direct gateway calls)."""
        return self._channel

    @property
    def final_messages(self) -> list[Message]:
        """Messages at the end of the run, including all tool interactions."""
        return self._final_messages if hasattr(self, "_final_messages") else []

    async def run(self, goal: str, *, run_id: str | None = None) -> AgentState:
        """Run to completion by consuming ``astream()``."""
        effective_run_id = run_id or str(uuid4())
        try:
            async for _event in self.astream(goal, run_id=effective_run_id):
                pass
        except asyncio.CancelledError:
            if self._state is None:
                self._state = AgentState(
                    run_id=effective_run_id, goal=goal, status=ExecutionStatus.FAILED, last_error="cancelled",
                )
            elif self._state.status not in (
                ExecutionStatus.COMPLETED, ExecutionStatus.FAILED, ExecutionStatus.PAUSED
            ):
                self._state = self._state.model_copy(
                    update={"status": ExecutionStatus.FAILED, "last_error": "cancelled"}
                )
            logger.info("ConversationAgent run cancelled for goal: %.80s", goal)
            raise
        assert self._state is not None, "astream must set _state before returning"
        return self._state

    async def astream(self, goal: str, *, run_id: str | None = None) -> AsyncGenerator[StreamEvent, None]:
        """Stream execution events. Implements the 13-step turn contract."""
        self._state = None
        effective_run_id = run_id or str(uuid4())
        if await should_direct_answer(self, goal):
            async for event in self._direct_answer(goal, run_id=effective_run_id):
                yield event
            return

        run_id = effective_run_id
        state = AgentState(run_id=run_id, goal=goal, max_steps=self.max_turns)
        turn_offset = 0
        if self._initial_messages is not None:
            messages = list(self._initial_messages)
            prior_from_msgs = self._cognitive_handler.rebuild_turn_log_from_messages(messages)
            turn_offset = max(prior_from_msgs, self._cognitive_handler.max_turn())
        else:
            messages = self._build_initial_messages(goal)
        self._context_builder.set_goal(goal)
        run_log = _RunLog(header=build_run_log_header(self, run_id))
        run_log.sync_from_messages(messages)
        if self._cognitive_handler.pin_state.entries:
            run_log.sync_pin_state(self._cognitive_handler.pin_state)
        self.set_run_log(run_log)

        active_tools, tool_token_cost = prepare_initial_tools(self, goal)
        yield self._events.emit_run_start(run_id=run_id, goal=goal)

        async for event in self._run_turn_loop(
            state=state,
            messages=messages,
            goal=goal,
            active_tools=active_tools,
            tool_token_cost=tool_token_cost,
            turn_offset=turn_offset,
            max_iterations=self.max_turns,
            is_resume=False,
            use_streaming=True,
        ):
            yield event

        assert self._state is not None
        yield self._events.emit_run_complete(run_id=run_id, state=self._state)

    # ------------------------------------------------------------------
    # Unified 13-step turn loop (shared with resume)
    # ------------------------------------------------------------------

    async def _run_turn_loop(
        self,
        *,
        state: AgentState,
        messages: list[Message],
        goal: str,
        active_tools: list[dict[str, Any]] | None,
        tool_token_cost: int,
        turn_offset: int = 0,
        max_iterations: int | None = None,
        is_resume: bool = False,
        use_streaming: bool = True,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Execute the unified 13-step conversation turn loop."""
        run_id = state.run_id
        loop_limit = self.max_turns if max_iterations is None else max_iterations
        prev_turn_step_id: str | None = None
        tracker = _ToolCallTracker.for_loop(
            messages=messages,
            is_resume=is_resume,
            has_input_handler=self._has_input_handler,
        )

        for turn_index in range(loop_limit):
            global_turn = turn_offset + turn_index
            self._current_turn = global_turn + 1
            await self._events.emit_turn_start(run_id=run_id, turn=self._current_turn)

            turn_step_id = str(uuid4())
            self._current_turn_step_id = turn_step_id
            self._prev_turn_step_id = prev_turn_step_id
            trace_ctx = TraceContext(run_id=run_id, parent_step_id=turn_step_id)
            turn_start_idx = len(messages)

            # Step 1: Turn-start budget check
            state, paused = await self._check_turn_budget(state, messages)
            if paused:
                self._state = state
                yield await self._events.emit_turn_end(
                    run_id=run_id, turn=self._current_turn, step_id=str(state.current_step), paused=True
                )
                break

            # Step 2: Context rebuild & context decision trace
            inject_memory = (not is_resume) and (turn_index == 0) and bool(self._memory_context)
            state, messages, curated, ctx_event = await self._prepare_turn_context(
                state, messages, tool_token_cost=tool_token_cost, global_turn=global_turn,
                inject_memory=inject_memory, trace_ctx=trace_ctx,
            )
            if ctx_event is not None:
                yield ctx_event

            # Step 3: Pre-flight budget affordability check (tokens, model-aware cost, time)
            config = self._resolve_model_config()
            raw_input_tokens = estimate_raw_input_tokens(curated, tool_token_cost)
            self._last_preflight_raw_tokens = raw_input_tokens
            est_input_tokens = estimate_preflight_input_tokens(
                curated, tool_token_cost, calibration_ratio=self._observed_token_ratio
            )
            state, paused = await self._check_pre_call_budget(
                state, messages, curated, tool_token_cost=tool_token_cost, turn_index=turn_index,
                model_id=config.model_id, estimated_input_tokens=est_input_tokens,
                config_max_tokens=config.max_tokens,
            )
            if paused:
                self._state = state
                yield await self._events.emit_turn_end(
                    run_id=run_id, turn=self._current_turn, step_id=str(state.current_step), paused=True
                )
                break

            # Step 3b: Build LLM request, clamp output max_tokens, and stream / generate
            budget_obj = getattr(self._context_builder, "budget", None)
            turn_base_config = config
            turn_clamp: dict[str, Any] = {}
            config = clamp_config_max_tokens(
                config, self.budget_tracker, est_input_tokens,
                max_context_tokens=budget_obj.total_window if budget_obj is not None else None,
                window_input_tokens=raw_input_tokens,
                response_reserve=budget_obj.response_reserve if budget_obj is not None else None,
                model_id=config.model_id, clamp_out=turn_clamp,
            )
            self._last_max_tokens_clamp: dict[str, Any] | None = turn_clamp or None
            emit_max_tokens_clamp_trace(
                self.trace_writer, run_id=run_id, step=state.current_step,
                clamp_info=turn_clamp, parent_step_id=turn_step_id, phase="turn",
            )
            request, turn_has_user_tools, turn_response_format = self._build_turn_llm_request(
                curated, active_tools, config
            )
            llm_box = _LLMCallBox()
            async for event in self._stream_llm_turn(
                state=state,
                request=request,
                config=config,
                trace_ctx=trace_ctx,
                turn_response_format=turn_response_format,
                use_streaming=use_streaming,
                out=llm_box,
            ):
                yield event
            assert llm_box.response is not None

            # Steps 4-6: Parse -> Immediate Usage Settlement -> Assess -> Trace
            facts = self._parse_turn(llm_box.response)
            turn_model_id = llm_box.response.model or config.model_id
            state, self._observed_token_ratio, budget_overshoot_exc = settle_turn_usage(
                state,
                facts.usage,
                budget_tracker=self.budget_tracker,
                model_id=turn_model_id,
                observed_token_ratio=self._observed_token_ratio,
                last_preflight_raw_tokens=self._last_preflight_raw_tokens,
                on_budget_exceeded=self._on_budget_exceeded,
                turn_index=turn_index,
            )
            # Commit billed usage BEFORE observer hook, yield, or tool execution
            # so cancellation inside an async llm_response hook never drops usage.
            self._state = state
            await self._emit_settled_llm_response(run_id, config, turn_model_id, facts, llm_box)
            assessment = self._assess_turn(facts, state)
            self._trace_turn(facts, assessment, state)
            yield self._events.emit_step_complete(
                run_id=run_id, step_id=str(state.current_step), content=facts.assistant_text
            )

            # Steps 7-10: Execute tools OR finalize text turn (skip if raise-mode budget exceeded)
            raw_ans = assessment.answer or facts.assistant_text or ""
            req_keys = set(self._response_format_schema.get("required") or []) if self._response_format_schema else set()
            needs_finalizer = bool(
                assessment.completed and self._response_format_schema and not turn_response_format
                and try_parse_json_object(raw_ans, required_keys=req_keys or None) is None
            )
            if budget_overshoot_exc is None and (facts.tool_calls or needs_finalizer):
                budget_overshoot_exc = check_post_turn_budget_overshoot(
                    self.budget_tracker, on_budget_exceeded=self._on_budget_exceeded,
                    turn_index=turn_index, include_tokens=True,
                )
            if budget_overshoot_exc is None and facts.tool_calls:
                tool_box = _ToolTurnBox(
                    messages=messages, active_tools=active_tools, tool_token_cost=tool_token_cost
                )
                async for event in self._execute_turn_tools(
                    state=state, facts=facts, run_id=run_id, trace_ctx=trace_ctx,
                    tracker=tracker, out=tool_box,
                ):
                    yield event
                messages, active_tools, tool_token_cost = (
                    tool_box.messages, tool_box.active_tools, tool_box.tool_token_cost
                )
            elif budget_overshoot_exc is None:
                state, messages = await self._finalize_turn_answer(
                    state=state, messages=messages, facts=facts, assessment=assessment,
                    curated=request.messages, config=turn_base_config, trace_ctx=trace_ctx,
                    turn_has_user_tools=turn_has_user_tools,
                )
                budget_overshoot_exc = check_post_turn_budget_overshoot(
                    self.budget_tracker, on_budget_exceeded=self._on_budget_exceeded, turn_index=turn_index
                )

            # Steps 11-12: Increment step, emit TURN_END, record recall log, raise overshoot
            state = state.increment_step()
            turn_cost = facts.usage.cost_for_model(turn_model_id) if facts.usage else 0.0
            self._state = state
            overshot = budget_overshoot_exc is not None
            yield await self._events.emit_turn_end(
                run_id=run_id, turn=self._current_turn, step_id=str(state.current_step),
                turn_tokens=facts.usage.total_tokens if facts.usage else 0,
                turn_cost_usd=turn_cost,
                tool_calls_made=0 if overshot else len(facts.tool_calls or ()),
                completed=False if overshot else assessment.completed,
                failed=True if overshot else assessment.failed,
            )
            self._record_turn_recall_log(messages, turn_start_idx, facts)

            if budget_overshoot_exc is not None:
                raise budget_overshoot_exc

            # Step 13: Periodic / error / budget checkpointing
            state = await self._maybe_save_periodic_checkpoint(state, messages, assessment)
            prev_turn_step_id = turn_step_id
            if assessment.completed or assessment.failed:
                break

        if state.status not in (
            ExecutionStatus.COMPLETED,
            ExecutionStatus.FAILED,
            ExecutionStatus.PAUSED,
        ):
            state = state.model_copy(
                update={
                    "status": ExecutionStatus.FAILED,
                    "last_error": f"max_turns ({state.max_steps or self.max_turns}) exhausted",
                }
            )

        self._final_messages = messages
        self._state = state

    # ------------------------------------------------------------------
    # Turn-loop phase methods
    # ------------------------------------------------------------------

    async def _check_turn_budget(
        self, state: AgentState, messages: list[Message]
    ) -> tuple[AgentState, bool]:
        """Step 1: Verify budget before building turn context."""
        if not self.budget_tracker:
            return state, False
        try:
            self.budget_tracker.check_budget()
        except BudgetExceededError as exc:
            if self._on_budget_exceeded != "pause":
                raise
            return await self._pause_for_budget(state, messages, exc), True
        return state, False

    async def _prepare_turn_context(
        self,
        state: AgentState,
        messages: list[Message],
        *,
        tool_token_cost: int,
        global_turn: int,
        inject_memory: bool,
        trace_ctx: TraceContext,
    ) -> tuple[AgentState, list[Message], list[Message], StreamEvent | None]:
        """Step 2: Rebuild curated context, account for compression usage, trace decision."""
        mem = self._memory_context if inject_memory else None
        if hasattr(self._context_builder, "abuild_conversation_context"):
            abuild = self._context_builder.abuild_conversation_context
            abuild_kwargs: dict[str, Any] = {
                "memory_context": mem,
                "tool_token_estimate": tool_token_cost,
                "turn": global_turn,
                "trace_ctx": trace_ctx,
            }
            try:
                sig = inspect.signature(abuild)
                has_varkw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
                if self.budget_tracker is not None and (
                    "budget_tracker" in sig.parameters or has_varkw
                ):
                    abuild_kwargs["budget_tracker"] = self.budget_tracker
                if "token_calibration_ratio" in sig.parameters or has_varkw:
                    abuild_kwargs["token_calibration_ratio"] = self._observed_token_ratio
            except (TypeError, ValueError):
                if self.budget_tracker is not None:
                    abuild_kwargs["budget_tracker"] = self.budget_tracker
            try:
                curated = await abuild(messages, **abuild_kwargs)
            finally:
                # Commit compression usage immediately so pre-flight errors never drop it.
                state = drain_compression_usages(self._context_builder, state, self.budget_tracker)
                self._state = state
        else:
            curated = self._context_builder.build_conversation_context(
                messages, memory_context=mem, tool_token_estimate=tool_token_cost, turn=global_turn
            )

        if inject_memory:
            messages = curated[:]
            if self._run_log is not None:
                rebuilt_log = _RunLog(header=self._run_log.header)
                rebuilt_log.sync_from_messages(messages)
                if self._cognitive_handler.pin_state.entries:
                    rebuilt_log.sync_pin_state(self._cognitive_handler.pin_state)
                self.set_run_log(rebuilt_log)

        if self._run_log is not None:
            self._run_log.with_skills_loaded(self._collect_loaded_skills())
            if hasattr(self._context_builder, "export_compactions"):
                comp_state = self._context_builder.export_compactions()
                if isinstance(comp_state, dict):
                    self._run_log.sync_compactions(comp_state, turn=self._current_turn)

        ctx_event: StreamEvent | None = None
        if getattr(self._context_builder, "last_report", None):
            ctx_report = self._context_builder.last_report
            if self._lazy_registry:
                tools_loaded = (
                    self._lazy_registry.loaded_count
                    if hasattr(self._lazy_registry, "loaded_count")
                    else len(self._lazy_registry.to_openai_tools() or [])
                )
                tools_available = (
                    self._lazy_registry.total_count
                    if hasattr(self._lazy_registry, "total_count")
                    else (
                        len(self._lazy_registry._registry.list_tools())
                        if hasattr(self._lazy_registry, "_registry")
                        else 0
                    )
                )
                ctx_report = ctx_report.model_copy(
                    update={"tools_loaded": tools_loaded, "tools_available": tools_available}
                )
            state = state.model_copy(update={"last_context_report": ctx_report})
            ctx_event = self._events.emit_context_report(
                run_id=state.run_id, step_id=str(state.current_step), ctx_report=ctx_report
            )

        self._emit_context_decision_event(state)
        return state, messages, curated, ctx_event

    async def _check_pre_call_budget(
        self,
        state: AgentState,
        messages: list[Message],
        curated: list[Message],
        *,
        tool_token_cost: int,
        turn_index: int,
        model_id: str | None = None,
        estimated_input_tokens: int | None = None,
        config_max_tokens: int = _MIN_CLAMPED_OUTPUT_TOKENS,
    ) -> tuple[AgentState, bool]:
        """Step 3: Check pre-flight budget (tokens, model-aware cost, time) and consume iteration."""
        if not self.budget_tracker:
            return state, False
        est = (
            estimated_input_tokens
            if estimated_input_tokens is not None
            else estimate_preflight_input_tokens(curated, tool_token_cost, calibration_ratio=self._observed_token_ratio)
        )
        tiny_turn0 = _is_tiny_turn0_token_cap(self.budget_tracker, turn_index=turn_index)
        reserved_out = 0 if tiny_turn0 else min(max(1, config_max_tokens), _MIN_CLAMPED_OUTPUT_TOKENS)
        try:
            run_preflight_budget_check(
                self.budget_tracker, est, reserved_output_tokens=reserved_out,
                model_id=model_id, enforce_tokens=not tiny_turn0,
            )
        except BudgetExceededError as pre_exc:
            if self._on_budget_exceeded != "pause":
                raise
            return await self._pause_for_budget(state, messages, pre_exc), True
        self.budget_tracker.consume_iteration()
        return state, False

    def _build_turn_llm_request(
        self,
        curated: list[Message],
        active_tools: list[dict[str, Any]] | None,
        config: ModelConfig,
    ) -> tuple[LLMRequest, bool, dict[str, Any] | None]:
        """Assemble the turn's ``LLMRequest`` with optional tool-calling hint & schema."""
        prompt_messages = self._maybe_inject_tool_calling_hint(curated, active_tools, config)
        turn_has_user_tools = any(
            (t.get("function") or {}).get("name") != ASK_USER_TOOL_NAME
            for t in (active_tools or [])
            if isinstance(t, dict)
        )
        turn_response_format = (
            None
            if (self._response_format_schema is not None and turn_has_user_tools)
            else self._response_format_schema
        )
        request = LLMRequest(
            messages=prompt_messages, tools=active_tools, response_format=turn_response_format
        )
        return request, turn_has_user_tools, turn_response_format

    async def _stream_llm_turn(
        self,
        *,
        state: AgentState,
        request: LLMRequest,
        config: ModelConfig,
        trace_ctx: TraceContext,
        turn_response_format: dict[str, Any] | None,
        use_streaming: bool,
        out: _LLMCallBox,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Step 3b: Emit snapshots/hooks, invoke gateway (stream or generate), normalize usage."""
        run_id = state.run_id
        self._emit_prompt_snapshot_event(state, request, config)
        await self._events.emit_llm_request(
            run_id=run_id,
            turn=self._current_turn,
            provider=config.provider,
            model=config.model_id,
            request_digest=canonical_hash(request),
        )
        llm_start = time.monotonic()

        response: LLMResponse
        try:
            if turn_response_format or not use_streaming:
                response = await self.gateway.generate(
                    request=request, config=config, trace_ctx=trace_ctx
                )
                if response.content:
                    yield self._events.emit_llm_chunk(
                        run_id=run_id, step_id=str(state.current_step), content=response.content
                    )
            else:
                try:
                    from arcana.runtime.stream_accumulator import StreamAccumulator

                    acc = StreamAccumulator(model=config.model_id)
                    stream_source = self.gateway.stream(
                        request=request, config=config, trace_ctx=trace_ctx
                    )
                    if inspect.isawaitable(stream_source):
                        stream_source = await stream_source

                    async for chunk in stream_source:
                        acc.feed(chunk)
                        if chunk.type == "text_delta" and chunk.text:
                            yield self._events.emit_llm_chunk(
                                run_id=run_id,
                                step_id=str(state.current_step),
                                content=chunk.text,
                            )
                        elif chunk.type == "thinking_delta" and chunk.thinking:
                            yield self._events.emit_llm_thinking(
                                run_id=run_id,
                                step_id=str(state.current_step),
                                thinking=chunk.thinking,
                            )
                    response = acc.to_response()
                except (AttributeError, TypeError, NotImplementedError):
                    response = await self.gateway.generate(
                        request=request, config=config, trace_ctx=trace_ctx
                    )
        except Exception as exc:
            await self._events.emit_llm_response(
                run_id=run_id,
                turn=self._current_turn,
                provider=config.provider,
                model=config.model_id,
                latency_ms=int((time.monotonic() - llm_start) * 1000),
                success=False,
                error=str(exc),
            )
            raise

        response = normalize_zero_usage_response(response)
        out.response = response
        out.latency_ms = int((time.monotonic() - llm_start) * 1000)

    async def _emit_settled_llm_response(
        self, run_id: str, config: ModelConfig, model_id: str, facts: TurnFacts, llm_box: _LLMCallBox
    ) -> None:
        await self._events.emit_llm_response(
            run_id=run_id, turn=self._current_turn, provider=config.provider, model=model_id,
            total_tokens=facts.usage.total_tokens if facts.usage else 0,
            cached_tokens=facts.usage.cached_tokens if facts.usage else None,
            latency_ms=llm_box.latency_ms,
            finish_reason=(llm_box.response.finish_reason or "") if llm_box.response else "",
            success=True,
        )

    async def _execute_turn_tools(
        self,
        *,
        state: AgentState,
        facts: TurnFacts,
        run_id: str,
        trace_ctx: TraceContext,
        tracker: _ToolCallTracker,
        out: _ToolTurnBox,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Steps 7a-10b: Delegate turn tool execution, events, diagnosis & circuit breaking."""
        async for event in run_turn_tools(
            self,
            state=state,
            facts=facts,
            run_id=run_id,
            trace_ctx=trace_ctx,
            tracker=tracker,
            out=out,
        ):
            yield event

    async def _finalize_turn_answer(
        self,
        *,
        state: AgentState,
        messages: list[Message],
        facts: TurnFacts,
        assessment: TurnAssessment,
        curated: list[Message],
        config: ModelConfig,
        trace_ctx: TraceContext,
        turn_has_user_tools: bool,
    ) -> tuple[AgentState, list[Message]]:
        """Steps 7b-7d: Handle completed, failed, or intermediate text-only turns."""
        if assessment.completed:
            answer = (assessment.answer or facts.assistant_text or "").strip()
            if self._response_format_schema is not None and turn_has_user_tools:
                answer, state = await self._finalize_structured_output(
                    answer=answer,
                    curated=curated,
                    config=config,
                    trace_ctx=trace_ctx,
                    state=state,
                )
            state = state.model_copy(
                update={
                    "status": ExecutionStatus.COMPLETED,
                    "working_memory": {**state.working_memory, "answer": answer},
                    "last_error": None,
                }
            )
        elif assessment.failed:
            state = state.model_copy(
                update={
                    "status": ExecutionStatus.FAILED,
                    "last_error": assessment.completion_reason,
                }
            )
        elif facts.assistant_text:
            messages.append(Message(role=MessageRole.ASSISTANT, content=facts.assistant_text))
        return state, messages

    async def _finalize_structured_output(
        self,
        *,
        answer: str,
        curated: list[Message],
        config: ModelConfig,
        trace_ctx: Any,
        state: AgentState,
    ) -> tuple[str, AgentState]:
        """Format a verified answer into ``_response_format_schema`` on a tools=None turn."""
        assert self._response_format_schema is not None
        required_keys = set(self._response_format_schema.get("required") or [])
        if try_parse_json_object(answer, required_keys=required_keys or None) is not None:
            return answer, state

        fmt_messages = [
            *curated,
            Message(role=MessageRole.ASSISTANT, content=answer),
            Message(
                role=MessageRole.USER,
                content=(
                    "Format your verified answer above strictly as a single valid "
                    "JSON object matching the required schema. Populate every field "
                    "only from observed tool results and facts above; never invent "
                    "placeholder values."
                ),
            ),
        ]
        fmt_raw = estimate_raw_input_tokens(fmt_messages, 0)
        fmt_in = estimate_preflight_input_tokens(fmt_messages, 0, calibration_ratio=self._observed_token_ratio)
        if self.budget_tracker and self._on_budget_exceeded == "raise":
            run_preflight_budget_check(
                self.budget_tracker, fmt_in,
                reserved_output_tokens=min(config.max_tokens, _MIN_CLAMPED_OUTPUT_TOKENS),
                model_id=config.model_id, enforce_tokens=True, cost_label="structured-output finalizer",
            )
        fmt_b = getattr(self._context_builder, "budget", None)
        fmt_clamp: dict[str, Any] = {}
        fmt_config = clamp_config_max_tokens(
            config, self.budget_tracker, fmt_in,
            max_context_tokens=fmt_b.total_window if fmt_b is not None else None,
            window_input_tokens=fmt_raw, response_reserve=fmt_b.response_reserve if fmt_b is not None else None,
            model_id=config.model_id, clamp_out=fmt_clamp,
        )
        emit_max_tokens_clamp_trace(
            self.trace_writer, run_id=state.run_id, step=state.current_step,
            clamp_info=fmt_clamp, parent_step_id=self._current_turn_step_id, phase="structured_output_finalizer",
        )
        fmt_response = await self.gateway.generate(
            request=LLMRequest(
                messages=fmt_messages, tools=None, response_format=self._response_format_schema
            ),
            config=fmt_config,
            trace_ctx=trace_ctx,
        )
        if fmt_response.usage:
            fmt_model_id = fmt_response.model or fmt_config.model_id
            fmt_cost = fmt_response.usage.cost_for_model(fmt_model_id)
            state = state.model_copy(update={
                "tokens_used": state.tokens_used + fmt_response.usage.total_tokens,
                "cost_usd": state.cost_usd + fmt_cost,
            })
            if self.budget_tracker:
                self.budget_tracker.add_usage(fmt_response.usage, model_id=fmt_model_id)
            self._state = state
        if fmt_response.content:
            answer = fmt_response.content.strip()
        return answer, state

    def _record_turn_usage(
        self, state: AgentState, facts: TurnFacts, *, model_id: str | None = None
    ) -> tuple[AgentState, BudgetExceededError | None]:
        """Increment step and settle usage via ``settle_turn_usage`` (back-compat helper)."""
        state = state.increment_step()
        state, self._observed_token_ratio, overshoot_exc = settle_turn_usage(
            state, facts.usage, budget_tracker=self.budget_tracker, model_id=model_id,
            observed_token_ratio=self._observed_token_ratio,
            last_preflight_raw_tokens=self._last_preflight_raw_tokens,
            on_budget_exceeded=self._on_budget_exceeded,
        )
        return state, overshoot_exc

    def _record_turn_recall_log(
        self, messages: list[Message], turn_start_idx: int, facts: TurnFacts
    ) -> None:
        """Stamp ``_turn`` / ``_origin_index`` on turn messages and append into ``_RunLog``."""
        for msg_idx in range(turn_start_idx, len(messages)):
            if messages[msg_idx]._turn is None:
                messages[msg_idx]._turn = self._current_turn
            if messages[msg_idx]._origin_index is None:
                messages[msg_idx]._origin_index = msg_idx

        if self._run_log is not None:
            self._run_log.sync_from_messages(messages)
            if turn_start_idx >= len(messages) and facts.assistant_text:
                self._cognitive_handler.record_turn(
                    self._current_turn,
                    [{"role": "assistant", "content": facts.assistant_text}],
                )
            return

        turn_messages: list[dict[str, Any]] = []
        for m in messages[turn_start_idx:]:
            d = m.model_dump()
            if m._verbatim_content is not None:
                d["content"] = m._verbatim_content
            turn_messages.append(d)
        if not turn_messages and facts.assistant_text:
            turn_messages = [{"role": "assistant", "content": facts.assistant_text}]
        self._cognitive_handler.record_turn(self._current_turn, turn_messages)

    async def _maybe_save_periodic_checkpoint(
        self, state: AgentState, messages: list[Message], assessment: TurnAssessment
    ) -> AgentState:
        """Step 13: Persist checkpoint when interval / error / budget threshold fires."""
        if not self._state_manager:
            return state
        reason = self._should_checkpoint(state, assessment)
        if not reason:
            return state

        ckpt_wm = sync_checkpoint_working_memory(
            self,
            state.working_memory,
            messages=messages,
            run_id=state.run_id,
        )

        state = state.model_copy(
            update={"messages": serialize_messages(messages), "working_memory": ckpt_wm}
        )
        await self._state_manager.checkpoint(state, TraceContext(run_id=state.run_id), reason=reason)
        return state

    # ------------------------------------------------------------------
    # Message building & model config helpers
    # ------------------------------------------------------------------

    def _build_initial_messages(self, goal: str) -> list[Message]:
        """Build the initial message list: system + user goal (or multimodal blocks)."""
        msgs: list[Message] = []
        if self.system_prompt:
            msgs.append(Message(role=MessageRole.SYSTEM, content=self.system_prompt))
        user_content: str | list[ContentBlock] = (
            self._initial_user_content if self._initial_user_content else goal
        )
        msgs.append(Message(role=MessageRole.USER, content=user_content))
        return msgs

    def _get_current_tools(self) -> list[dict[str, Any]] | None:
        """Get tool schemas in OpenAI format from ToolGateway + built-ins."""
        tool_defs: list[dict[str, Any]] = []
        if self.tool_gateway:
            tool_defs = self.tool_gateway.registry.to_openai_tools()
        tool_defs.append(self._ask_user_tool_schema())
        tool_defs.extend(self._cognitive_tool_schemas())
        return tool_defs if tool_defs else None

    def _get_tool_names(self) -> list[str]:
        return self.tool_gateway.registry.list_tools() if self.tool_gateway else []

    def _maybe_inject_tool_calling_hint(
        self, messages: list[Message], active_tools: list[dict[str, Any]] | None, config: ModelConfig
    ) -> list[Message]:
        return inject_tool_calling_hint(
            messages,
            active_tools,
            provider=config.provider,
            default_hint=self._tool_calling_hint,
            provider_hints=self._tool_calling_hints,
        )

    def _resolve_model_config(self) -> ModelConfig:
        """Return the ``ModelConfig`` to use for LLM calls."""
        return resolve_agent_model_config(self)

    # ------------------------------------------------------------------
    # Delegating compatibility facades (preserve direct test call sites)
    # ------------------------------------------------------------------

    async def _emit_lifecycle(self, event: str, payload: Any) -> None:
        await self._events.emit_lifecycle(event, payload)

    @staticmethod
    def _seed_seen_tool_calls(messages: list[Message]) -> dict[tuple[str, str], dict[str, Any]]:
        return seed_seen_tool_calls(messages)

    @staticmethod
    def _parse_turn(response: object) -> TurnFacts:
        return parse_turn(response)

    @staticmethod
    def _assess_turn(facts: TurnFacts, state: AgentState) -> TurnAssessment:
        return assess_turn(facts, state)

    async def _execute_tools(
        self, tool_calls: list[ToolCallRequest], run_id: str = "", trace_ctx: Any = None
    ) -> tuple[list[ToolResult], list[StreamEvent]]:
        return await execute_tools(self, tool_calls, run_id=run_id, trace_ctx=trace_ctx)

    def _handle_cognitive_tool_call(self, tc: ToolCallRequest, *, run_id: str) -> ToolResult:
        return handle_cognitive_tool_call(self, tc, run_id=run_id)

    def _add_tool_messages(
        self, messages: list[Message], facts: TurnFacts, results: list[ToolResult]
    ) -> list[Message]:
        return add_tool_messages(self, messages, facts, results)

    @staticmethod
    def _ask_user_tool_schema() -> dict[str, object]:
        return ask_user_tool_schema()

    def _cognitive_tool_schemas(self) -> list[dict[str, Any]]:
        return cognitive_tool_schemas(self._cognitive_handler)

    @staticmethod
    def _estimate_tool_tokens(tools: list[dict[str, object]] | None) -> int:
        return estimate_tool_tokens(tools)

    def _diagnose_tool_failure(self, result: ToolResult) -> str:
        return diagnose_tool_failure(self, result)

    def _should_checkpoint(self, state: AgentState, assessment: TurnAssessment) -> str | None:
        return should_checkpoint(self, state, assessment)

    async def _pause_for_budget(
        self, state: AgentState, messages: list[Message], exc: BudgetExceededError
    ) -> AgentState:
        return await pause_for_budget(self, state, messages, exc)

    async def resume(self, run_id: str, *, max_turns: int | None = None) -> AgentState:
        """Resume execution from the latest checkpoint for a run."""
        return await resume_conversation(self, run_id, max_turns=max_turns)

    def _trace_turn(self, facts: TurnFacts, assessment: TurnAssessment, state: AgentState) -> None:
        self._events.emit_turn_event(facts, assessment, state)

    def _turn_trace_metadata(
        self, facts: TurnFacts, assessment: TurnAssessment, state: AgentState
    ) -> dict[str, Any]:
        return turn_trace_metadata(
            facts, assessment, state, include_turn_content=self._trace_include_turn_content
        )

    @staticmethod
    def _digest_text(value: str | None) -> str | None:
        return digest_text(value)

    @classmethod
    def _minimized_turn_facts(cls, facts: TurnFacts) -> dict[str, Any]:
        return minimized_turn_facts(facts)

    @classmethod
    def _minimized_turn_assessment(cls, assessment: TurnAssessment) -> dict[str, Any]:
        return minimized_turn_assessment(assessment)

    def _emit_context_decision_event(self, state: AgentState) -> None:
        self._events.emit_context_decision_event(state)

    def _emit_prompt_snapshot_event(self, state: AgentState, request: LLMRequest, config: ModelConfig) -> None:
        self._events.emit_prompt_snapshot_event(state, request, config)

    def _emit_cognitive_primitive_event(
        self, *, run_id: str, primitive: str, args: dict[str, Any], result: dict[str, Any]
    ) -> None:
        self._events.emit_cognitive_primitive_event(run_id=run_id, primitive=primitive, args=args, result=result)

    def _can_use_direct_answer(self, available_tools: list[str] | None) -> bool:
        return can_use_direct_answer(self, available_tools)

    async def _direct_answer(self, goal: str, *, run_id: str | None = None) -> AsyncGenerator[StreamEvent, None]:
        async for event in run_direct_answer_stream(self, goal, run_id=run_id):
            yield event
