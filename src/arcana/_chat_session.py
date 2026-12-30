"""Internal module for ChatSession, ChatResponse, and _PoolTaggedTraceWriter.

Extracted from ``arcana.runtime_core`` to keep the runtime module maintainable.
Public callers should continue importing ``ChatSession`` and ``ChatResponse``
from ``arcana`` or ``arcana.runtime_core``.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncGenerator, Callable
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from pydantic import BaseModel, Field

from arcana.contracts.lifecycle import RunEndStats
from arcana.contracts.streaming import StreamEvent

if TYPE_CHECKING:
    from arcana._config import Budget
    from arcana.contracts.llm import Message
    from arcana.runtime_core import Runtime


def _invoke_astream(agent: Any, message: str, *, run_id: str) -> AsyncGenerator[StreamEvent, None]:
    """Call ``agent.astream(message, run_id=run_id)`` with fallback for 1-arg test doubles."""
    astream_fn = agent.astream
    try:
        sig = inspect.signature(astream_fn)
        accepts_run_id = "run_id" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_run_id = True
    if accepts_run_id:
        return cast(AsyncGenerator[StreamEvent, None], astream_fn(message, run_id=run_id))
    return cast(AsyncGenerator[StreamEvent, None], astream_fn(message))


class ChatResponse(BaseModel):
    """Response from a single chat turn."""

    content: str = ""
    tool_calls_made: int = 0
    tokens_used: int = 0
    cost_usd: float = 0.0
    context_report: Any = None  # ContextReport | None
    run_id: str | None = None
    parsed: Any = None
    stop_reason: str | None = None
    rejected_tools: list[dict[str, Any]] = Field(default_factory=list)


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
        _authority: Any = None,  # Internal _Authority envelope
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
        # Internal unified _Authority envelope (when passed directly or attached by AgentPool)
        self._authority: Any = _authority
        if _authority is not None:
            self._extra_trace_metadata = dict(_authority.trace_tags)
            if _extra_trace_metadata:
                for k, v in _extra_trace_metadata.items():
                    self._extra_trace_metadata.setdefault(k, v)
            self._permission_policy = _authority.effective_policy
            self._confirmation_callback = _authority.approval_callback
            if _budget_tracker is None and _authority.budget is not None:
                _budget_tracker = _authority.budget
        else:
            # Extra trace correlation metadata (empty for plain sessions; the
            # experimental subagent service stamps bundle_id / delegated_by_run_id)
            self._extra_trace_metadata = dict(_extra_trace_metadata or {})
            # Optional per-session permission policy + approval handler, applied to
            # the per-session tool gateway (used by the experimental subagent
            # service to narrow a subagent's authority and gate high-authority
            # tools behind approval). None = no policy / legacy behavior.
            self._permission_policy = _permission_policy
            self._confirmation_callback = _confirmation_callback
        # run_id of the most recent send()/stream(); internal only -- read by
        # the experimental subagent service for delegation/trace correlation.
        self._last_run_id = ""

        # Persistent state across send() calls
        from arcana.contracts.cognitive import PinState
        from arcana.contracts.llm import Message, MessageRole

        self._messages: list[Message] = [
            Message(role=MessageRole.SYSTEM, content=self._system_prompt),
        ]
        # Session-local cognitive state persisted across send()/stream() calls
        # so turn numbering stays monotonic, recall(turn=1) always resolves to
        # the true earlier turn (even after max_history trimming), and pins
        # survive across sends without leaking across pool agents.
        self._pin_state: PinState = PinState()
        self._session_turn_log: dict[int, list[dict[str, Any]]] = {}
        self._next_turn_offset: int = 0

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
        response_format: type[BaseModel] | None = None,
        on_parse_error: Callable[[str, Exception], Any] | None = None,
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
            response_format: Optional Pydantic model class for structured
                output. When provided, its JSON schema is passed via
                ``RunOptions`` and the final answer is parsed into
                ``ChatResponse.parsed``.
            on_parse_error: Optional sync or async callback
                ``(raw_string, error) -> BaseModel | dict | None`` invoked
                when structured-output validation fails.

        Returns:
            ChatResponse with the agent's reply, usage metrics, ``run_id``,
            ``parsed`` model (when ``response_format`` is set),
            ``stop_reason``, and any ``rejected_tools`` from confirmation
            denials during the turn.
        """
        from arcana.contracts.llm import Message, MessageRole
        from arcana.contracts.streaming import StreamEventType

        # 1. Append user message to persistent history
        if images:
            from arcana._content import build_content_blocks

            content_blocks = build_content_blocks(message, images)
            user_message = Message(role=MessageRole.USER, content=content_blocks)
        else:
            user_message = Message(role=MessageRole.USER, content=message)
        self._messages.append(user_message)
        self._turn_count += 1

        # Mint one canonical run_id for this chat turn so outer lifecycle
        # hooks (run_start/run_end/error), inner turn/llm/tool events, traces,
        # stream events, and ChatResponse.run_id all share a single UUID.
        turn_run_id = str(uuid4())
        events = self._runtime._events

        agent: Any = None
        rolled_up = False
        try:
            await events.emit_run_start(run_id=turn_run_id, goal=message)
            # 2. Build ConversationAgent for this send()
            response_format_schema: dict[str, Any] | None = (
                response_format.model_json_schema()
                if response_format is not None
                else None
            )
            agent = self._build_agent(
                message,
                response_format_schema=response_format_schema,
            )

            # 3. Run agent (consume all stream events)
            tool_calls_made = 0
            rejected_tools: list[dict[str, Any]] = []
            run_complete_status: str | None = None
            stream_run_id: str | None = None
            async for event in _invoke_astream(agent, message, run_id=turn_run_id):
                if event.run_id and stream_run_id is None:
                    stream_run_id = event.run_id
                if event.event_type == StreamEventType.TOOL_END:
                    tool_calls_made += 1
                elif event.event_type == StreamEventType.TOOL_RESULT and isinstance(
                    event.tool_result_data, dict
                ):
                    err = event.tool_result_data.get("error")
                    if (
                        isinstance(err, dict)
                        and err.get("code") == "CONFIRMATION_REJECTED"
                    ):
                        rejected_tools.append(
                            {
                                "tool": str(
                                    event.tool_result_data.get("name")
                                    or event.tool_name
                                    or ""
                                ),
                                "code": "CONFIRMATION_REJECTED",
                                "message": str(err.get("message") or ""),
                            }
                        )
                elif event.event_type == StreamEventType.RUN_COMPLETE:
                    if event.status is not None:
                        run_complete_status = event.status
                    if event.run_id:
                        stream_run_id = event.run_id

            # 4. Extract results from agent state
            state = agent._state
            turn_tokens = state.tokens_used if state else 0
            turn_cost = state.cost_usd if state else 0.0
            answer = state.working_memory.get("answer", "") if state else ""
            raw_state_run_id = state.run_id if state else None
            resolved_run_id: str | None = (
                raw_state_run_id
                if isinstance(raw_state_run_id, str) and raw_state_run_id
                else (stream_run_id or turn_run_id)
            )
            self._last_run_id = resolved_run_id or turn_run_id

            stop_reason: str | None = None
            if state is not None:
                raw_status = getattr(getattr(state, "status", None), "value", None)
                status_val = raw_status if isinstance(raw_status, str) else None
                if (
                    status_val == "failed"
                    and isinstance(state.last_error, str)
                    and "max_turns" in state.last_error
                ):
                    stop_reason = "max_turns"
                elif status_val is not None:
                    stop_reason = status_val
            if stop_reason is None and run_complete_status is not None:
                stop_reason = run_complete_status

            parsed_model: Any = None
            if response_format is not None and (
                state is None or state.status.value == "completed"
            ):
                from arcana.runtime._structured_output import (
                    validate_structured_output,
                )

                outcome = await validate_structured_output(
                    answer,
                    response_format,
                    on_parse_error=on_parse_error,
                )
                if outcome.ok:
                    parsed_model = outcome.model
                else:
                    parsed_model = None
                    stop_reason = "failed"

            # 5. Update persistent state from agent's final messages & cognitive log.
            # Commit pins alongside committed messages so conversation history and
            # PinState stay truthful (both are rolled back on raised exceptions).
            self._messages = agent.final_messages
            self._sync_cognitive_state_from_agent(agent, answer=answer)

            self._total_tokens += turn_tokens
            self._total_cost_usd += turn_cost
            if hasattr(self._runtime, "_record_usage") and callable(
                self._runtime._record_usage
            ):
                self._runtime._record_usage(turn_tokens, turn_cost)
            rolled_up = True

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
                run_id=resolved_run_id,
                parsed=parsed_model,
                stop_reason=stop_reason,
                rejected_tools=rejected_tools,
            )
        except (asyncio.CancelledError, KeyboardInterrupt, Exception) as exc:
            # Roll up any partial spend that occurred before failure or
            # cancellation so Runtime cumulative totals stay faithful to
            # provider billing.
            if not rolled_up and agent is not None:
                partial_state = getattr(agent, "_state", None)
                if partial_state is not None:
                    p_tok = getattr(partial_state, "tokens_used", 0)
                    p_cost = getattr(partial_state, "cost_usd", 0.0)
                    if (
                        isinstance(p_tok, int)
                        and not isinstance(p_tok, bool)
                        and isinstance(p_cost, (int, float))
                        and not isinstance(p_cost, bool)
                    ):
                        self._total_tokens += p_tok
                        self._total_cost_usd += float(p_cost)
                        if hasattr(self._runtime, "_record_usage") and callable(
                            self._runtime._record_usage
                        ):
                            self._runtime._record_usage(p_tok, float(p_cost))
                        rolled_up = True
            # Roll back the user message and turn counter incremented in step 1.
            # The agent works on a copy of the history, so on failure or
            # cancellation the only mutation to persistent history is that
            # message -- leaving it would dangle an unanswered user turn.
            if self._messages and self._messages[-1] is user_message:
                self._messages.pop()
                self._turn_count = max(0, self._turn_count - 1)
            await events.emit_run_error(run_id=turn_run_id, error=exc)
            raise

        await events.emit_run_end(
            run_id=turn_run_id,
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
        from arcana.contracts.streaming import StreamEventType

        # 1. Append user message to persistent history
        user_message = Message(role=MessageRole.USER, content=message)
        self._messages.append(user_message)
        self._turn_count += 1

        turn_run_id = str(uuid4())
        events = self._runtime._events

        # 2. Build ConversationAgent for this send
        agent: Any = None
        last_complete: StreamEvent | None = None
        committed = False
        rolled_up = False

        async def _commit_stream_turn() -> None:
            nonlocal committed, rolled_up
            if committed:
                return
            state = getattr(agent, "_state", None) if agent is not None else None
            turn_tokens = state.tokens_used if state else 0
            turn_cost = state.cost_usd if state else 0.0
            self._last_run_id = (state.run_id if state else None) or turn_run_id

            if agent is not None:
                final_msgs = getattr(agent, "final_messages", None)
                if final_msgs:
                    self._messages = final_msgs
                answer = (
                    state.working_memory.get("answer", "")
                    if state
                    else (last_complete.content or "" if last_complete else "")
                )
                self._sync_cognitive_state_from_agent(agent, answer=answer)
            else:
                answer = last_complete.content or "" if last_complete else ""

            if not rolled_up:
                self._total_tokens += turn_tokens
                self._total_cost_usd += turn_cost
                if hasattr(self._runtime, "_record_usage") and callable(
                    self._runtime._record_usage
                ):
                    self._runtime._record_usage(turn_tokens, turn_cost)
                rolled_up = True

            self._trim_history()
            committed = True

            response = ChatResponse(
                content=answer,
                tokens_used=turn_tokens,
                cost_usd=turn_cost,
                context_report=state.last_context_report if state else None,
                run_id=self._last_run_id,
                stop_reason=(
                    state.status.value
                    if state is not None and getattr(state, "status", None) is not None
                    else (last_complete.status if last_complete else None)
                ),
            )
            await events.emit_run_end(
                run_id=turn_run_id,
                result=response,
                stats=RunEndStats(
                    total_turns=state.current_step if state else 0,
                    total_tokens=turn_tokens,
                    total_cost_usd=turn_cost,
                ),
            )

        # 3. Stream events from agent. Same rollback as send(): the agent
        # works on a copy of the history, so an abort mid-stream — error,
        # cancellation, or the consumer closing the generator before
        # completion — leaves exactly one mutation, the appended user
        # message. Roll it back so it cannot dangle unanswered. If the
        # consumer closes immediately after receiving RUN_COMPLETE, commit
        # the completed turn and emit run_end.
        try:
            await events.emit_run_start(run_id=turn_run_id, goal=message)
            agent = self._build_agent(message)
            async for event in _invoke_astream(agent, message, run_id=turn_run_id):
                if event.event_type == StreamEventType.RUN_COMPLETE:
                    last_complete = event
                yield event
        except GeneratorExit:
            if last_complete is not None:
                await _commit_stream_turn()
                raise
            # Consumer closed the generator BEFORE completion: roll back unanswered turn
            # and record partial usage, without emitting an error event.
            if not rolled_up and agent is not None:
                partial_state = getattr(agent, "_state", None)
                if partial_state is not None:
                    p_tok = getattr(partial_state, "tokens_used", 0)
                    p_cost = getattr(partial_state, "cost_usd", 0.0)
                    if (
                        isinstance(p_tok, int)
                        and not isinstance(p_tok, bool)
                        and isinstance(p_cost, (int, float))
                        and not isinstance(p_cost, bool)
                    ):
                        self._total_tokens += p_tok
                        self._total_cost_usd += float(p_cost)
                        if hasattr(self._runtime, "_record_usage") and callable(
                            self._runtime._record_usage
                        ):
                            self._runtime._record_usage(p_tok, float(p_cost))
                        rolled_up = True
            if self._messages and self._messages[-1] is user_message:
                self._messages.pop()
                self._turn_count = max(0, self._turn_count - 1)
            raise
        except (asyncio.CancelledError, KeyboardInterrupt, Exception) as exc:
            if not rolled_up and agent is not None:
                partial_state = getattr(agent, "_state", None)
                if partial_state is not None:
                    p_tok = getattr(partial_state, "tokens_used", 0)
                    p_cost = getattr(partial_state, "cost_usd", 0.0)
                    if (
                        isinstance(p_tok, int)
                        and not isinstance(p_tok, bool)
                        and isinstance(p_cost, (int, float))
                        and not isinstance(p_cost, bool)
                    ):
                        self._total_tokens += p_tok
                        self._total_cost_usd += float(p_cost)
                        if hasattr(self._runtime, "_record_usage") and callable(
                            self._runtime._record_usage
                        ):
                            self._runtime._record_usage(p_tok, float(p_cost))
                        rolled_up = True
            if self._messages and self._messages[-1] is user_message:
                self._messages.pop()
                self._turn_count = max(0, self._turn_count - 1)
            await events.emit_run_error(run_id=turn_run_id, error=exc)
            raise

        # 4. Update persistent state and emit run_end
        await _commit_stream_turn()

    # ------------------------------------------------------------------
    # Agent builder
    # ------------------------------------------------------------------

    def _build_agent(
        self,
        goal: str,
        *,
        response_format_schema: dict[str, Any] | None = None,
    ) -> Any:
        """Build a ConversationAgent for a single send/stream call."""
        from arcana._agent_factory import RunOptions, assemble_agent_for_runtime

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

        agent = assemble_agent_for_runtime(
            self._runtime,
            model_config=model_config,
            tool_gateway=self._resolve_tool_gateway(trace_writer=trace_writer),
            budget_tracker=self._budget_tracker,
            trace_writer=trace_writer,
            run_options=RunOptions(
                max_turns=self._max_turns,
                system_prompt=self._system_prompt,
                response_format_schema=response_format_schema,
                initial_messages=list(self._messages),  # Copy
                input_handler=self._input_handler,
                cognitive_primitives=list(self._resolve_cognitive_primitives()),
                goal_for_context=goal,
            ),
        )
        # Seed session-local cognitive state (prior turns + pins) onto the
        # freshly constructed agent using an isolated deep copy of PinState so
        # failed/cancelled sends never leave uncommitted pins on the session.
        for t_num in sorted(self._session_turn_log):
            agent._cognitive_handler.record_turn(t_num, self._session_turn_log[t_num])
        if self._pin_state.entries:
            isolated_pins = self._pin_state.model_copy(deep=True)
            agent._cognitive_handler.pin_state = isolated_pins
            if hasattr(agent._context_builder, "set_pin_state"):
                agent._context_builder.set_pin_state(isolated_pins)
        return agent

    def _sync_cognitive_state_from_agent(self, agent: Any, *, answer: str) -> None:
        """Persist final assistant reply (with monotonic ``_turn``), turn log, and pins."""
        from arcana.contracts.cognitive import PinState
        from arcana.contracts.llm import Message, MessageRole

        prev_offset = self._next_turn_offset
        handler = getattr(agent, "_cognitive_handler", None)
        if handler is not None:
            pin_state = getattr(handler, "pin_state", None)
            if isinstance(pin_state, PinState):
                self._pin_state = pin_state.model_copy(deep=True)
            export_fn = getattr(handler, "export_turn_log", None)
            if callable(export_fn):
                exported = export_fn()
                if isinstance(exported, dict):
                    for idx, turn_msgs in exported.items():
                        if turn_msgs:
                            self._session_turn_log[idx] = list(turn_msgs)
            else:
                turn_log = getattr(handler, "_turn_log", None)
                if isinstance(turn_log, list):
                    for idx, turn_msgs in enumerate(turn_log, start=1):
                        if turn_msgs:
                            self._session_turn_log[idx] = list(turn_msgs)
            max_turn_fn = getattr(handler, "max_turn", None)
            handler_max = max_turn_fn() if callable(max_turn_fn) else 0
            if isinstance(handler_max, int) and not isinstance(handler_max, bool):
                self._next_turn_offset = max(self._next_turn_offset, handler_max)

        raw_current_turn = getattr(agent, "_current_turn", 0)
        current_turn = (
            raw_current_turn
            if isinstance(raw_current_turn, int)
            and not isinstance(raw_current_turn, bool)
            else 0
        )
        final_turn = max(current_turn, self._next_turn_offset)
        if answer:
            if final_turn <= prev_offset:
                final_turn = prev_offset + 1
            last_is_assistant = (
                bool(self._messages)
                and self._messages[-1].role == MessageRole.ASSISTANT
            )
            if not last_is_assistant:
                asst_msg = Message(role=MessageRole.ASSISTANT, content=answer)
                asst_msg._turn = final_turn
                asst_msg._origin_index = len(self._messages)
                self._messages.append(asst_msg)
                if final_turn not in self._session_turn_log:
                    self._session_turn_log[final_turn] = [asst_msg.model_dump()]
                    self._next_turn_offset = max(self._next_turn_offset, final_turn)

    def _resolve_cognitive_primitives(self) -> list[str]:
        """Resolve the effective cognitive_primitives list for this session.

        Per-session override takes priority over the runtime default. An
        explicit empty list (``[]``) opts this session out even when the
        runtime default enables primitives.
        """
        if self._cognitive_primitives_override is not None:
            return list(self._cognitive_primitives_override)
        return list(self._runtime._config.cognitive_primitives)

    def _resolve_tool_gateway(self, *, trace_writer: Any = None) -> Any:
        """Resolve the tool gateway for this session via ``_Authority``.

        Every chat, pool, and subagent session constructs its gateway through
        ``Runtime._build_gateway_from_authority`` so permission narrowing,
        approval chains, and fail-closed parent guardrail barriers cannot
        diverge across entry points.
        """
        effective_tw = (
            trace_writer if trace_writer is not None else self._runtime._trace_writer
        )
        authority = self._authority
        if authority is None:
            rt_auth = getattr(self._runtime, "_authority", None)
            if rt_auth is not None:
                authority = rt_auth.narrow(
                    permission_policy=self._permission_policy,
                    approval_handler=self._confirmation_callback,
                )
            else:
                from arcana.runtime._authority import _Authority

                authority = _Authority.root(
                    permission_policy=self._permission_policy,
                    approval_handler=self._confirmation_callback,
                )

        if self._per_session_tools is not None:
            return self._runtime._build_gateway_from_authority(
                authority,
                extra_tools=list(self._per_session_tools),
                replace_tools=True,
                trace_writer=effective_tw,
            )

        base = self._runtime._tool_gateway
        if base is None:
            return None

        if (
            authority is getattr(self._runtime, "_authority", None)
            and effective_tw is base.trace_writer
        ):
            return base

        return self._runtime._build_gateway_from_authority(
            authority,
            trace_writer=effective_tw,
        )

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
