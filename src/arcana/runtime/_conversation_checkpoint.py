"""Internal checkpoint, budget-pause, and resume helpers for ConversationAgent."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

from arcana.contracts.lifecycle import LLMRequestEvent, LLMResponseEvent
from arcana.contracts.llm import LLMRequest, Message, MessageRole
from arcana.contracts.state import AgentState, ExecutionStatus
from arcana.contracts.trace import TraceContext
from arcana.gateway.base import BudgetExceededError
from arcana.utils.hashing import canonical_hash

if TYPE_CHECKING:
    from arcana.contracts.turn import TurnAssessment
    from arcana.runtime.conversation import ConversationAgent

logger = logging.getLogger(__name__)


def serialize_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Serialize conversation messages losslessly for checkpoint persistence.

    Preserves ``tool_calls``, ``tool_call_id``, ``name``, ``cache_control``,
    and multimodal ``ContentBlock`` lists so resumed runs remain valid under
    strict OpenAI / DeepSeek / Anthropic message-ordering rules.
    """
    return [m.model_dump(mode="json", exclude_none=True) for m in messages]


def restore_messages(raw_messages: list[dict[str, Any]]) -> list[Message]:
    """Restore ``Message`` objects losslessly from checkpoint snapshots."""
    restored: list[Message] = []
    for m in raw_messages:
        if isinstance(m, Message):
            restored.append(m)
            continue
        if isinstance(m, dict):
            try:
                restored.append(Message.model_validate(m))
                continue
            except ValueError:
                role_str = str(m.get("role", "user"))
                content = m.get("content", "")
                role = (
                    MessageRole(role_str)
                    if role_str in MessageRole.__members__.values()
                    else MessageRole.USER
                )
                restored.append(Message(role=role, content=content))
        else:
            restored.append(Message(role=MessageRole.USER, content=str(m)))
    return restored


def should_checkpoint(
    agent: ConversationAgent,
    state: AgentState,
    assessment: TurnAssessment,
) -> str | None:
    """Decide whether to checkpoint. Returns reason string or None."""
    if agent._checkpoint_on_error and assessment.failed:
        return "error"

    if (
        agent._checkpoint_interval > 0
        and state.current_step > 0
        and state.current_step % agent._checkpoint_interval == 0
    ):
        return "interval"

    if agent.budget_tracker:
        total = agent.budget_tracker.max_cost_usd or 0
        if total > 0:
            ratio = agent.budget_tracker.cost_usd / total
            for threshold in agent._checkpoint_budget_thresholds:
                if agent._last_checkpoint_budget_ratio < threshold <= ratio:
                    agent._last_checkpoint_budget_ratio = ratio
                    return "budget"

    return None


async def pause_for_budget(
    agent: ConversationAgent,
    state: AgentState,
    messages: list[Message],
    exc: BudgetExceededError,
) -> AgentState:
    """Gracefully pause a run stopped by the budget at a turn boundary."""
    if "answer" not in state.working_memory:
        for m in reversed(messages):
            if m.role == MessageRole.ASSISTANT and isinstance(m.content, str) and m.content:
                state = state.model_copy(
                    update={
                        "working_memory": {
                            **state.working_memory,
                            "answer": m.content,
                        }
                    }
                )
                break

    # Persist run-level config so Runtime.resume() restores the exact
    # provider, model, system_prompt, response_format_schema, and per-run
    # execution parameters used before pause.
    effective_cfg = agent._resolve_model_config()
    explicit_skills = list(getattr(agent._context_builder, "_explicit_skills", []) or [])
    bound_tools = (
        sorted(agent.tool_gateway.registry.list_tools())
        if agent.tool_gateway is not None
        else []
    )
    run_config_snapshot: dict[str, Any] = {
        "provider": effective_cfg.provider,
        "model_id": effective_cfg.model_id,
        "temperature": effective_cfg.temperature,
        "max_tokens": effective_cfg.max_tokens,
        "timeout_ms": effective_cfg.timeout_ms,
        "system_prompt": agent.system_prompt,
        "max_turns": agent.max_turns,
        "auto_route": agent._auto_route,
        "skills": explicit_skills,
        "tools": bound_tools,
    }
    if agent._response_format_schema is not None:
        run_config_snapshot["response_format_schema"] = agent._response_format_schema
    if getattr(agent, "_has_max_context_tokens_override", False):
        run_config_snapshot["max_context_tokens"] = getattr(
            agent, "_max_context_tokens_override", None
        )

    state = state.model_copy(
        update={
            "status": ExecutionStatus.PAUSED,
            "last_error": str(exc),
            "messages": serialize_messages(messages),
            "working_memory": {
                **state.working_memory,
                "_arcana_run_config": run_config_snapshot,
            },
        }
    )
    if agent._state_manager:
        await agent._state_manager.checkpoint(
            state, TraceContext(run_id=state.run_id), reason="budget_paused"
        )
    else:  # pragma: no cover - Session wires a manager when pause is on
        logger.warning(
            "Budget pause requested without a state_manager; run %s cannot be resumed.",
            state.run_id,
        )
    return state


async def resume_conversation(
    agent: ConversationAgent,
    run_id: str,
    *,
    max_turns: int | None = None,
) -> AgentState:
    """Resume execution from the latest verified checkpoint for ``run_id``."""
    if not agent._state_manager:
        raise RuntimeError("Cannot resume without a state_manager.")

    snapshot = await agent._state_manager.load_snapshot(run_id)
    if snapshot is None:
        raise ValueError(f"No checkpoint found for run '{run_id}'.")

    agent._state_manager.verify_snapshot(snapshot)

    saved_state = snapshot.state
    goal = saved_state.goal or ""

    logger.info(
        "Resuming run '%s' from step %d (reason: %s)",
        run_id,
        saved_state.current_step,
        snapshot.checkpoint_reason,
    )

    messages = restore_messages(saved_state.messages)

    if not messages:
        messages = agent._build_initial_messages(goal)

    agent._context_builder.set_goal(goal)
    agent._last_checkpoint_budget_ratio = 0.0

    remaining = (max_turns or agent.max_turns) - saved_state.current_step
    if remaining <= 0:
        return saved_state

    state = saved_state.model_copy(update={"status": ExecutionStatus.RUNNING})

    active_tools: list[dict[str, Any]] | None
    if agent._lazy_registry:
        agent._lazy_registry.reset()
        agent._lazy_registry.select_initial_tools(goal)
        active_tools = agent._lazy_registry.to_openai_tools() or []
        active_tools.append(agent._ask_user_tool_schema())
        active_tools.extend(agent._cognitive_tool_schemas())
    else:
        active_tools = agent._get_current_tools()

    for _turn in range(remaining):
        if agent.budget_tracker:
            try:
                agent.budget_tracker.check_budget()
            except BudgetExceededError as exc:
                if agent._on_budget_exceeded != "pause":
                    raise
                state = await agent._pause_for_budget(state, messages, exc)
                break
            agent.budget_tracker.consume_iteration()

        if agent._lazy_registry:
            tool_token_cost = (
                agent._lazy_registry.tool_token_estimate
                + agent._ask_user_token_cost
                + agent._cognitive_token_cost
            )
        else:
            tool_token_cost = agent._estimate_tool_tokens(active_tools)
        resume_trace_ctx = TraceContext(run_id=state.run_id)
        if hasattr(agent._context_builder, "abuild_conversation_context"):
            curated = await agent._context_builder.abuild_conversation_context(
                messages,
                tool_token_estimate=tool_token_cost,
                turn=saved_state.current_step + _turn,
                trace_ctx=resume_trace_ctx,
            )
            if hasattr(agent._context_builder, "consume_compression_usage"):
                comp_usage = agent._context_builder.consume_compression_usage()
                if comp_usage is not None:
                    state = state.model_copy(
                        update={
                            "tokens_used": state.tokens_used + comp_usage.total_tokens,
                            "cost_usd": state.cost_usd + comp_usage.cost_estimate,
                        }
                    )
                    if agent.budget_tracker:
                        agent.budget_tracker.add_usage(comp_usage)
        else:
            curated = agent._context_builder.build_conversation_context(
                messages,
                tool_token_estimate=tool_token_cost,
                turn=saved_state.current_step + _turn,
            )

        if agent.budget_tracker:
            from arcana.contracts.llm import TokenUsage as _TU

            est_input_tokens = sum(m.token_count for m in curated) + tool_token_cost
            est_input_cost = _TU(
                prompt_tokens=est_input_tokens,
                completion_tokens=0,
                total_tokens=est_input_tokens,
            ).cost_estimate
            if not agent.budget_tracker.can_afford(
                estimated_tokens=est_input_tokens if _turn > 0 else 0,
                estimated_cost=est_input_cost,
            ):
                pre_exc = BudgetExceededError(
                    f"Estimated next call would exceed remaining budget "
                    f"(cost=${agent.budget_tracker.cost_usd + est_input_cost:.5f}, "
                    f"tokens={agent.budget_tracker.tokens_used + est_input_tokens:,}).",
                    budget_type="cost"
                    if (
                        agent.budget_tracker.max_cost_usd is not None
                        and (agent.budget_tracker.cost_usd + est_input_cost)
                        > agent.budget_tracker.max_cost_usd
                    )
                    else "tokens",
                )
                if agent._on_budget_exceeded != "pause":
                    raise pre_exc
                state = await agent._pause_for_budget(state, messages, pre_exc)
                break

        config = agent._resolve_model_config()
        curated = agent._maybe_inject_tool_calling_hint(
            curated,
            active_tools,
            config,
        )
        turn_has_user_tools = any(
            (t.get("function") or {}).get("name") != "ask_user"
            for t in (active_tools or [])
            if isinstance(t, dict)
        )
        turn_response_format = (
            None
            if (agent._response_format_schema is not None and turn_has_user_tools)
            else agent._response_format_schema
        )
        request = LLMRequest(
            messages=curated,
            tools=active_tools,
            response_format=turn_response_format,
        )

        agent._emit_prompt_snapshot_event(state, request, config)

        await agent._emit_lifecycle(
            "llm_request",
            LLMRequestEvent(
                run_id=state.run_id,
                turn=saved_state.current_step + _turn + 1,
                provider=config.provider,
                model=config.model_id,
                request_digest=canonical_hash(request),
            ),
        )
        llm_start = time.monotonic()
        try:
            response = await agent.gateway.generate(
                request, config, trace_ctx=resume_trace_ctx
            )
        except Exception as exc:
            await agent._emit_lifecycle(
                "llm_response",
                LLMResponseEvent(
                    run_id=state.run_id,
                    turn=saved_state.current_step + _turn + 1,
                    provider=config.provider,
                    model=config.model_id,
                    latency_ms=int((time.monotonic() - llm_start) * 1000),
                    success=False,
                    error=str(exc),
                ),
            )
            raise
        await agent._emit_lifecycle(
            "llm_response",
            LLMResponseEvent(
                run_id=state.run_id,
                turn=saved_state.current_step + _turn + 1,
                provider=config.provider,
                model=response.model or config.model_id,
                total_tokens=response.usage.total_tokens if response.usage else 0,
                cached_tokens=response.usage.cached_tokens if response.usage else None,
                latency_ms=int((time.monotonic() - llm_start) * 1000),
                finish_reason=response.finish_reason or "",
                success=True,
            ),
        )
        facts = agent._parse_turn(response)
        assessment = agent._assess_turn(facts, state)

        if facts.tool_calls:
            results, _resume_events = await agent._execute_tools(
                facts.tool_calls,
                run_id=state.run_id,
                trace_ctx=resume_trace_ctx,
            )
            messages = agent._add_tool_messages(messages, facts, results)
        else:
            messages.append(
                Message(role=MessageRole.ASSISTANT, content=facts.assistant_text or "")
            )

        state = state.increment_step()
        if facts.usage:
            state = state.model_copy(
                update={
                    "tokens_used": state.tokens_used + facts.usage.total_tokens,
                    "cost_usd": state.cost_usd + facts.usage.cost_estimate,
                }
            )
            if agent.budget_tracker:
                agent.budget_tracker.add_usage(facts.usage)

        if assessment.completed:
            answer = (assessment.answer or facts.assistant_text or "").strip()
            if agent._response_format_schema is not None and turn_has_user_tools:
                import json as _json

                from arcana.utils.text import strip_code_fences

                required_keys = set(agent._response_format_schema.get("required") or [])
                is_valid_json = False
                if answer:
                    try:
                        parsed_candidate = _json.loads(strip_code_fences(answer))
                        is_valid_json = isinstance(
                            parsed_candidate, dict
                        ) and required_keys.issubset(parsed_candidate.keys())
                    except (ValueError, TypeError):
                        is_valid_json = False
                if not is_valid_json:
                    fmt_request = LLMRequest(
                        messages=[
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
                        ],
                        tools=None,
                        response_format=agent._response_format_schema,
                    )
                    fmt_response = await agent.gateway.generate(
                        fmt_request, config, trace_ctx=resume_trace_ctx
                    )
                    if fmt_response.usage:
                        state = state.model_copy(
                            update={
                                "tokens_used": state.tokens_used + fmt_response.usage.total_tokens,
                                "cost_usd": state.cost_usd + fmt_response.usage.cost_estimate,
                            }
                        )
                        if agent.budget_tracker:
                            agent.budget_tracker.add_usage(fmt_response.usage)
                    if fmt_response.content:
                        answer = fmt_response.content.strip()
            state = state.model_copy(
                update={
                    "status": ExecutionStatus.COMPLETED,
                    "working_memory": {**state.working_memory, "answer": answer},
                }
            )
            break
        elif assessment.failed:
            state = state.model_copy(update={"status": ExecutionStatus.FAILED})
            break

    # If the turn budget ran out without completing, failing, or re-pausing,
    # transition to FAILED (matching astream) instead of returning RUNNING.
    if state.status == ExecutionStatus.RUNNING:
        state = state.model_copy(
            update={
                "status": ExecutionStatus.FAILED,
                "last_error": (
                    f"Max turns ({max_turns or agent.max_turns}) reached without completion"
                ),
            }
        )

    agent._state = state
    return state
