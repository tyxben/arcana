"""Internal checkpoint, budget-pause, and resume helpers for ConversationAgent."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from arcana.contracts.llm import Message, MessageRole
from arcana.contracts.state import AgentState, ExecutionStatus
from arcana.contracts.trace import TraceContext
from arcana.gateway.base import BudgetExceededError

if TYPE_CHECKING:
    from arcana.contracts.turn import TurnAssessment
    from arcana.runtime.conversation import ConversationAgent

logger = logging.getLogger(__name__)


def serialize_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Serialize conversation messages losslessly for checkpoint persistence.

    Preserves ``tool_calls``, ``tool_call_id``, ``name``, ``cache_control``,
    multimodal ``ContentBlock`` lists, and private metadata (``_tool_success``)
    so resumed runs remain valid under strict provider message-ordering rules
    and retain structured pruning signals.
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        d = m.model_dump(mode="json", exclude_none=True)
        if m._tool_success is not None:
            d["_tool_success"] = m._tool_success
        if m._turn is not None:
            d["_turn"] = m._turn
        if m._origin_index is not None:
            d["_origin_index"] = m._origin_index
        if m._verbatim_content is not None:
            d["_verbatim_content"] = m._verbatim_content
        out.append(d)
    return out


_PRIVATE_MESSAGE_KEYS = frozenset(
    {"_tool_success", "_turn", "_origin_index", "_verbatim_content"}
)


def restore_messages(raw_messages: list[dict[str, Any]]) -> list[Message]:
    """Restore ``Message`` objects losslessly from checkpoint snapshots."""
    restored: list[Message] = []
    for m in raw_messages:
        if isinstance(m, Message):
            restored.append(m)
            continue
        if isinstance(m, dict):
            tool_success = m.get("_tool_success")
            turn_num = m.get("_turn")
            origin_idx = m.get("_origin_index")
            verbatim = m.get("_verbatim_content")
            payload = {k: v for k, v in m.items() if k not in _PRIVATE_MESSAGE_KEYS}
            try:
                msg = Message.model_validate(payload)
            except ValueError:
                role_str = str(payload.get("role", "user"))
                content = payload.get("content", "")
                role = (
                    MessageRole(role_str)
                    if role_str in MessageRole.__members__.values()
                    else MessageRole.USER
                )
                msg = Message(role=role, content=content)
            if isinstance(tool_success, bool):
                msg._tool_success = tool_success
            if isinstance(turn_num, int) and not isinstance(turn_num, bool):
                msg._turn = turn_num
            if isinstance(origin_idx, int) and not isinstance(origin_idx, bool):
                msg._origin_index = origin_idx
            if isinstance(verbatim, str):
                msg._verbatim_content = verbatim
            restored.append(msg)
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


def build_run_config_snapshot(agent: ConversationAgent) -> dict[str, Any]:
    """Build the ``_arcana_run_config`` snapshot persisted in checkpoints."""
    effective_cfg = agent._resolve_model_config()
    explicit_skills = list(getattr(agent._context_builder, "_explicit_skills", []) or [])
    bound_tools = (
        sorted(agent.tool_gateway.registry.list_tools())
        if agent.tool_gateway is not None
        else []
    )
    snapshot: dict[str, Any] = {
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
        snapshot["response_format_schema"] = agent._response_format_schema
    if getattr(agent, "_has_max_context_tokens_override", False):
        snapshot["max_context_tokens"] = getattr(
            agent, "_max_context_tokens_override", None
        )
    return snapshot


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
    updated_wm: dict[str, Any] = {
        **state.working_memory,
        "_arcana_run_config": build_run_config_snapshot(agent),
    }
    if agent._cognitive_handler.pin_state.entries:
        updated_wm["_arcana_pins"] = agent._cognitive_handler.pin_state.model_dump(
            mode="json"
        )
    else:
        # Explicitly clear any stale pins from earlier checkpoints so unpinned
        # entries cannot resurrect on resume.
        updated_wm.pop("_arcana_pins", None)
    if hasattr(agent._context_builder, "export_compactions"):
        comp_state = agent._context_builder.export_compactions()
        if comp_state.get("ops") or comp_state.get("committed_prune_boundary"):
            updated_wm["_arcana_compactions"] = comp_state
        else:
            updated_wm.pop("_arcana_compactions", None)

    state = state.model_copy(
        update={
            "status": ExecutionStatus.PAUSED,
            "last_error": str(exc),
            "messages": serialize_messages(messages),
            "working_memory": updated_wm,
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
    """Resume execution from the latest verified checkpoint for ``run_id``.

    Delegates directly into ``agent._run_turn_loop`` (the exact same 13-step
    loop used by ``astream()``) so resumed runs get identical periodic/error/
    budget checkpointing, ``turn_start``/``turn_end`` hooks, ``TURN`` trace
    events, spin-loop observations, tool failure diagnostics, and ``last_error``
    propagation.
    """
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

    # Rebuild CognitiveHandler._turn_log grouped by _turn (M1) so `recall`
    # continues working for pre-pause turns after resume even when
    # `trace_include_prompt_snapshots=False` (the default).
    agent._cognitive_handler.rebuild_turn_log_from_messages(messages)

    agent._context_builder.set_goal(goal)
    agent._last_checkpoint_budget_ratio = 0.0

    # Restore committed compaction projections & prune watermark so resumed
    # runs keep the exact prefix projection active before pause.
    saved_compactions = saved_state.working_memory.get("_arcana_compactions")
    if isinstance(saved_compactions, dict) and hasattr(
        agent._context_builder, "restore_compactions"
    ):
        agent._context_builder.restore_compactions(saved_compactions)

    # Restore persisted PinState (G5) so content the model pinned before pause
    # stays protected after resume rather than silently disappearing.
    saved_pins = saved_state.working_memory.get("_arcana_pins")
    if isinstance(saved_pins, dict):
        from arcana.contracts.cognitive import PinState

        restored_pins = PinState.model_validate(saved_pins)
        agent._cognitive_handler.pin_state = restored_pins
        if hasattr(agent._context_builder, "set_pin_state"):
            agent._context_builder.set_pin_state(restored_pins)

    effective_max_turns = max_turns or agent.max_turns
    remaining = effective_max_turns - saved_state.current_step
    if remaining <= 0:
        agent._state = saved_state
        return saved_state

    state = saved_state.model_copy(
        update={
            "status": ExecutionStatus.RUNNING,
            "max_steps": effective_max_turns,
        }
    )

    active_tools: list[dict[str, Any]] | None
    if agent._lazy_registry:
        agent._lazy_registry.reset()
        agent._lazy_registry.select_initial_tools(goal)
        active_tools = agent._lazy_registry.to_openai_tools() or []
        active_tools.append(agent._ask_user_tool_schema())
        active_tools.extend(agent._cognitive_tool_schemas())
        tool_token_cost = (
            agent._lazy_registry.tool_token_estimate
            + agent._ask_user_token_cost
            + agent._cognitive_token_cost
        )
    else:
        active_tools = agent._get_current_tools()
        tool_token_cost = agent._estimate_tool_tokens(active_tools)

    async for _event in agent._run_turn_loop(
        state=state,
        messages=messages,
        goal=goal,
        active_tools=active_tools,
        tool_token_cost=tool_token_cost,
        turn_offset=saved_state.current_step,
        max_iterations=remaining,
        is_resume=True,
        use_streaming=False,
    ):
        pass

    assert agent._state is not None
    return agent._state
