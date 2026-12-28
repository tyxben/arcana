"""Internal checkpoint, budget-pause, and resume helpers for ConversationAgent."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from arcana.contracts.llm import Message, MessageRole
from arcana.contracts.state import AgentState, ExecutionStatus
from arcana.contracts.trace import TraceContext
from arcana.gateway.base import BudgetExceededError
from arcana.runtime._run_log import (
    _PRIVATE_MESSAGE_KEYS,
    _RunLog,
    _RunLogHeader,
    compute_config_digest,
    deserialize_single_message,
    serialize_single_message,
)

if TYPE_CHECKING:
    from arcana.contracts.turn import TurnAssessment
    from arcana.runtime.conversation import ConversationAgent

logger = logging.getLogger(__name__)

# Re-exported for internal consumers that inspect private message metadata keys.
__all__ = [
    "_PRIVATE_MESSAGE_KEYS",
    "build_run_config_snapshot",
    "build_run_log_header",
    "ensure_run_log",
    "pause_for_budget",
    "restore_conversation_from_checkpoint",
    "restore_messages",
    "resume_conversation",
    "serialize_messages",
    "should_checkpoint",
    "sync_checkpoint_working_memory",
]


def serialize_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Serialize conversation messages losslessly for checkpoint persistence.

    Preserves ``tool_calls``, ``tool_call_id``, ``name``, ``cache_control``,
    multimodal ``ContentBlock`` lists, and private metadata (``_tool_success``,
    ``_turn``, ``_origin_index``, ``_verbatim_content``) so resumed runs remain
    valid under strict provider message-ordering rules and retain structured
    pruning/recall signals.
    """
    return [serialize_single_message(m) for m in messages]


def restore_messages(raw_messages: list[dict[str, Any]]) -> list[Message]:
    """Restore ``Message`` objects losslessly from checkpoint snapshots."""
    return [deserialize_single_message(m) for m in raw_messages]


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


def _collect_loaded_skills(agent: ConversationAgent) -> tuple[str, ...]:
    """Collect active/loaded skill names from ``agent._context_builder``."""
    names: list[str] = []
    cb = getattr(agent, "_context_builder", None)
    if cb is not None:
        explicit = getattr(cb, "_explicit_skills", None)
        if isinstance(explicit, (list, tuple)):
            names.extend(s for s in explicit if isinstance(s, str) and s)
        selections = getattr(cb, "_last_skill_selections", None)
        if not selections:
            last_decision = getattr(cb, "last_decision", None)
            selections = (
                getattr(last_decision, "skill_selections", None)
                if last_decision is not None
                else None
            )
        if isinstance(selections, (list, tuple)):
            for rec in selections:
                rec_name = getattr(rec, "name", None)
                if isinstance(rec_name, str) and rec_name:
                    names.append(rec_name)
        last_report = getattr(cb, "last_report", None)
        if last_report is not None:
            report_skills = getattr(last_report, "skills_loaded", None)
            if isinstance(report_skills, (list, tuple)):
                names.extend(s for s in report_skills if isinstance(s, str) and s)
    return tuple(sorted(set(names)))


def build_run_log_header(agent: ConversationAgent, run_id: str) -> _RunLogHeader:
    """Build the immutable ``_RunLogHeader`` provenance record for a run."""
    provider = ""
    model_id = ""
    try:
        effective_cfg = agent._resolve_model_config()
        provider = effective_cfg.provider
        model_id = effective_cfg.model_id
    except Exception:  # noqa: BLE001 — tolerate bare mock gateways in unit tests
        if agent.model_config is not None:
            provider = agent.model_config.provider
            model_id = agent.model_config.model_id

    tools_bound = (
        tuple(sorted(agent.tool_gateway.registry.list_tools()))
        if agent.tool_gateway is not None
        else ()
    )
    skills_loaded = _collect_loaded_skills(agent)

    strategy = getattr(agent._context_builder, "_strategy", None)
    strategy_mode = str(getattr(strategy, "mode", "adaptive"))
    cognitive_primitives = sorted(
        p
        for p in (getattr(agent._cognitive_handler, "enabled", set()) or set())
        if isinstance(p, str)
    )
    config_digest = compute_config_digest(
        system_prompt=agent.system_prompt or "",
        strategy_mode=strategy_mode,
        cognitive_primitives=cognitive_primitives,
        response_format_schema=agent._response_format_schema,
    )
    return _RunLogHeader(
        run_id=run_id,
        provider=provider,
        model_id=model_id,
        tools_bound=tools_bound,
        skills_loaded=skills_loaded,
        config_digest=config_digest,
    )


def ensure_run_log(agent: ConversationAgent, run_id: str) -> _RunLog:
    """Return ``agent._run_log``, initializing it lazily if absent or for another run."""
    if agent._run_log is None or (run_id and agent._run_log.header.run_id != run_id):
        agent._run_log = _RunLog(header=build_run_log_header(agent, run_id))
    return agent._run_log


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
    obs_ratio = getattr(agent, "_observed_token_ratio", None)
    if isinstance(obs_ratio, (int, float)) and not isinstance(obs_ratio, bool) and obs_ratio > 0:
        snapshot["observed_token_ratio"] = float(obs_ratio)
    return snapshot


def sync_checkpoint_working_memory(
    agent: ConversationAgent,
    working_memory: dict[str, Any],
    *,
    messages: list[Message] | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Canonical single-point sync of ``_RunLog`` and checkpoint ``working_memory``.

    Used by both periodic/error/budget checkpoints (``conversation.py``) and
    budget-pause checkpoints (``pause_for_budget``) so ``_arcana_run_log`` and
    legacy compatibility keys (``_arcana_run_config``, ``_arcana_pins``,
    ``_arcana_compactions``) stay 100% consistent without duplicated code.
    """
    resolved_run_id = run_id or (
        agent._run_log.header.run_id
        if agent._run_log is not None
        else (agent._state.run_id if agent._state is not None else "")
    )
    run_log = ensure_run_log(agent, resolved_run_id)
    turn = agent._current_turn if agent._current_turn >= 1 else None

    # Record any active skills selected during context building onto the header.
    run_log.with_skills_loaded(_collect_loaded_skills(agent))

    # Reconcile messages, pins, and compactions idempotently into _RunLog.
    if messages is not None:
        run_log.sync_from_messages(messages)
    run_log.sync_pin_state(agent._cognitive_handler.pin_state, turn=turn)

    has_compactions_api = hasattr(agent._context_builder, "export_compactions")
    if has_compactions_api:
        comp_state = agent._context_builder.export_compactions()
        if isinstance(comp_state, dict):
            run_log.sync_compactions(comp_state, turn=turn)

    updated_wm: dict[str, Any] = {
        **working_memory,
        "_arcana_run_log": run_log.to_checkpoint_dict(),
        "_arcana_run_config": build_run_config_snapshot(agent),
    }

    projected_pins = run_log.project_pin_state()
    if projected_pins.entries:
        updated_wm["_arcana_pins"] = projected_pins.model_dump(mode="json")
    else:
        # Explicitly clear any stale pins from earlier checkpoints so unpinned
        # entries cannot resurrect on resume.
        updated_wm.pop("_arcana_pins", None)

    projected_comp = run_log.project_compactions()
    if isinstance(projected_comp, dict) and (
        projected_comp.get("ops") or projected_comp.get("committed_prune_boundary")
    ):
        updated_wm["_arcana_compactions"] = projected_comp
    elif has_compactions_api:
        updated_wm.pop("_arcana_compactions", None)

    return updated_wm


def restore_conversation_from_checkpoint(
    agent: ConversationAgent,
    saved_state: AgentState,
) -> list[Message]:
    """Restore ``agent._run_log``, messages, recall log, compactions, and pins.

    Restores from ``working_memory["_arcana_run_log"]`` when present and falls
    back cleanly to ``_RunLog.from_legacy_state(saved_state)`` for v1.3/v1.4
    checkpoints that predate ``_RunLog``.
    """
    goal = saved_state.goal or ""
    raw_log = saved_state.working_memory.get("_arcana_run_log")
    if isinstance(raw_log, dict) and isinstance(raw_log.get("entries"), list):
        run_log = _RunLog.from_checkpoint_dict(raw_log)
    else:
        run_log = _RunLog.from_legacy_state(saved_state)

    agent._run_log = run_log

    messages = run_log.project_messages()
    if not messages:
        messages = restore_messages(saved_state.messages)
        if messages:
            run_log.sync_from_messages(messages)
    if not messages:
        messages = agent._build_initial_messages(goal)
        run_log.sync_from_messages(messages)

    # Rebuild CognitiveHandler._turn_log from _RunLog's pure projection (which
    # substitutes _verbatim_content for spilled tool calls) so `recall` works
    # for pre-pause turns even when `trace_include_prompt_snapshots=False`.
    projected_turns = run_log.project_turn_log()
    if projected_turns:
        for t_num in sorted(projected_turns):
            agent._cognitive_handler.record_turn(t_num, projected_turns[t_num])
    else:
        agent._cognitive_handler.rebuild_turn_log_from_messages(messages)

    agent._context_builder.set_goal(goal)
    agent._last_checkpoint_budget_ratio = 0.0

    # Restore observed provider tokenization ratio so resumed runs behave
    # deterministically with the same pre-flight calibration as pre-pause.
    saved_cfg = saved_state.working_memory.get("_arcana_run_config")
    if isinstance(saved_cfg, dict):
        saved_ratio = saved_cfg.get("observed_token_ratio")
        if (
            isinstance(saved_ratio, (int, float))
            and not isinstance(saved_ratio, bool)
            and 0.25 <= float(saved_ratio) <= 2.5
        ):
            agent._observed_token_ratio = float(saved_ratio)

    # Restore committed compaction projections & prune watermark so resumed
    # runs keep the exact prefix projection active before pause.
    restored_compactions = run_log.project_compactions()
    if isinstance(restored_compactions, dict) and hasattr(
        agent._context_builder, "restore_compactions"
    ):
        agent._context_builder.restore_compactions(restored_compactions)

    # Restore persisted PinState by folding append-only pin/unpin facts so
    # pinned content survives resume and unpinned entries can never resurrect.
    restored_pins = run_log.project_pin_state()
    agent._cognitive_handler.pin_state = restored_pins
    if hasattr(agent._context_builder, "set_pin_state"):
        agent._context_builder.set_pin_state(restored_pins)

    return messages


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

    updated_wm = sync_checkpoint_working_memory(
        agent,
        state.working_memory,
        messages=messages,
        run_id=state.run_id,
    )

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

    messages = restore_conversation_from_checkpoint(agent, saved_state)

    effective_max_turns = max_turns or agent.max_turns
    remaining = effective_max_turns - saved_state.current_step
    if remaining <= 0:
        agent._state = saved_state
        return saved_state

    state = saved_state.model_copy(
        update={
            "status": ExecutionStatus.RUNNING,
            "max_steps": effective_max_turns,
            "last_error": None,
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
