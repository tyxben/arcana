"""Internal checkpoint, budget-pause, and resume helpers for ConversationAgent.

Communicates exclusively through ``ConversationAgent``'s explicit checkpoint
host methods (zero direct ``agent._*`` private-attribute reaches).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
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
    "CheckpointPolicy",
    "CheckpointSnapshotInputs",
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


@dataclass(frozen=True)
class CheckpointPolicy:
    """Explicit checkpoint trigger configuration exported by ``ConversationAgent``."""

    checkpoint_on_error: bool
    checkpoint_interval: int
    budget_thresholds: tuple[float, ...]
    last_budget_ratio: float


@dataclass(frozen=True)
class CheckpointSnapshotInputs:
    """Typed snapshot metadata bundle exported by ``ConversationAgent``."""

    run_id: str
    provider: str
    model_id: str
    temperature: float | None
    max_tokens: int
    timeout_ms: int | None
    system_prompt: str | None
    max_turns: int
    auto_route: bool
    explicit_skills: tuple[str, ...]
    loaded_skills: tuple[str, ...]
    bound_tools: tuple[str, ...]
    strategy_mode: str
    cognitive_primitives: tuple[str, ...]
    response_format_schema: dict[str, Any] | None
    has_max_context_tokens_override: bool
    max_context_tokens_override: int | None
    observed_token_ratio: float | None
    current_turn: int
    pin_state: Any
    has_compactions_api: bool
    compactions_state: dict[str, Any] | None
    has_per_run_confirmation_handler: bool = False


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
    policy = agent.checkpoint_policy()
    if policy.checkpoint_on_error and assessment.failed:
        return "error"

    if (
        policy.checkpoint_interval > 0
        and state.current_step > 0
        and state.current_step % policy.checkpoint_interval == 0
    ):
        return "interval"

    if agent.budget_tracker:
        total = agent.budget_tracker.max_cost_usd or 0
        if total > 0:
            ratio = agent.budget_tracker.cost_usd / total
            for threshold in policy.budget_thresholds:
                if policy.last_budget_ratio < threshold <= ratio:
                    agent.record_checkpoint_budget_ratio(ratio)
                    return "budget"

    return None


def build_run_log_header(agent: ConversationAgent, run_id: str) -> _RunLogHeader:
    """Build the immutable ``_RunLogHeader`` provenance record for a run."""
    inputs = agent.export_checkpoint_inputs(run_id=run_id)
    config_digest = compute_config_digest(
        system_prompt=inputs.system_prompt or "",
        strategy_mode=inputs.strategy_mode,
        cognitive_primitives=inputs.cognitive_primitives,
        response_format_schema=inputs.response_format_schema,
    )
    return _RunLogHeader(
        run_id=run_id,
        provider=inputs.provider,
        model_id=inputs.model_id,
        tools_bound=inputs.bound_tools,
        skills_loaded=inputs.loaded_skills,
        config_digest=config_digest,
    )


def ensure_run_log(agent: ConversationAgent, run_id: str) -> _RunLog:
    """Return the agent's ``_RunLog``, initializing and attaching it lazily if absent."""
    existing = agent.get_run_log()
    if existing is None or (run_id and existing.header.run_id != run_id):
        existing = _RunLog(header=build_run_log_header(agent, run_id))
        agent.set_run_log(existing)
    return existing


def build_run_config_snapshot(agent: ConversationAgent) -> dict[str, Any]:
    """Build the ``_arcana_run_config`` snapshot persisted in checkpoints."""
    inputs = agent.export_checkpoint_inputs()
    snapshot: dict[str, Any] = {
        "provider": inputs.provider,
        "model_id": inputs.model_id,
        "temperature": inputs.temperature,
        "max_tokens": inputs.max_tokens,
        "timeout_ms": inputs.timeout_ms,
        "system_prompt": inputs.system_prompt,
        "max_turns": inputs.max_turns,
        "auto_route": inputs.auto_route,
        "skills": list(inputs.explicit_skills),
        "tools": list(inputs.bound_tools),
    }
    if inputs.response_format_schema is not None:
        snapshot["response_format_schema"] = inputs.response_format_schema
    if inputs.has_max_context_tokens_override:
        snapshot["max_context_tokens"] = inputs.max_context_tokens_override
    if inputs.has_per_run_confirmation_handler:
        snapshot["has_per_run_confirmation_handler"] = True
    obs_ratio = inputs.observed_token_ratio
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
    inputs = agent.export_checkpoint_inputs(run_id=run_id)
    run_log = ensure_run_log(agent, inputs.run_id)
    turn = inputs.current_turn if inputs.current_turn >= 1 else None

    # Record any active skills selected during context building onto the header.
    run_log.with_skills_loaded(inputs.loaded_skills)

    # Reconcile messages, pins, and compactions idempotently into _RunLog.
    if messages is not None:
        run_log.sync_from_messages(messages)
    run_log.sync_pin_state(inputs.pin_state, turn=turn)

    if inputs.has_compactions_api and isinstance(inputs.compactions_state, dict):
        run_log.sync_compactions(inputs.compactions_state, turn=turn)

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
    elif inputs.has_compactions_api:
        updated_wm.pop("_arcana_compactions", None)

    return updated_wm


def restore_conversation_from_checkpoint(
    agent: ConversationAgent,
    saved_state: AgentState,
) -> list[Message]:
    """Restore ``_RunLog``, messages, recall source, compactions, and pins.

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

    messages = run_log.project_messages()
    if not messages:
        messages = restore_messages(saved_state.messages)
        if messages:
            run_log.sync_from_messages(messages)

    observed_ratio: float | None = None
    saved_cfg = saved_state.working_memory.get("_arcana_run_config")
    if isinstance(saved_cfg, dict):
        saved_ratio = saved_cfg.get("observed_token_ratio")
        if (
            isinstance(saved_ratio, (int, float))
            and not isinstance(saved_ratio, bool)
            and 0.25 <= float(saved_ratio) <= 2.5
        ):
            observed_ratio = float(saved_ratio)

    return agent.apply_restored_checkpoint(
        run_log=run_log,
        goal=goal,
        messages=messages,
        observed_token_ratio=observed_ratio,
        compactions=run_log.project_compactions(),
        pin_state=run_log.project_pin_state(),
    )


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
    state_manager = agent.state_manager
    if state_manager:
        await state_manager.checkpoint(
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

    Delegates directly into ``agent.run_resumed_loop`` (the exact same 13-step
    loop used by ``astream()``) so resumed runs get identical periodic/error/
    budget checkpointing, ``turn_start``/``turn_end`` hooks, ``TURN`` trace
    events, spin-loop observations, tool failure diagnostics, and ``last_error``
    propagation.
    """
    state_manager = agent.state_manager
    if not state_manager:
        raise RuntimeError("Cannot resume without a state_manager.")

    snapshot = await state_manager.load_snapshot(run_id)
    if snapshot is None:
        raise ValueError(f"No checkpoint found for run '{run_id}'.")

    state_manager.verify_snapshot(snapshot)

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
        agent.set_state(saved_state)
        return saved_state

    state = saved_state.model_copy(
        update={
            "status": ExecutionStatus.RUNNING,
            "max_steps": effective_max_turns,
            "last_error": None,
        }
    )

    return await agent.run_resumed_loop(
        state=state,
        messages=messages,
        goal=goal,
        max_iterations=remaining,
    )
