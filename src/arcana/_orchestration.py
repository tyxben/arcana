"""Internal orchestration helpers for chain, batch, resume, and scoped budgets.

Extracted from ``arcana.runtime_core`` so multi-step execution helpers live in
a focused module while ``Runtime`` exposes the exact public API surface.

Layering: L2 internal helper — must NEVER import ``arcana.sdk`` or
``arcana.runtime_core`` at runtime (AST Redline 3). ``Runtime`` is imported
under ``TYPE_CHECKING`` only.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from arcana._config import _UNSET, BatchResult, Budget, ChainResult, ChainStep
from arcana._provider_setup import resolve_resumed_model_config
from arcana._session import RunResult
from arcana.contracts.lifecycle import RunEndStats
from arcana.contracts.state import ExecutionStatus

if TYPE_CHECKING:
    from arcana.runtime_core import Runtime

logger = logging.getLogger(__name__)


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
            remaining_cost = (
                self._max_cost_usd - self._cost_used
                if self._max_cost_usd is not None
                else 10.0
            )
            remaining_tokens = (
                self._max_tokens - self._tokens_used
                if self._max_tokens is not None
                else 500_000
            )
            scope_budget = Budget(
                max_cost_usd=remaining_cost,
                max_tokens=remaining_tokens,
            )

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


def _min_opt(a: int | None, b: int | None) -> int | None:
    """min() over optional limits, treating None as unbounded."""
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


def _format_step_output(output: Any) -> str:
    if isinstance(output, BaseModel):
        return output.model_dump_json(indent=2)
    return str(output)


async def execute_chain(
    runtime: Runtime,
    steps: list[ChainStep | list[ChainStep]],
    *,
    input: str = "",
    budget: Budget | None = None,
) -> ChainResult:
    """Run a pipeline of agent steps with optional parallel branches."""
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
                max_iterations=_min_opt(
                    step_budget.max_iterations, chain_remaining.max_iterations
                ),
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
                    max_iterations=_min_opt(
                        step.budget.max_iterations, branch_budget.max_iterations
                    ),
                )
            allocated.append(branch_budget)
        return allocated

    for step_or_group in steps:
        if isinstance(step_or_group, list):
            # Parallel execution
            parallel_steps = step_or_group
            parallel_budgets = _parallel_budgets(parallel_steps)

            async def _run_parallel(
                s: ChainStep, ctx: str, eff_budget: Budget | None
            ) -> tuple[str, RunResult]:
                ctx_val: dict[str, Any] | str | None = ctx if ctx else None
                r = await runtime.run(
                    s.goal,
                    system=s.system,
                    response_format=s.response_format,
                    tools=s.tools,
                    budget=eff_budget,
                    context=ctx_val,
                    provider=s.provider,
                    model=s.model,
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
                    context_parts.append(f"[{name}]:\n{_format_step_output(result.output)}")

            # A paused branch is recoverable and carries the resume
            # handle, so it takes precedence over plain failures.
            if paused is not None:
                return ChainResult(
                    output=None,
                    success=False,
                    status="paused",
                    paused_step=paused[0],
                    paused_run_id=paused[1],
                    steps=step_outputs,
                    total_tokens=total_tokens,
                    total_cost_usd=total_cost_usd,
                )
            if failed:
                return ChainResult(
                    output=None,
                    success=False,
                    status="failed",
                    steps=step_outputs,
                    total_tokens=total_tokens,
                    total_cost_usd=total_cost_usd,
                )
            current_context = "\n\n".join(context_parts)
        else:
            # Sequential execution
            step = step_or_group
            ctx: dict[str, Any] | str | None = current_context if current_context else None

            result = await runtime.run(
                step.goal,
                system=step.system,
                response_format=step.response_format,
                tools=step.tools,
                budget=_effective_budget(step.budget),
                context=ctx,
                provider=step.provider,
                model=step.model,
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
                    output=result.output,
                    success=False,
                    status="paused",
                    paused_step=step.name,
                    paused_run_id=result.run_id,
                    steps=step_outputs,
                    total_tokens=total_tokens,
                    total_cost_usd=total_cost_usd,
                )
            if not result.success:
                return ChainResult(
                    output=result.output,
                    success=False,
                    status="failed",
                    steps=step_outputs,
                    total_tokens=total_tokens,
                    total_cost_usd=total_cost_usd,
                )

            if result.output is not None:
                current_context = _format_step_output(result.output)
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
        output=output,
        success=True,
        steps=step_outputs,
        total_tokens=total_tokens,
        total_cost_usd=total_cost_usd,
    )


async def execute_batch(
    runtime: Runtime,
    tasks: list[dict[str, Any]],
    *,
    concurrency: int = 5,
) -> BatchResult:
    """Run multiple independent tasks concurrently with bounded concurrency."""
    if not tasks:
        return BatchResult()

    semaphore = asyncio.Semaphore(concurrency)

    async def _guarded_run(task: dict[str, Any]) -> RunResult:
        from arcana._execution import begin_batch_run_id_capture

        goal = task.pop("goal") if "goal" in task else task.get("goal", "")
        # Rebuild task dict without 'goal' for kwargs
        kwargs = {k: v for k, v in task.items() if k != "goal"}
        async with semaphore:
            run_id_slot = begin_batch_run_id_capture()
            try:
                return await runtime.run(goal, **kwargs)
            except Exception as exc:
                logger.warning("Batch task failed: %s", exc)
                failed_run_id = run_id_slot[0] or str(
                    getattr(exc, "_arcana_run_id", "")
                )
                return RunResult(
                    output=str(exc),
                    success=False,
                    status="failed",
                    run_id=failed_run_id,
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


async def execute_resume(
    runtime: Runtime,
    run_id: str,
    *,
    additional_budget: Budget,
    response_format: type[BaseModel] | None = None,
    on_parse_error: Callable[[str, Exception], Any] | None = None,
) -> RunResult:
    """Resume a budget-paused run with additional budget from its latest checkpoint."""
    from arcana._agent_factory import (
        CheckpointOptions,
        RunOptions,
        assemble_agent_for_runtime,
    )
    from arcana.gateway.budget import BudgetTracker
    from arcana.runtime.state_manager import StateManager

    # Auto-connect MCP on resume (same as run()/stream()) so MCP tools
    # bound before pause or crash are available on a fresh Runtime.
    if runtime._mcp_configs and not runtime._mcp_client:
        await runtime.connect_mcp()

    state_manager = StateManager(
        trace_writer=runtime._trace_writer,
        checkpoint_dir=runtime._config.checkpoint_dir,
        storage=getattr(runtime, "_storage", None),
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

    resumed_model_config = resolve_resumed_model_config(
        run_id,
        saved_cfg,
        config=runtime._config,
        gateway=runtime._gateway,
        resolve_default_fn=runtime._resolve_model_config,
        build_fn=runtime._build_model_config,
    )

    saved_system = saved_cfg.get("system_prompt")
    ctx_system = saved_system if isinstance(saved_system, str) and saved_system else None
    saved_response_schema = saved_cfg.get("response_format_schema")
    if not isinstance(saved_response_schema, dict):
        saved_response_schema = None
    if response_format is not None:
        requested_schema = response_format.model_json_schema()
        if saved_response_schema is None:
            saved_response_schema = requested_schema
        elif requested_schema != saved_response_schema:
            raise ValueError(
                f"Cannot resume run '{run_id}' with response_format={response_format.__name__}: "
                "its JSON schema conflicts with the response_format schema saved before pause. "
                "Pass the original response_format model or omit response_format."
            )

    saved_skills_raw = saved_cfg.get("skills")
    saved_skills = (
        [s for s in saved_skills_raw if isinstance(s, str)]
        if isinstance(saved_skills_raw, list)
        else None
    )
    saved_auto_route = saved_cfg.get("auto_route")
    effective_auto_route = saved_auto_route if isinstance(saved_auto_route, bool) else True
    saved_max_turns = saved_cfg.get("max_turns")
    base_max_turns = (
        saved_max_turns
        if isinstance(saved_max_turns, int) and saved_max_turns > 0
        else runtime._config.max_turns
    )
    effective_max_turns = base_max_turns
    if additional_budget.max_iterations is not None:
        effective_max_turns = max(
            effective_max_turns,
            saved.current_step + additional_budget.max_iterations,
        )

    # If the paused run carried a per-run confirmation_handler (which cannot be
    # serialized across checkpoints), fail closed on resume so a pre-pause veto
    # can never silently widen to Runtime's approving handler.
    resume_confirmation_handler: Callable[..., Any] | None = None
    if saved_cfg.get("has_per_run_confirmation_handler") is True:
        logger.warning(
            "Run '%s' paused with a per-run confirmation_handler; failing closed "
            "(denying write confirmations) on resume to preserve pre-pause restrictions.",
            run_id,
        )
        resume_confirmation_handler = lambda _call, _spec: False  # noqa: E731

    resumed_tool_gateway = runtime._tool_gateway_for_run(
        None, confirmation_handler=resume_confirmation_handler
    )
    saved_tools_raw = saved_cfg.get("tools")
    if isinstance(saved_tools_raw, list) and saved_tools_raw:
        available_tools = (
            set(resumed_tool_gateway.registry.list_tools())
            if resumed_tool_gateway is not None
            else set()
        )
        missing_tools = sorted(
            t for t in saved_tools_raw if isinstance(t, str) and t not in available_tools
        )
        if missing_tools:
            import warnings as _warnings

            msg = (
                f"Resuming run '{run_id}' without tool(s) that were bound before "
                f"pause: {missing_tools}. Register them on Runtime(tools=...) "
                "if the resumed run still needs them."
            )
            logger.warning(msg)
            _warnings.warn(msg, UserWarning, stacklevel=3)

    saved_max_ctx: Any = (
        saved_cfg["max_context_tokens"]
        if "max_context_tokens" in saved_cfg
        else _UNSET
    )

    agent = assemble_agent_for_runtime(
        runtime,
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
    await runtime._events.emit_run_start(run_id=run_id, goal=goal)
    rolled_up = False
    state: Any = None
    try:
        try:
            state = await agent.resume(run_id)
        except (asyncio.CancelledError, KeyboardInterrupt) as exc:
            await runtime._events.emit_run_error(run_id=run_id, error=exc)
            raise
        except Exception as exc:
            await runtime._events.emit_run_error(run_id=run_id, error=exc)
            raise

        raw_output = state.working_memory.get(
            "answer", state.working_memory.get("result", "")
        )
        from arcana.runtime._structured_output import (
            clean_completion_markers,
            validate_structured_output,
        )

        clean_output: Any = clean_completion_markers(raw_output)
        parsed_model: BaseModel | None = None
        status_str = state.status.value
        success = status_str == "completed"

        if success and response_format is not None:
            outcome = await validate_structured_output(
                raw_output,
                response_format,
                on_parse_error=on_parse_error,
            )
            if outcome.ok:
                parsed_model = outcome.model
                # Match Session.run(): output holds the validated model too
                clean_output = outcome.model
            else:
                if outcome.error is not None:
                    logger.debug(
                        "Structured output validation failed on resume for %s: %s",
                        response_format.__name__,
                        outcome.error,
                    )
                clean_output = outcome.cleaned_raw
                parsed_model = None
                success = False
                status_str = "failed"
                state = state.model_copy(
                    update={
                        "status": ExecutionStatus.FAILED,
                        "last_error": (
                            str(outcome.error)
                            if outcome.error is not None
                            else "Structured output validation failed"
                        ),
                    }
                )

        # Persist the terminal state so a later resume() sees this run is no
        # longer paused (resume-of-completed is a clear error). Sync final
        # messages & _RunLog (including post-resume turns/unpins) before saving.
        if state.status != ExecutionStatus.PAUSED:
            from arcana.contracts.trace import TraceContext
            from arcana.runtime._conversation_checkpoint import (
                serialize_messages,
                sync_checkpoint_working_memory,
            )

            final_msgs = list(getattr(agent, "final_messages", []) or [])
            if final_msgs:
                synced_wm = sync_checkpoint_working_memory(
                    agent,
                    state.working_memory,
                    messages=final_msgs,
                    run_id=run_id,
                )
                state = state.model_copy(
                    update={
                        "messages": serialize_messages(final_msgs),
                        "working_memory": synced_wm,
                    }
                )
            await state_manager.checkpoint(
                state, TraceContext(run_id=run_id), reason="run_finished"
            )

        result = RunResult(
            output=clean_output,
            parsed=parsed_model,
            success=success,
            status=status_str,
            steps=state.current_step,
            tokens_used=state.tokens_used,
            cost_usd=state.cost_usd,
            run_id=state.run_id,
            context_report=state.last_context_report,
        )
    finally:
        # Always accumulate post-resume delta once — even on failure, cancellation,
        # structured-output validation error, or checkpoint failure.
        final_state = state if state is not None else getattr(agent, "_state", None)
        if final_state is not None and not rolled_up:
            d_tok = max(0, final_state.tokens_used - saved.tokens_used)
            d_cost = max(0.0, final_state.cost_usd - saved.cost_usd)
            runtime._record_usage(d_tok, d_cost)
            rolled_up = True

    await runtime._events.emit_run_end(
        run_id=run_id,
        result=result,
        stats=RunEndStats(
            total_turns=result.steps,
            total_tokens=result.tokens_used,
            total_cost_usd=result.cost_usd,
        ),
    )
    return result
