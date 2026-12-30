"""Internal module for Session and RunResult.

Extracted from ``arcana.runtime_core`` to keep the runtime module maintainable.
Public callers should continue importing ``Session`` and ``RunResult`` from
``arcana`` or ``arcana.runtime_core``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from pydantic import BaseModel

from arcana._config import _UNSET, Budget
from arcana.contracts.state import AgentState

if TYPE_CHECKING:
    from arcana.runtime_core import Runtime

logger = logging.getLogger(__name__)


class Session:
    """
    Per-run execution context.

    Holds run-scoped resources:
    - run_id
    - per-run budget tracker
    - per-run trace context
    - per-run state
    """

    def __init__(
        self,
        runtime: Runtime,
        engine: str = "conversation",
        max_turns: int = 20,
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
    ) -> None:
        self._runtime = runtime
        self._engine = engine
        if engine != "conversation":
            from arcana.utils.deprecation import emit_deprecation_warning

            emit_deprecation_warning(
                f"engine={engine!r} (legacy V1 Agent + AdaptivePolicy) is deprecated "
                "as of v1.3.0 and scheduled for removal in v2.0.0. Migrate to "
                "engine='conversation' (V2 ConversationAgent). See CHANGELOG.md for "
                "the migration recipe."
            )
        self._max_turns = max_turns
        self._budget_config = Budget() if budget is None else budget
        self._extra_tools = extra_tools
        self._skill_names = list(skill_names or [])
        self._auto_route = auto_route
        self._memory_context = memory_context
        self._response_format = response_format
        self._images = images
        self._input_handler = input_handler
        self._confirmation_handler = confirmation_handler
        self._system = system
        self._provider_override = provider
        self._model_override = model
        self._temperature = temperature
        self._on_parse_error = on_parse_error
        self._on_budget_exceeded = on_budget_exceeded
        self._max_context_tokens = max_context_tokens

        # Per-run resources
        self.run_id = str(uuid4())
        self._runs_executed: int = 0
        self.state: AgentState | None = None

        # Per-run budget tracker
        from arcana.gateway.budget import BudgetTracker

        self.budget = BudgetTracker(
            max_cost_usd=self._budget_config.max_cost_usd,
            max_tokens=self._budget_config.max_tokens,
            max_time_ms=self._budget_config.max_time_ms,
            max_iterations=self._budget_config.max_iterations,
        )

    async def run(self, goal: str) -> RunResult:
        """Run a task in this session."""
        # Reuse guard: first run() uses the initial session.run_id (matching
        # outer Runtime.run() lifecycle hooks); subsequent run() calls on a
        # reused Session mint a fresh run_id so traces/checkpoints never collide.
        if self._runs_executed > 0:
            self.run_id = str(uuid4())
        self._runs_executed += 1
        # Reset stale state from any prior run on this Session before starting
        # so a failure before agent._state is created never exposes a previous
        # run's COMPLETED state under the new run_id.
        self.state = None

        # Merge tools: runtime tools + session extra tools + per-run confirmation handler
        tool_gateway = self._runtime._tool_gateway_for_run(
            self._extra_tools,
            confirmation_handler=self._confirmation_handler,
        )

        if self._provider_override or self._model_override or self._temperature is not None:
            from arcana._provider_setup import resolve_override_model_config

            model_config = resolve_override_model_config(
                config=self._runtime._config,
                gateway=self._runtime._gateway,
                provider=self._provider_override,
                model=self._model_override,
                temperature=self._temperature,
                build_fn=self._runtime._build_model_config,
            )
        else:
            model_config = self._runtime._resolve_model_config()

        # Convert Pydantic model to JSON schema for the LLM request
        response_format_schema: dict[str, Any] | None = None
        if self._response_format is not None:
            response_format_schema = self._response_format.model_json_schema()

        if self._engine == "conversation":
            from arcana._agent_factory import (
                CheckpointOptions,
                RunOptions,
                assemble_agent_for_runtime,
            )
            from arcana._content import build_content_blocks
            from arcana.routing.classifier import RuleBasedClassifier

            classifier = RuleBasedClassifier() if self._auto_route else None

            # Budget pause/resume: only when pause is enabled does the run
            # get a StateManager (checkpoint persistence) and the agent's
            # graceful-pause behavior. The default "raise" path wires
            # nothing new and creates no checkpoint files.
            on_budget_exceeded = str(
                getattr(self, "_on_budget_exceeded", None)
                or getattr(
                    # getattr: tests construct Runtime/Session via __new__ with
                    # hand-set attributes; default is the historical "raise".
                    self._runtime,
                    "_on_budget_exceeded",
                    "raise",
                )
            )
            state_manager: Any = None
            if on_budget_exceeded == "pause":
                from arcana.runtime.state_manager import StateManager

                state_manager = StateManager(
                    trace_writer=self._runtime._trace_writer,
                    checkpoint_dir=self._runtime._config.checkpoint_dir,
                    storage=getattr(self._runtime, "_storage", None),
                )

            # Build multimodal content blocks when images are provided
            user_content = build_content_blocks(goal, self._images)
            initial_user_content = (
                user_content if isinstance(user_content, list) else None
            )

            agent = assemble_agent_for_runtime(
                self._runtime,
                model_config=model_config,
                tool_gateway=tool_gateway,
                budget_tracker=self.budget,
                checkpoint_options=CheckpointOptions(state_manager=state_manager),
                run_options=RunOptions(
                    max_turns=self._max_turns,
                    system_prompt=self._system,
                    auto_route=self._auto_route,
                    intent_classifier=classifier,
                    response_format_schema=response_format_schema,
                    on_budget_exceeded=on_budget_exceeded,
                    memory_context=self._memory_context or None,
                    initial_user_content=initial_user_content,
                    input_handler=self._input_handler,
                    explicit_skills=self._skill_names,
                    max_context_tokens=getattr(self, "_max_context_tokens", _UNSET),
                ),
            )
            try:
                self.state = await agent.run(goal, run_id=self.run_id)
            finally:
                if self.state is None and getattr(agent, "_state", None) is not None:
                    self.state = agent._state

        else:
            # V1: Agent + AdaptivePolicy
            from arcana.contracts.runtime import RuntimeConfig as V1Config
            from arcana.routing.classifier import RuleBasedClassifier
            from arcana.runtime.agent import Agent
            from arcana.runtime.policies.adaptive import AdaptivePolicy
            from arcana.runtime.reducers.default import DefaultReducer

            v1_agent = Agent(
                policy=AdaptivePolicy(),
                reducer=DefaultReducer(),
                gateway=self._runtime._gateway,
                config=V1Config(max_steps=self._max_turns),
                tool_gateway=tool_gateway,
                budget_tracker=self.budget,
                trace_writer=self._runtime._trace_writer,
                intent_classifier=RuleBasedClassifier() if self._auto_route else None,
                auto_route=self._auto_route,
            )
            self.state = await v1_agent.run(goal, run_id=self.run_id)

        from arcana.runtime._structured_output import (
            clean_completion_markers,
            validate_structured_output,
        )

        raw_output = self.state.working_memory.get(
            "answer", self.state.working_memory.get("result", "")
        )
        # Strip completion markers that the LLM may include
        clean_output: Any = clean_completion_markers(raw_output)

        # Parse and validate structured output when response_format is set
        # (only for completed runs — never overwrite a "paused" or "failed" run).
        parsed_model: BaseModel | None = None
        if self._response_format is not None and self.state.status.value == "completed":
            outcome = await validate_structured_output(
                raw_output,
                self._response_format,
                on_parse_error=self._on_parse_error,
            )
            if outcome.ok:
                parsed_model = outcome.model
                # Backward compat: output holds the validated model too
                clean_output = outcome.model
            else:
                if outcome.error is not None:
                    logger.debug(
                        "Structured output validation failed for %s: %s",
                        self._response_format.__name__,
                        outcome.error,
                    )
                return RunResult(
                    output=outcome.cleaned_raw,
                    parsed=None,
                    success=False,
                    status="failed",
                    steps=self.state.current_step,
                    tokens_used=self.state.tokens_used,
                    cost_usd=self.state.cost_usd,
                    run_id=self.state.run_id,
                    context_report=self.state.last_context_report,
                )

        return RunResult(
            output=clean_output,
            parsed=parsed_model,
            success=self.state.status.value == "completed",
            status=self.state.status.value,
            steps=self.state.current_step,
            tokens_used=self.state.tokens_used,
            cost_usd=self.state.cost_usd,
            run_id=self.state.run_id,
            context_report=self.state.last_context_report,
        )


class RunResult(BaseModel):
    """Result of a runtime run."""

    output: Any = None
    parsed: Any = None
    success: bool = False
    # Final execution status: "completed" | "paused" | "failed". Derived
    # from the agent state; ``success`` stays True iff "completed".
    status: str = "completed"
    steps: int = 0
    tokens_used: int = 0
    cost_usd: float = 0.0
    run_id: str = ""
    context_report: Any = None  # ContextReport | None (Any to avoid circular import)

