"""Internal module for Session and RunResult.

Extracted from ``arcana.runtime_core`` to keep the runtime module maintainable.
Public callers should continue importing ``Session`` and ``RunResult`` from
``arcana`` or ``arcana.runtime_core``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from pydantic import BaseModel

from arcana.contracts.state import AgentState

if TYPE_CHECKING:
    from arcana.runtime_core import Budget, Runtime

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
        if budget is None:
            from arcana.runtime_core import Budget

            self._budget_config = Budget()
        else:
            self._budget_config = budget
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

        # Per-run resources
        self.run_id = str(uuid4())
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
        import json as _json

        # Merge tools: runtime tools + session extra tools + per-run confirmation handler
        tool_gateway = self._runtime._tool_gateway_for_run(
            self._extra_tools,
            confirmation_handler=self._confirmation_handler,
        )

        if self._provider_override or self._model_override or self._temperature is not None:
            resolved_provider = self._provider_override or self._runtime._config.default_provider
            resolved_model_id = self._model_override or self._runtime._config.default_model
            if not resolved_model_id:
                p = self._runtime._gateway.get(resolved_provider)
                if p and hasattr(p, "default_model") and isinstance(p.default_model, str):
                    resolved_model_id = p.default_model
                else:
                    raise ValueError(f"No default model for provider '{resolved_provider}'")
            model_config = self._runtime._build_model_config(
                resolved_provider,
                resolved_model_id,
                temperature=self._temperature,
            )
        else:
            model_config = self._runtime._resolve_model_config()

        # Convert Pydantic model to JSON schema for the LLM request
        response_format_schema: dict[str, Any] | None = None
        if self._response_format is not None:
            response_format_schema = self._response_format.model_json_schema()

        if self._engine == "conversation":
            from arcana.routing.classifier import RuleBasedClassifier
            from arcana.runtime.conversation import ConversationAgent
            from arcana.sdk import build_content_blocks

            classifier = RuleBasedClassifier() if self._auto_route else None

            # Build kwargs; pass memory_context through to WorkingSetBuilder
            agent_kwargs: dict[str, Any] = {
                "gateway": self._runtime._gateway,
                "model_config": model_config,
                "tool_gateway": tool_gateway,
                "budget_tracker": self.budget,
                "trace_writer": self._runtime._trace_writer,
                "intent_classifier": classifier,
                "auto_route": self._auto_route,
                "max_turns": self._max_turns,
                "trace_include_prompt_snapshots": self._runtime._config.trace_include_prompt_snapshots,
                "trace_include_turn_content": self._runtime._config.trace_include_turn_content,
                "cognitive_primitives": list(self._runtime._config.cognitive_primitives),
                "pin_budget_fraction": self._runtime._config.pin_budget_fraction,
                "tool_calling_hint": self._runtime._config.tool_calling_hint,
                "tool_calling_hints": dict(self._runtime._config.tool_calling_hints),
                "event_emitter": self._runtime._events,
            }
            # Budget pause/resume: only when pause is enabled does the run
            # get a StateManager (checkpoint persistence) and the agent's
            # graceful-pause behavior. The default "raise" path wires
            # nothing new and creates no checkpoint files.
            on_budget_exceeded = getattr(self, "_on_budget_exceeded", None) or getattr(
                # getattr: tests construct Runtime/Session via __new__ with
                # hand-set attributes; default is the historical "raise".
                self._runtime, "_on_budget_exceeded", "raise"
            )
            agent_kwargs["on_budget_exceeded"] = on_budget_exceeded
            if on_budget_exceeded == "pause":
                from arcana.runtime.state_manager import StateManager

                agent_kwargs["state_manager"] = StateManager(
                    trace_writer=self._runtime._trace_writer,
                    checkpoint_dir=self._runtime._config.checkpoint_dir,
                    storage=getattr(self._runtime, "_storage", None),
                )
            # Resolve system prompt: run(system=) > RuntimeConfig > default
            resolved_system = self._system or self._runtime._config.system_prompt
            if resolved_system:
                agent_kwargs["system_prompt"] = resolved_system
            if self._memory_context:
                agent_kwargs["memory_context"] = self._memory_context
            if response_format_schema is not None:
                agent_kwargs["response_format_schema"] = response_format_schema
            if self._input_handler is not None:
                agent_kwargs["input_handler"] = self._input_handler

            # Build multimodal content blocks when images are provided
            user_content = build_content_blocks(goal, self._images)
            if isinstance(user_content, list):
                agent_kwargs["initial_user_content"] = user_content

            # Create WorkingSetBuilder with strategy from Runtime
            from arcana.context.builder import WorkingSetBuilder
            from arcana.contracts.context import ContextStrategy, TokenBudget

            ctx_system = resolved_system or "You are a helpful assistant. Answer the user's request directly and completely."
            ctx_strategy = getattr(self._runtime, "_context_strategy", None) or ContextStrategy()
            ctx_builder = WorkingSetBuilder(
                identity=ctx_system,
                token_budget=TokenBudget(total_window=128_000),
                goal=None,
                gateway=self._runtime._gateway,
                strategy=ctx_strategy,
                skill_registry=getattr(self._runtime, "_skill_registry", None),
                explicit_skills=self._skill_names,
                max_skills=self._runtime._config.max_skills,
            )
            agent_kwargs["context_builder"] = ctx_builder

            agent = ConversationAgent(**agent_kwargs)
            try:
                self.state = await agent.run(goal)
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
            self.state = await v1_agent.run(goal)

        raw_output = self.state.working_memory.get(
            "answer", self.state.working_memory.get("result", "")
        )
        # Strip completion markers that the LLM may include
        clean_output = raw_output.replace("[DONE]", "").replace("[done]", "").strip() if isinstance(raw_output, str) else raw_output

        # Parse and validate structured output when response_format is set
        # (only for completed runs — never overwrite a "paused" or "failed" run).
        parsed_model = None
        if self._response_format is not None and self.state.status.value == "completed":
            # Normalise: if raw_output is already a dict (e.g. provider
            # pre-parsed), skip json.loads; otherwise parse the string.
            if isinstance(clean_output, dict):
                parsed_json = clean_output
            elif isinstance(clean_output, str):
                from arcana.runtime_core import strip_code_fences

                try:
                    parsed_json = _json.loads(strip_code_fences(clean_output))
                except _json.JSONDecodeError as parse_error:
                    parsed_json = None
                    _first_parse_error: Exception = parse_error
                else:
                    _first_parse_error = None  # type: ignore[assignment]
            else:
                parsed_json = None
                _first_parse_error = TypeError(
                    f"Expected str or dict, got {type(clean_output).__name__}"
                )

            # Validate against response_format (always, whether from
            # json.loads or from a pre-parsed dict).
            if parsed_json is not None:
                try:
                    parsed_model = self._response_format.model_validate(parsed_json)
                    # Backward compat: output holds the validated model too
                    clean_output = parsed_model
                except Exception as validate_error:
                    parsed_json = None
                    _first_parse_error = validate_error

            # If we still don't have a parsed model, try the error callback
            if parsed_model is None:
                if self._on_parse_error is not None:
                    try:
                        if asyncio.iscoroutinefunction(self._on_parse_error):
                            fixed = await self._on_parse_error(
                                clean_output, _first_parse_error,
                            )
                        else:
                            fixed = self._on_parse_error(
                                clean_output, _first_parse_error,
                            )
                        # Ensure callback result is a model, not a raw dict
                        if fixed is not None:
                            if isinstance(fixed, dict):
                                fixed = self._response_format.model_validate(fixed)
                            elif not isinstance(fixed, BaseModel):
                                fixed = self._response_format.model_validate(fixed)
                            return RunResult(
                                output=fixed,
                                parsed=fixed,
                                success=True,
                                status=self.state.status.value,
                                steps=self.state.current_step,
                                tokens_used=self.state.tokens_used,
                                cost_usd=self.state.cost_usd,
                                run_id=self.state.run_id,
                                context_report=self.state.last_context_report,
                            )
                    except Exception:
                        logger.debug("on_parse_error callback failed", exc_info=True)
                return RunResult(
                    output=clean_output,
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

