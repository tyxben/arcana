"""Internal checkpoint host mixin for ``ConversationAgent``.

Encapsulates ``ConversationAgent``'s internal checkpoint state access behind
explicit typed methods (``checkpoint_policy``, ``export_checkpoint_inputs``,
``apply_restored_checkpoint``, ``run_resumed_loop``, ``get_run_log``,
``set_run_log``, ``state_manager``) so ``_conversation_checkpoint.py`` never
reaches into ``agent._*`` private attributes directly.

Layering: L1 (``arcana.runtime``) — never imports facade or SDK modules.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from arcana.contracts.llm import Message, ModelConfig
from arcana.contracts.state import AgentState
from arcana.runtime._conversation_checkpoint import (
    CheckpointPolicy,
    CheckpointSnapshotInputs,
)

if TYPE_CHECKING:
    from arcana.runtime._run_log import _RunLog
    from arcana.runtime.state_manager import StateManager


class _CheckpointHostMixin:
    """Explicit checkpoint host methods mixed into ``ConversationAgent``."""

    # Attributes & methods provided by ConversationAgent (typed for mypy)
    if TYPE_CHECKING:
        model_config: ModelConfig | None
        tool_gateway: Any
        system_prompt: str
        max_turns: int
        _auto_route: bool
        _context_builder: Any
        _cognitive_handler: Any
        _response_format_schema: dict[str, Any] | None
        _observed_token_ratio: float
        _current_turn: int
        _state_manager: StateManager | None
        _state: AgentState | None
        _run_log: _RunLog | None
        _checkpoint_on_error: bool
        _checkpoint_interval: int
        _checkpoint_budget_thresholds: list[float]
        _last_checkpoint_budget_ratio: float
        _lazy_registry: Any
        _ask_user_token_cost: int
        _cognitive_token_cost: int

        def _resolve_model_config(self) -> ModelConfig: ...
        def _build_initial_messages(self, goal: str) -> list[Message]: ...
        def _get_current_tools(self) -> list[dict[str, Any]] | None: ...
        def _ask_user_tool_schema(self) -> dict[str, object]: ...
        def _cognitive_tool_schemas(self) -> list[dict[str, Any]]: ...
        def _estimate_tool_tokens(self, tools: list[dict[str, object]] | None) -> int: ...
        def _run_turn_loop(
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
        ) -> Any: ...

    @property
    def state_manager(self) -> StateManager | None:
        return self._state_manager

    def get_run_log(self) -> _RunLog | None:
        return self._run_log

    def set_run_log(self, run_log: _RunLog) -> None:
        self._run_log = run_log
        self._cognitive_handler.attach_run_log(run_log)

    def set_state(self, state: AgentState) -> None:
        self._state = state

    def checkpoint_policy(self) -> CheckpointPolicy:
        return CheckpointPolicy(
            checkpoint_on_error=self._checkpoint_on_error,
            checkpoint_interval=self._checkpoint_interval,
            budget_thresholds=tuple(self._checkpoint_budget_thresholds),
            last_budget_ratio=self._last_checkpoint_budget_ratio,
        )

    def record_checkpoint_budget_ratio(self, ratio: float) -> None:
        self._last_checkpoint_budget_ratio = ratio

    def _collect_loaded_skills(self) -> tuple[str, ...]:
        names: list[str] = []
        cb = self._context_builder
        for src in (
            getattr(cb, "_explicit_skills", None),
            getattr(getattr(cb, "last_report", None), "skills_loaded", None),
        ):
            if isinstance(src, (list, tuple)):
                names.extend(s for s in src if isinstance(s, str) and s)
        sels = getattr(cb, "_last_skill_selections", None) or getattr(
            getattr(cb, "last_decision", None), "skill_selections", None
        )
        if isinstance(sels, (list, tuple)):
            for rec in sels:
                rec_name = getattr(rec, "name", None)
                if isinstance(rec_name, str) and rec_name:
                    names.append(rec_name)
        return tuple(sorted(set(names)))

    def export_checkpoint_inputs(
        self, run_id: str | None = None
    ) -> CheckpointSnapshotInputs:
        resolved_id = run_id or (
            self._run_log.header.run_id
            if self._run_log is not None
            else (self._state.run_id if self._state is not None else "")
        )
        cfg: ModelConfig | None = None
        try:
            cfg = self._resolve_model_config()
        except Exception:  # noqa: BLE001 — tolerate bare mock gateways in unit tests
            cfg = self.model_config

        cb = self._context_builder
        explicit = tuple(
            s for s in (getattr(cb, "_explicit_skills", None) or []) if isinstance(s, str)
        )
        tools = (
            tuple(sorted(self.tool_gateway.registry.list_tools()))
            if self.tool_gateway is not None
            else ()
        )
        has_comp = hasattr(cb, "export_compactions")
        comp_state = cb.export_compactions() if has_comp else None
        return CheckpointSnapshotInputs(
            run_id=resolved_id,
            provider=cfg.provider if cfg else "",
            model_id=cfg.model_id if cfg else "",
            temperature=cfg.temperature if cfg else None,
            max_tokens=cfg.max_tokens if cfg else 4096,
            timeout_ms=cfg.timeout_ms if cfg else None,
            system_prompt=self.system_prompt,
            max_turns=self.max_turns,
            auto_route=self._auto_route,
            explicit_skills=explicit,
            loaded_skills=self._collect_loaded_skills(),
            bound_tools=tools,
            strategy_mode=str(getattr(getattr(cb, "_strategy", None), "mode", "adaptive")),
            cognitive_primitives=tuple(
                sorted(
                    p
                    for p in (getattr(self._cognitive_handler, "enabled", set()) or set())
                    if isinstance(p, str)
                )
            ),
            response_format_schema=self._response_format_schema,
            has_max_context_tokens_override=bool(
                getattr(self, "_has_max_context_tokens_override", False)
            ),
            max_context_tokens_override=getattr(
                self, "_max_context_tokens_override", None
            ),
            observed_token_ratio=self._observed_token_ratio,
            current_turn=self._current_turn,
            pin_state=self._cognitive_handler.pin_state,
            has_compactions_api=has_comp,
            compactions_state=comp_state if isinstance(comp_state, dict) else None,
            has_per_run_confirmation_handler=bool(
                getattr(self.tool_gateway, "_has_per_run_confirmation_handler", False)
            ),
        )

    def apply_restored_checkpoint(
        self,
        *,
        run_log: _RunLog,
        goal: str,
        messages: list[Message],
        observed_token_ratio: float | None,
        compactions: dict[str, Any] | None,
        pin_state: Any,
    ) -> list[Message]:
        if not messages:
            messages = self._build_initial_messages(goal)
            run_log.sync_from_messages(messages)
        self.set_run_log(run_log)
        self._context_builder.set_goal(goal)
        self._last_checkpoint_budget_ratio = 0.0
        if observed_token_ratio is not None:
            self._observed_token_ratio = observed_token_ratio
        if isinstance(compactions, dict) and hasattr(
            self._context_builder, "restore_compactions"
        ):
            self._context_builder.restore_compactions(compactions)
        self._cognitive_handler.pin_state = pin_state
        if hasattr(self._context_builder, "set_pin_state"):
            self._context_builder.set_pin_state(pin_state)
        return messages

    async def run_resumed_loop(
        self,
        *,
        state: AgentState,
        messages: list[Message],
        goal: str,
        max_iterations: int,
    ) -> AgentState:
        active_tools: list[dict[str, Any]] | None
        if self._lazy_registry:
            self._lazy_registry.reset()
            self._lazy_registry.select_initial_tools(goal)
            active_tools = self._lazy_registry.to_openai_tools() or []
            active_tools.append(self._ask_user_tool_schema())
            active_tools.extend(self._cognitive_tool_schemas())
            tool_token_cost = (
                self._lazy_registry.tool_token_estimate
                + self._ask_user_token_cost
                + self._cognitive_token_cost
            )
        else:
            active_tools = self._get_current_tools()
            tool_token_cost = self._estimate_tool_tokens(active_tools)

        async for _event in self._run_turn_loop(
            state=state,
            messages=messages,
            goal=goal,
            active_tools=active_tools,
            tool_token_cost=tool_token_cost,
            turn_offset=state.current_step,
            max_iterations=max_iterations,
            is_resume=True,
            use_streaming=False,
        ):
            pass

        assert self._state is not None
        return self._state
