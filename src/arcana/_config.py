"""Internal facade configuration and result models for ``arcana.runtime_core``.

Extracted into a leaf internal module (depends only on stdlib + pydantic) so
``arcana._session``, ``arcana._chat_session``, and future internal helpers can
share ``Budget`` and runtime config/result types without importing
``arcana.runtime_core`` at runtime.

External callers should continue importing these names from ``arcana`` or
``arcana.runtime_core``.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

# Sentinel distinguishing "argument omitted" (inherit RuntimeConfig) from an
# explicit ``None`` (e.g. ``max_context_tokens=None`` to opt into full model window).
_UNSET: Any = object()


class Budget(BaseModel):
    """Budget configuration for a Runtime."""

    max_cost_usd: float = 10.0
    max_tokens: int = 500_000
    # Optional extras, enforced by the same BudgetTracker. None = no limit.
    # max_iterations is a budget constraint (exhaustion raises
    # BudgetExceededError, pause-able) — distinct from max_turns, which is
    # loop structure (exhaustion ends the run gracefully).
    max_time_ms: int | None = None
    max_iterations: int | None = None


class ChainStep(BaseModel):
    """A step in a sequential chain/pipeline."""

    name: str
    goal: str  # Prompt for this step
    system: str | None = None  # System prompt for this step
    response_format: Any = None  # type[BaseModel] | None
    tools: list[Any] | None = None  # list[Callable] | None
    provider: str | None = None  # Override provider for this step
    model: str | None = None  # Override model for this step
    on_parse_error: Any = None  # Callable[[str, Exception], BaseModel | None] | None
    budget: Budget | None = None  # Per-step budget cap (soft, within chain budget)

    model_config = {"arbitrary_types_allowed": True}


class ChainResult(BaseModel):
    """Result of a chain/pipeline execution."""

    output: Any = None  # Final step's output
    success: bool = False
    # Final chain status: "completed" | "paused" | "failed". A paused chain
    # stopped at a budget-paused step and carries the resume handle below.
    status: str = "completed"
    paused_step: str | None = None  # Name of the paused step/branch
    paused_run_id: str | None = None  # run_id for runtime.resume (manual relay)
    steps: dict[str, Any] = Field(default_factory=dict)  # name -> output
    total_tokens: int = 0
    total_cost_usd: float = 0.0


class BatchResult(BaseModel):
    """Result of a batch execution (multiple independent runs)."""

    results: list[Any] = Field(default_factory=list)  # list[RunResult]
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    succeeded: int = 0
    failed: int = 0
    # Count of results with status == "paused" (a subset of ``failed`` —
    # paused runs are not successful, but they are resumable).
    paused: int = 0


class AgentConfig(BaseModel):
    """Configuration for a single agent in a team."""

    name: str
    prompt: str  # System prompt defining this agent's role/personality
    model: str | None = None  # Override model for this agent
    provider: str | None = None  # Override provider for this agent


class RuntimeConfig(BaseModel):
    """Configuration for an Arcana Runtime."""

    default_provider: str = "deepseek"
    default_model: str | None = None
    # Optional runtime-wide defaults applied to every ModelConfig the
    # runtime resolves (run / chat / stream / resume). None = omit / keep
    # ModelConfig defaults unchanged (temperature is omitted unless set so
    # fixed-temperature models like gpt-5, o-series, and kimi-for-coding
    # work out of the box).
    default_temperature: float | None = None
    default_timeout_ms: int | None = None
    default_max_tokens: int | None = None
    max_turns: int = 20
    trace_dir: str = "./traces"
    # Checkpoint storage for budget pause/resume. Only used when
    # ``on_budget_exceeded="pause"`` — the default "raise" path never
    # creates checkpoint files.
    checkpoint_dir: str = "./checkpoints"
    system_prompt: str | None = None

    # When True, trace emits PROMPT_SNAPSHOT events containing the full
    # messages/tools/model for each LLM call. Off by default: prompts can
    # carry PII / secrets and bloat trace files. Opt in for deep replay.
    trace_include_prompt_snapshots: bool = False

    # When True, TURN trace events include raw assistant text, thinking text,
    # tool-call arguments, and final answers. Off by default: ordinary traces
    # are evidence-shaped (digests + structure) without retaining user/model
    # prose. Enable only for controlled debugging or legally approved capture.
    trace_include_turn_content: bool = False

    # Developer mode — a single switch for a "trace-first" debug loop.
    # When True, implies ``trace_include_prompt_snapshots=True`` and
    # ``trace_include_turn_content=True`` so ``arcana trace explain`` can
    # reconstruct the full turn offline. Off by default because prompts,
    # responses, thinking, and tool arguments may carry PII / secrets and
    # inflate trace size. The individual flags still take precedence when
    # explicitly set True.
    dev_mode: bool = False

    def model_post_init(self, __context: Any) -> None:  # noqa: ARG002
        # dev_mode is a single switch that turns on per-flag trace verbosity.
        # It only upgrades False → True, never downgrades an explicit True.
        if self.dev_mode and not self.trace_include_prompt_snapshots:
            object.__setattr__(self, "trace_include_prompt_snapshots", True)
        if self.dev_mode and not self.trace_include_turn_content:
            object.__setattr__(self, "trace_include_turn_content", True)

    # Cognitive primitives (v0.7.0). List of primitive names to expose as
    # intercepted tools. Accepted values: "recall", "pin". When empty
    # (default), no behavioral change — no tool specs injected, no
    # handlers instantiated. Opt in per-runtime.
    cognitive_primitives: list[str] = Field(default_factory=list)

    # Hard cap on total pin token budget, as a fraction of the total
    # token window. New pins that would exceed this cap are rejected via
    # a structured PinResult; the framework never auto-unpins. See
    # Principle 9 in CONSTITUTION.md.
    pin_budget_fraction: float = 0.5

    # Provider tool-calling hints (v0.9.x, spec/v1.0.0-stability §3.5a).
    # Default empty — no behavior change. When set AND tools are bound
    # to a request, the resolved hint is rendered as an additional
    # system block separate from the user's authored system prompt.
    # Resolution: per-provider value (tool_calling_hints[name]) wins
    # over the global default (tool_calling_hint). The framework ships
    # NO defaults for any provider — content is always user-supplied
    # (Principle 4: framework provides plumbing, user owns strategy).
    # Recommended hint text per provider lives in docs/guide/providers.md.
    tool_calling_hint: str | None = None
    tool_calling_hints: dict[str, str] = Field(default_factory=dict)

    # Skills v1. Empty by default: no skill catalog is scanned and no skill
    # context is injected unless the caller configures paths. Paths may point to
    # a SKILL.md file, a directory containing SKILL.md, or a directory tree.
    skill_paths: list[str] = Field(default_factory=list)
    max_skills: int = 3

    # Context window cap (cost guardrail). Effective context window is
    # min(model_capabilities.context_window, max_context_tokens).
    # Default 200_000 lets Claude / o-series use their full window while
    # capping 1M-window models (Gemini, GPT-4.1) so compression starts near
    # ~100k rather than ~500k. Set to None to explicitly opt into the full
    # model window (emits a one-time warning if Budget.max_tokens is smaller).
    max_context_tokens: int | None = Field(default=200_000, gt=0)
