"""Tool-related contracts for the Tool Gateway."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, PrivateAttr

ASK_USER_TOOL_NAME = "ask_user"


class SideEffect(str, Enum):
    """Type of side effect a tool may have."""

    READ = "read"
    WRITE = "write"
    NONE = "none"


class ToolErrorCategory(str, Enum):
    """Classification of tool errors driving retry policy.

    Categories in ``_RETRY_ELIGIBLE`` (TRANSPORT, TIMEOUT, RATE_LIMIT) trigger
    the ToolGateway's exponential backoff loop. All others are surfaced
    immediately so the LLM can react with a different strategy. This is
    the engineering form of CONSTITUTION's fourth prohibition,
    *No Mechanical Retry*: the runtime retries only failures that are
    structurally transient.
    """

    # Retry-eligible — the failure is transient w.r.t. the same call.
    TRANSPORT = "transport"          # network errors, connection refused, DNS, etc.
    TIMEOUT = "timeout"              # gateway/upstream did not respond in time
    RATE_LIMIT = "rate_limit"        # 429 / quota exhaustion

    # Not retry-eligible — repeating the same call cannot succeed.
    VALIDATION = "validation"        # input schema / argument validation failed
    PERMISSION = "permission"        # auth or missing capability
    LOGIC = "logic"                  # tool's own business logic returned a clean failure
    CONFIRMATION_REQUIRED = "confirmation_required"  # write tool gated on human approval
    UNEXPECTED = "unexpected"        # uncaught exception — never retried by default


_RETRY_ELIGIBLE_CATEGORIES: frozenset[ToolErrorCategory] = frozenset({
    ToolErrorCategory.TRANSPORT,
    ToolErrorCategory.TIMEOUT,
    ToolErrorCategory.RATE_LIMIT,
})


class ToolProvenance(BaseModel):
    """Where a capability came from.

    Populated for *imported* capabilities (e.g. MCP tools). A ``ToolSpec``
    whose ``provenance`` is ``None`` is implicitly local. Consumed by the
    permission policy (``origin`` / ``server_name`` match dimensions) and
    surfaced to trace + the LLM-facing formatters.

    Deliberately minimal for the First Iteration Slice: only ``origin`` and
    ``server_name``. The richer provenance the roadmap anticipates
    (authority, auth context, approval policy, timeout, protocol error
    class) belongs to the later ProtocolBridge work and is intentionally
    NOT modeled here -- CONSTITUTION: *No Premature Structuring*.
    """

    origin: str = "local"  # "local" | "mcp" | (future) "a2a", "connector"
    server_name: str | None = None  # remote server identity; None for local


class ToolSpec(BaseModel):
    """Specification of a tool."""

    name: str
    description: str
    input_schema: dict[str, Any]  # JSON Schema
    output_schema: dict[str, Any] | None = None  # JSON Schema

    # Capabilities and constraints
    side_effect: SideEffect = SideEffect.READ
    requires_confirmation: bool = False
    capabilities: list[str] = Field(default_factory=list)

    # Provenance -- where this capability came from. Optional and
    # backward-compatible (``None`` == implicit origin="local"). Like the
    # affordance fields below, it is NEVER sent to the provider
    # function-calling API; it is read only by the permission policy, trace,
    # and the LLM-facing formatters.
    provenance: ToolProvenance | None = None

    # Retry configuration. Default kept conservative: one retry buys forgiveness
    # for transient flap without masking a real failure (No Mechanical Retry).
    max_retries: int = 2
    retry_delay_ms: int = 1000
    timeout_ms: int = 30000

    # Affordance fields (for LLM understanding)
    # These are optional and backward-compatible. They are consumed only by
    # format_tool_for_llm() and ToolMatcher, NOT sent to OpenAI function calling API.
    when_to_use: str | None = None
    what_to_expect: str | None = None
    failure_meaning: str | None = None
    success_next_step: str | None = None

    # Categorization
    category: str | None = None  # "search", "file", "code", "web", "data", "shell"
    related_tools: list[str] = Field(default_factory=list)


class ToolCall(BaseModel):
    """A tool call to be executed."""

    id: str
    name: str
    arguments: dict[str, Any]
    # Caller-supplied idempotency token. Note: ``@arcana.tool`` function tools
    # receive only ``arguments`` (not ``idempotency_key``); setting this field
    # on a ``SideEffect.WRITE`` call is therefore an explicit caller guarantee
    # that the target operation is safe to retry (or handled by a custom
    # ``ToolProvider.execute(call)`` that consumes ``call.idempotency_key``).
    idempotency_key: str | None = None

    # Context
    run_id: str | None = None
    step_id: str | None = None
    # Causal parent for trace — the step_id of the LLM turn that emitted
    # this call. Propagated into TOOL_CALL trace events so ``arcana trace
    # flow`` and ``arcana trace explain`` can stitch the DAG together.
    parent_step_id: str | None = None


class ToolError(BaseModel):
    """Error from tool execution.

    The ``category`` field is the single source of truth for retry policy;
    ``is_retryable`` is derived. Tool authors classify; the runtime decides.
    """

    category: ToolErrorCategory
    message: str
    code: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_retryable(self) -> bool:
        return self.category in _RETRY_ELIGIBLE_CATEGORIES


class ToolResult(BaseModel):
    """Result of tool execution."""

    tool_call_id: str
    name: str
    success: bool
    output: Any | None = None
    error: ToolError | None = None

    # Execution metadata
    duration_ms: int | None = None
    retry_count: int = 0
    _recall_target_index: int | None = PrivateAttr(default=None)

    @property
    def output_str(self) -> str:
        """Get output as string for LLM consumption."""
        if self.error:
            return f"Error: {self.error.message}"
        if self.output is None:
            return "Success (no output)"
        if isinstance(self.output, str):
            return self.output
        import json

        return json.dumps(self.output, ensure_ascii=False)
