"""ToolGateway - central orchestrator for tool execution."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from arcana.contracts.guardrail import (
    GuardrailAction,
    GuardrailDecision,
    GuardrailEntry,
    ToolGuardrailRequest,
)
from arcana.contracts.permission import (
    PermissionAction,
    PermissionDecision,
    PermissionPolicy,
    PermissionRequest,
)
from arcana.contracts.tool import (
    SideEffect,
    ToolCall,
    ToolError,
    ToolErrorCategory,
    ToolResult,
    ToolSpec,
)
from arcana.contracts.trace import (
    EventType,
    GuardrailDecisionRecord,
    ToolCallRecord,
    TraceEvent,
)
from arcana.tool_gateway.base import ToolExecutionError, ToolProvider
from arcana.tool_gateway.execution_backend import ExecutionBackend, InProcessBackend
from arcana.tool_gateway.validators import validate_arguments
from arcana.utils.hashing import canonical_hash

if TYPE_CHECKING:
    from arcana.contracts.trace import TraceContext
    from arcana.tool_gateway.registry import ToolRegistry
    from arcana.trace.writer import TraceWriter


class AuthorizationError(Exception):
    """Raised when a tool call is not authorized."""

    def __init__(self, tool_name: str, missing_capabilities: list[str]) -> None:
        self.tool_name = tool_name
        self.missing_capabilities = missing_capabilities
        super().__init__(
            f"Tool '{tool_name}' requires capabilities "
            f"{missing_capabilities} which are not granted"
        )


class ConfirmationRequired(Exception):
    """Raised when a tool call requires human confirmation."""

    def __init__(self, tool_call: ToolCall, spec: ToolSpec) -> None:
        self.tool_call = tool_call
        self.spec = spec
        super().__init__(
            f"Tool '{tool_call.name}' (side_effect={spec.side_effect.value}) "
            f"requires confirmation before execution"
        )


def _compose_confirmation_callbacks(
    parent_cb: Callable[..., Any] | None,
    child_cb: Callable[..., Any] | None,
) -> Callable[..., Any] | None:
    """Compose two confirmation callbacks with monotonic logical AND.

    When only one callback is set (or both reference the same callable),
    returns it directly. When both are set, ``parent_cb`` must approve first
    before ``child_cb`` is consulted so a per-run/per-session handler can
    narrow, but never bypass, a runtime-level confirmation handler.
    """
    if parent_cb is None:
        return child_cb
    if child_cb is None or child_cb is parent_cb:
        return parent_cb

    async def _combined(tool_call: ToolCall, spec: ToolSpec) -> bool:
        first = parent_cb(tool_call, spec)
        if inspect.isawaitable(first):
            first = await first
        if not first:
            return False
        second = child_cb(tool_call, spec)
        if inspect.isawaitable(second):
            second = await second
        return bool(second)

    return _combined


_UNSET_GUARDRAIL_CB: Any = object()


class ToolGateway:
    """
    Central orchestrator for tool execution.

    Pipeline: Resolve → Authorize → Validate → Idempotency → Confirm → Execute+Retry → Audit

    Responsibilities:
    1. Authorization - checks agent capabilities against tool requirements
    2. Validation - validates arguments against input_schema
    3. Idempotency - caches results for duplicate idempotency_keys
    4. Confirmation - gates write tools behind confirmation callback
    5. Retry - retries retryable errors with exponential backoff
    6. Audit - logs every call to trace as ToolCallRecord
    """

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        trace_writer: TraceWriter | None = None,
        granted_capabilities: set[str] | None = None,
        permission_policy: PermissionPolicy | None = None,
        confirmation_callback: Callable[[ToolCall, ToolSpec], Awaitable[bool]] | None = None,
        guardrail_confirmation_callback: Any = _UNSET_GUARDRAIL_CB,
        guardrails: list[Callable[[ToolGuardrailRequest], Any] | GuardrailEntry] | None = None,
        backend: ExecutionBackend | None = None,
        idempotency_cache_limit: int | None = 1024,
    ) -> None:
        """
        Initialize the ToolGateway.

        Args:
            registry: Tool registry with registered providers
            trace_writer: Optional trace writer for audit logging
            granted_capabilities: Set of capabilities granted to this agent
            permission_policy: Optional structured allow/deny/ask policy.
                When omitted, the legacy capability + confirmation behavior is preserved.
            confirmation_callback: Async callback for write confirmation.
                If None and a write tool is called, ConfirmationRequired is raised.
            guardrails: Optional tool-call boundary checks. Each guardrail
                receives a ``ToolGuardrailRequest`` and returns a
                ``GuardrailDecision`` or awaitable. Guardrails can block,
                warn, redact arguments, or require approval; they do not
                choose tools or alter agent strategy. A bare callable
                applies to every tool; wrap it in ``GuardrailEntry`` with a
                ``matcher`` pattern to scope it to matching tool names.
            backend: Execution backend for tool isolation.
                Defaults to InProcessBackend (current behavior, zero overhead).
            idempotency_cache_limit: Maximum number of ``ToolResult`` entries
                retained in the idempotency cache. Defaults to ``1024``.
                ``None`` keeps unbounded retention -- matches pre-v0.8.2
                behaviour and is an explicit opt-in for callers that
                genuinely need it. ``int >= 0`` caps the cache at that size
                via LRU eviction; ``0`` disables dedup entirely (every
                insert is immediately evicted). Negative values raise
                ``ValueError``.
        """
        if idempotency_cache_limit is not None and idempotency_cache_limit < 0:
            raise ValueError(
                f"idempotency_cache_limit must be None or >= 0, got {idempotency_cache_limit}"
            )

        self.registry = registry
        self.trace_writer = trace_writer
        self.granted_capabilities = granted_capabilities or set()
        self.permission_policy = permission_policy
        self.confirmation_callback = confirmation_callback
        self._explicit_guardrail_confirmation_callback: Any = guardrail_confirmation_callback
        self.guardrails = list(guardrails or [])
        # Normalized view used by _apply_guardrails: bare callables are
        # wrapped as match-everything entries. ``guardrails`` keeps the
        # objects as given (scoped gateways copy it through unchanged).
        self._guardrail_entries: list[GuardrailEntry] = [
            g if isinstance(g, GuardrailEntry) else GuardrailEntry(guardrail=g)
            for g in self.guardrails
        ]
        self.backend = backend if backend is not None else InProcessBackend()

        self._idempotency_cache_limit = idempotency_cache_limit
        self._idempotency_cache: OrderedDict[str, ToolResult] = OrderedDict()
        self._cache_lock = asyncio.Lock()

    @property
    def guardrail_confirmation_callback(self) -> Any:
        """Dynamic guardrail approver: inherits ``confirmation_callback`` unless explicitly set."""
        if self._explicit_guardrail_confirmation_callback is _UNSET_GUARDRAIL_CB:
            return self.confirmation_callback
        return self._explicit_guardrail_confirmation_callback

    @guardrail_confirmation_callback.setter
    def guardrail_confirmation_callback(self, value: Any) -> None:
        self._explicit_guardrail_confirmation_callback = value

    async def close(self) -> None:
        """Release backend resources."""
        await self.backend.cleanup()
        async with self._cache_lock:
            self._idempotency_cache.clear()

    async def call(
        self,
        tool_call: ToolCall,
        *,
        trace_ctx: TraceContext | None = None,
    ) -> ToolResult:
        """
        Execute a tool call through the full gateway pipeline.

        Args:
            tool_call: The tool call to execute
            trace_ctx: Optional trace context for audit logging

        Returns:
            ToolResult with output or error
        """
        # 1. Resolve provider
        provider = self.registry.get(tool_call.name)
        if provider is None:
            available = self.registry.list_tools()
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                success=False,
                error=ToolError(
                    category=ToolErrorCategory.VALIDATION,
                    message=(
                        f"Tool '{tool_call.name}' not found in registry. "
                        f"Available tools: {available}. "
                        f"Check the tool name for typos or register it with Runtime(tools=[...])."
                    ),
                    code="TOOL_NOT_FOUND",
                ),
            )

        spec = provider.spec

        # 2. Authorize
        missing = self._check_capabilities(spec)
        if missing:
            self._log_authorization_failure(tool_call, missing, trace_ctx)
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                success=False,
                error=ToolError(
                    category=ToolErrorCategory.PERMISSION,
                    message=f"Missing capabilities: {', '.join(missing)}",
                    code="UNAUTHORIZED",
                ),
            )

        # 3. Structured permission policy
        permission_decision = self._evaluate_permission(spec)
        if (
            permission_decision is not None
            and permission_decision.action == PermissionAction.DENY
        ):
            result = ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                success=False,
                error=ToolError(
                    category=ToolErrorCategory.PERMISSION,
                    message=permission_decision.reason,
                    code="PERMISSION_DENIED",
                ),
            )
            if trace_ctx:
                self._log_tool_call(
                    tool_call,
                    result,
                    spec,
                    trace_ctx,
                    metadata=self._permission_metadata(permission_decision, spec),
                )
            return result

        # 4. Tool-call guardrails
        guarded_call, guardrail_result, guardrail_decision = await self._apply_guardrails(
            tool_call,
            spec,
            trace_ctx,
        )
        if guardrail_result is not None:
            if trace_ctx:
                metadata = self._permission_metadata(permission_decision, spec)
                if guardrail_decision is not None:
                    metadata["guardrail_decision"] = guardrail_decision.model_dump(
                        mode="json",
                        exclude_none=True,
                    )
                self._log_tool_call(
                    guarded_call,
                    guardrail_result,
                    spec,
                    trace_ctx,
                    metadata=metadata,
                )
            return guardrail_result
        tool_call = guarded_call

        # 5. Validate arguments
        validation_error = validate_arguments(spec, tool_call.arguments)
        if validation_error is not None:
            result = ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                success=False,
                error=validation_error,
            )
            if trace_ctx:
                self._log_tool_call(
                    tool_call,
                    result,
                    spec,
                    trace_ctx,
                    metadata=self._permission_metadata(permission_decision, spec),
                )
            return result

        # 6. Check idempotency cache (lock held through execute to prevent duplicate runs)
        if tool_call.idempotency_key is not None:
            async with self._cache_lock:
                cached = self._idempotency_cache.get(tool_call.idempotency_key)
                if cached is not None:
                    self._idempotency_cache.move_to_end(tool_call.idempotency_key)
                    return cached

                # 7. Confirm (write tools or policy ask)
                confirmation_result = await self._confirm_execution(
                    tool_call,
                    spec,
                    permission_decision=permission_decision,
                )
                if confirmation_result is not None:
                    if trace_ctx:
                        self._log_tool_call(
                            tool_call,
                            confirmation_result,
                            spec,
                            trace_ctx,
                            metadata=self._permission_metadata(permission_decision, spec),
                        )
                    return confirmation_result

                # 8. Execute with retry
                result = await self._execute_with_retry(provider, tool_call, spec)

                # 9. Cache result
                self._idempotency_cache[tool_call.idempotency_key] = result
                if self._idempotency_cache_limit is not None:
                    while len(self._idempotency_cache) > self._idempotency_cache_limit:
                        self._idempotency_cache.popitem(last=False)
        else:
            # No idempotency key — skip cache entirely
            confirmation_result = await self._confirm_execution(
                tool_call,
                spec,
                permission_decision=permission_decision,
            )
            if confirmation_result is not None:
                if trace_ctx:
                    self._log_tool_call(
                        tool_call,
                        confirmation_result,
                        spec,
                        trace_ctx,
                        metadata=self._permission_metadata(permission_decision, spec),
                    )
                return confirmation_result
            result = await self._execute_with_retry(provider, tool_call, spec)

        # 10. Audit
        if trace_ctx:
            self._log_tool_call(
                tool_call,
                result,
                spec,
                trace_ctx,
                metadata=self._permission_metadata(permission_decision, spec),
            )

        return result

    async def call_many_concurrent(
        self,
        tool_calls: list[ToolCall],
        *,
        trace_ctx: TraceContext | None = None,
    ) -> list[ToolResult]:
        """
        Execute ALL tool calls concurrently via asyncio.gather.

        Every call runs in parallel regardless of side effect type.
        Individual failures are caught gracefully — one failing tool
        does not block or cancel the others.  Result order matches
        the input ``tool_calls`` order.
        """
        if not tool_calls:
            return []

        tasks = [self.call(tc, trace_ctx=trace_ctx) for tc in tool_calls]
        raw_results = await asyncio.gather(*tasks, return_exceptions=True)

        results: list[ToolResult] = []
        for tc, raw in zip(tool_calls, raw_results, strict=True):
            if isinstance(raw, BaseException):
                results.append(
                    ToolResult(
                        tool_call_id=tc.id,
                        name=tc.name,
                        success=False,
                        error=ToolError(
                            category=ToolErrorCategory.UNEXPECTED,
                            message=f"Unexpected error executing '{tc.name}': {raw}",
                            code="GATHER_EXCEPTION",
                        ),
                    )
                )
            else:
                results.append(raw)

        return results

    async def call_many(
        self,
        tool_calls: list[ToolCall],
        *,
        trace_ctx: TraceContext | None = None,
    ) -> list[ToolResult]:
        """
        Execute multiple tool calls.

        Read-only tools run concurrently; write tools run sequentially.
        """
        read_calls: list[tuple[int, ToolCall]] = []
        write_calls: list[tuple[int, ToolCall]] = []

        for i, tc in enumerate(tool_calls):
            provider = self.registry.get(tc.name)
            if provider and provider.spec.side_effect == SideEffect.WRITE:
                write_calls.append((i, tc))
            else:
                read_calls.append((i, tc))

        results: list[tuple[int, ToolResult]] = []

        # Run read tools concurrently
        if read_calls:
            read_tasks = [
                self.call(tc, trace_ctx=trace_ctx) for _, tc in read_calls
            ]
            read_results = await asyncio.gather(*read_tasks)
            for (idx, _), result in zip(read_calls, read_results, strict=True):
                results.append((idx, result))

        # Run write tools sequentially
        for idx, tc in write_calls:
            result = await self.call(tc, trace_ctx=trace_ctx)
            results.append((idx, result))

        # Sort by original index
        results.sort(key=lambda x: x[0])
        return [r for _, r in results]

    def _check_capabilities(self, spec: ToolSpec) -> list[str]:
        """Return list of missing capabilities, empty if authorized."""
        required = set(spec.capabilities)
        missing = required - self.granted_capabilities
        return sorted(missing)

    def _evaluate_permission(self, spec: ToolSpec) -> PermissionDecision | None:
        """Evaluate optional structured permission policy for a tool spec."""
        if self.permission_policy is None:
            return None
        request = PermissionRequest.from_tool_spec(spec)
        return self.permission_policy.evaluate(request)

    async def _apply_guardrails(
        self,
        tool_call: ToolCall,
        spec: ToolSpec,
        trace_ctx: TraceContext | None,
    ) -> tuple[ToolCall, ToolResult | None, GuardrailDecision | None]:
        """Run configured tool-call guardrails before validation/execution."""
        current_call = tool_call
        last_decision: GuardrailDecision | None = None

        skipped_guardrails: list[str] = []
        for entry in self._guardrail_entries:
            # Matcher scoping: a non-matching guardrail is skipped for this
            # call. This never loosens any other boundary -- permission
            # policy, validation, and confirmation still run below. Skips are
            # recorded on the next logged GUARDRAIL_DECISION so they are not
            # silently invisible in the audit trail.
            if not entry.matches(current_call.name):
                skipped_guardrails.append(
                    getattr(entry.guardrail, "__name__", type(entry.guardrail).__name__)
                )
                continue
            request = ToolGuardrailRequest.from_tool_call(
                tool_name=current_call.name,
                arguments=current_call.arguments,
                spec=spec,
            )
            raw_decision = entry.guardrail(request)
            if inspect.isawaitable(raw_decision):
                raw_decision = await raw_decision
            if raw_decision is None:
                continue
            if not isinstance(raw_decision, GuardrailDecision):
                raw_decision = GuardrailDecision.model_validate(raw_decision)
            decision = raw_decision
            last_decision = decision
            self._log_guardrail_decision(
                decision, request, spec, trace_ctx,
                skipped_guardrails=skipped_guardrails,
            )

            if decision.action in (GuardrailAction.ALLOW, GuardrailAction.WARN):
                continue

            if decision.action == GuardrailAction.REDACT:
                if decision.redacted_arguments is None:
                    result = self._guardrail_error_result(
                        current_call,
                        decision,
                        category=ToolErrorCategory.VALIDATION,
                        code="GUARDRAIL_REDACTION_MISSING",
                    )
                    return current_call, result, decision
                current_call = current_call.model_copy(
                    update={"arguments": decision.redacted_arguments}
                )
                continue

            if decision.action == GuardrailAction.REQUIRE_APPROVAL:
                guardrail_cb = self.guardrail_confirmation_callback
                if guardrail_cb is None:
                    result = self._guardrail_error_result(
                        current_call,
                        decision,
                        category=ToolErrorCategory.CONFIRMATION_REQUIRED,
                        code="GUARDRAIL_APPROVAL_REQUIRED",
                    )
                    return current_call, result, decision
                raw_confirm = guardrail_cb(current_call, spec)
                confirmed = (
                    bool(await raw_confirm)
                    if inspect.isawaitable(raw_confirm)
                    else bool(raw_confirm)
                )
                if not confirmed:
                    result = self._guardrail_error_result(
                        current_call,
                        decision,
                        category=ToolErrorCategory.CONFIRMATION_REQUIRED,
                        code="CONFIRMATION_REJECTED",
                    )
                    return current_call, result, decision
                continue

            if decision.action == GuardrailAction.BLOCK:
                result = self._guardrail_error_result(
                    current_call,
                    decision,
                    category=ToolErrorCategory.PERMISSION,
                    code="GUARDRAIL_BLOCKED",
                )
                return current_call, result, decision

        return current_call, None, last_decision

    @staticmethod
    def _guardrail_error_result(
        tool_call: ToolCall,
        decision: GuardrailDecision,
        *,
        category: ToolErrorCategory,
        code: str,
    ) -> ToolResult:
        """Build a ToolResult for a blocking guardrail decision."""
        return ToolResult(
            tool_call_id=tool_call.id,
            name=tool_call.name,
            success=False,
            error=ToolError(
                category=category,
                message=decision.reason,
                code=code,
                details={
                    "guardrail": decision.guardrail_name,
                    "action": decision.action.value,
                    **decision.details,
                },
            ),
        )

    def _log_guardrail_decision(
        self,
        decision: GuardrailDecision,
        request: ToolGuardrailRequest,
        spec: ToolSpec,
        trace_ctx: TraceContext | None,
        *,
        skipped_guardrails: list[str] | None = None,
    ) -> None:
        """Write a GUARDRAIL_DECISION trace event."""
        if not self.trace_writer or trace_ctx is None:
            return

        details = dict(decision.details)
        details["tool_name"] = request.tool_name
        details["side_effect"] = spec.side_effect.value
        if skipped_guardrails:
            details["skipped_guardrails"] = list(skipped_guardrails)
        if spec.provenance is not None:
            details["provenance"] = spec.provenance.model_dump(mode="json")
        if decision.redacted_arguments is not None:
            details["redacted_arguments_digest"] = canonical_hash(
                decision.redacted_arguments
            )

        record = GuardrailDecisionRecord(
            guardrail_name=decision.guardrail_name,
            boundary=request.boundary,
            action=decision.action.value,
            subject_digest=request.arguments_digest,
            reason=decision.reason,
            details=details,
        )
        event = TraceEvent(
            run_id=trace_ctx.run_id,
            task_id=trace_ctx.task_id,
            step_id=trace_ctx.new_step_id(),
            event_type=EventType.GUARDRAIL_DECISION,
            metadata=record.model_dump(mode="json", exclude_none=True),
        )
        self.trace_writer.write(event)

    @staticmethod
    def _permission_metadata(
        decision: PermissionDecision | None,
        spec: ToolSpec,
    ) -> dict[str, Any]:
        """Build trace metadata for a permission decision + capability provenance.

        Provenance is emitted only for imported capabilities (``spec.provenance``
        is not ``None``); local tools carry no provenance entry. This is the
        ``traced`` half of the roadmap's permission/provenance requirement.
        """
        metadata: dict[str, Any] = {}
        if decision is not None:
            metadata["permission_decision"] = decision.model_dump(mode="json")
        if spec.provenance is not None:
            metadata["provenance"] = spec.provenance.model_dump(mode="json")
        return metadata

    async def _check_idempotency(self, key: str | None) -> ToolResult | None:
        """Return cached result if idempotency key was seen before."""
        if key is None:
            return None
        async with self._cache_lock:
            return self._idempotency_cache.get(key)

    async def _cache_result(self, key: str | None, result: ToolResult) -> None:
        """Store result in idempotency cache."""
        if key is None:
            return
        async with self._cache_lock:
            self._idempotency_cache[key] = result

    async def _confirm_execution(
        self,
        tool_call: ToolCall,
        spec: ToolSpec,
        *,
        permission_decision: PermissionDecision | None = None,
    ) -> ToolResult | None:
        """
        Gate execution behind confirmation for write tools.

        Returns None if confirmed (proceed with execution).
        Returns ToolResult if rejected or confirmation required.
        """
        policy_requires_approval = (
            permission_decision is not None
            and permission_decision.action == PermissionAction.ASK
        )
        if (
            not policy_requires_approval
            and spec.side_effect != SideEffect.WRITE
            and not spec.requires_confirmation
        ):
            return None

        if self.confirmation_callback is None:
            reason = (
                permission_decision.reason
                if policy_requires_approval and permission_decision is not None
                else (
                    f"Tool '{tool_call.name}' requires human confirmation. "
                    "Pass confirmation_handler=... to Runtime(), run(), or chat()."
                )
            )
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                success=False,
                error=ToolError(
                    category=ToolErrorCategory.CONFIRMATION_REQUIRED,
                    message=reason,
                    code="CONFIRMATION_REQUIRED",
                ),
            )

        decision = self.confirmation_callback(tool_call, spec)
        confirmed = bool(await decision) if inspect.isawaitable(decision) else bool(decision)
        if not confirmed:
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                success=False,
                error=ToolError(
                    category=ToolErrorCategory.CONFIRMATION_REQUIRED,
                    message=(
                        permission_decision.reason
                        if policy_requires_approval and permission_decision is not None
                        else f"Execution of '{tool_call.name}' was rejected"
                    ),
                    code="CONFIRMATION_REJECTED",
                ),
            )

        return None  # Confirmed, proceed

    async def _execute_with_retry(
        self,
        provider: ToolProvider,
        call: ToolCall,
        spec: ToolSpec,
    ) -> ToolResult:
        """
        Execute tool with retry for retryable errors.

        Uses exponential backoff: retry_delay_ms * 2^attempt.

        Side-effect safety: non-idempotent ``SideEffect.WRITE`` tools never
        auto-retry on timeout or transport failures (retrying an uncertain
        write risks duplicate side effects). Pass ``call.idempotency_key`` to
        explicitly declare that a write call is safe to retry (note: function
        tools wrapped by ``@arcana.tool`` do not receive ``idempotency_key`` in
        their kwargs, so setting it means either the caller guarantees the tool
        is idempotent or a custom ``ToolProvider`` enforces deduplication using
        ``call.idempotency_key``).
        """
        last_error: ToolError | None = None
        can_retry_side_effect = (
            spec.side_effect != SideEffect.WRITE or bool(call.idempotency_key)
        )

        for attempt in range(1 + spec.max_retries):
            start_ms = int(time.monotonic() * 1000)

            try:
                result = await asyncio.wait_for(
                    self.backend.execute(provider, call),
                    timeout=spec.timeout_ms / 1000.0,
                )
                result.duration_ms = int(time.monotonic() * 1000) - start_ms
                result.retry_count = attempt

                if result.success:
                    return result

                # Check if error is retryable and safe under side-effect rules
                if (
                    can_retry_side_effect
                    and result.error
                    and result.error.is_retryable
                    and attempt < spec.max_retries
                ):
                    delay = spec.retry_delay_ms * (2**attempt) / 1000.0
                    await asyncio.sleep(delay)
                    last_error = result.error
                    continue

                return result

            except TimeoutError:
                last_error = ToolError(
                    category=ToolErrorCategory.TIMEOUT,
                    message=f"Tool '{call.name}' timed out after {spec.timeout_ms}ms",
                    code="TIMEOUT",
                )
                if can_retry_side_effect and attempt < spec.max_retries:
                    delay = spec.retry_delay_ms * (2**attempt) / 1000.0
                    await asyncio.sleep(delay)
                    continue
                break

            except ToolExecutionError as e:
                # Tool authors flag transient failures via ``e.retryable``.
                # Map to TRANSPORT (transient w.r.t. the same call) vs LOGIC
                # (the tool itself decided this attempt won't succeed again).
                category = (
                    ToolErrorCategory.TRANSPORT if e.retryable else ToolErrorCategory.LOGIC
                )
                last_error = ToolError(
                    category=category,
                    message=str(e),
                    code=e.error_code,
                )
                if can_retry_side_effect and e.retryable and attempt < spec.max_retries:
                    delay = spec.retry_delay_ms * (2**attempt) / 1000.0
                    await asyncio.sleep(delay)
                    continue
                break

            except Exception as e:
                last_error = ToolError(
                    category=ToolErrorCategory.UNEXPECTED,
                    message=str(e),
                    code="UNEXPECTED",
                )
                break  # Don't retry unexpected errors

        # All attempts exhausted
        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            success=False,
            error=last_error,
            duration_ms=int(time.monotonic() * 1000) - start_ms,
            retry_count=min(attempt, spec.max_retries),
        )

    def _log_tool_call(
        self,
        tool_call: ToolCall,
        result: ToolResult,
        spec: ToolSpec,
        trace_ctx: TraceContext,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Write a TraceEvent with ToolCallRecord for audit."""
        if not self.trace_writer:
            return

        result_data: Any = result.output
        record = ToolCallRecord(
            name=tool_call.name,
            args_digest=canonical_hash(tool_call.arguments),
            idempotency_key=tool_call.idempotency_key,
            result_digest=canonical_hash(result_data) if result_data is not None else None,
            error=result.error.message if result.error else None,
            # F5: keep the ToolErrorCategory so "a new error category appeared"
            # is a detectable signal, not just a free-text message.
            error_category=result.error.category.value if result.error else None,
            duration_ms=result.duration_ms,
            side_effect=spec.side_effect.value,
        )

        event_metadata = dict(metadata) if metadata else {}
        if result.error and result.error.code:
            event_metadata.setdefault("error_code", result.error.code)

        event = TraceEvent(
            run_id=trace_ctx.run_id,
            task_id=trace_ctx.task_id,
            step_id=tool_call.step_id or trace_ctx.new_step_id(),
            parent_step_id=tool_call.parent_step_id,
            event_type=EventType.TOOL_CALL,
            tool_call=record,
            metadata=event_metadata,
        )
        self.trace_writer.write(event)

    def _log_authorization_failure(
        self,
        tool_call: ToolCall,
        missing: list[str],
        trace_ctx: TraceContext | None,
    ) -> None:
        """Audit unauthorized tool call attempts."""
        if not self.trace_writer or not trace_ctx:
            return

        record = ToolCallRecord(
            name=tool_call.name,
            args_digest=canonical_hash(tool_call.arguments),
            error=f"UNAUTHORIZED: missing capabilities {missing}",
            # A missing-capability rejection is a permission denial, the most
            # fundamental authority boundary. Emit the same evidence shape as
            # the policy-deny path so it is counted as a denial (F5) and not
            # mislabeled as a generic execution error.
            error_category=ToolErrorCategory.PERMISSION.value,
        )

        event = TraceEvent(
            run_id=trace_ctx.run_id,
            task_id=trace_ctx.task_id,
            step_id=tool_call.step_id or trace_ctx.new_step_id(),
            parent_step_id=tool_call.parent_step_id,
            event_type=EventType.TOOL_CALL,
            tool_call=record,
            metadata={
                "error_code": "UNAUTHORIZED",
                "permission_decision": {
                    "action": "deny",
                    "reason": f"missing capabilities {missing}",
                },
            },
        )
        self.trace_writer.write(event)
