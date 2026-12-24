"""Internal tool execution, message formatting, spin-loop, and circuit-breaker helpers.

Extracted from ``ConversationAgent`` in v1.4.1 to keep ``conversation.py``
focused on turn orchestration while preserving 100% of existing tool execution,
cognitive primitive interception (``recall`` / ``pin`` / ``unpin``),
``ask_user`` handling, oversized-result spilling, and duplicate-call feedback.

Adds the lightweight **Error-Signature Circuit Breaker** (Prohibition #4 /
No Mechanical Retry): tracks consecutive identical error signatures
``(tool_name, error_category, error_code)`` per tool across turns — even when
the LLM mutates arguments to evade exact-argument spin-loop detection — and
injects a non-coercive ``[Runtime observation]`` diagnostic note once a
signature repeats ``>= 3`` consecutive times (resetting cleanly on success or
on a different error signature).

Layering: L1 (``arcana.runtime``) — never imports facade or SDK modules.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from arcana.contracts.llm import Message, MessageRole, ToolCallRequest
from arcana.contracts.state import AgentState
from arcana.contracts.streaming import StreamEvent
from arcana.contracts.tool import ASK_USER_TOOL_NAME, ToolCall, ToolResult

if TYPE_CHECKING:
    from arcana.contracts.trace import TraceContext
    from arcana.contracts.turn import TurnFacts
    from arcana.runtime.conversation import ConversationAgent

logger = logging.getLogger("arcana.runtime.conversation")

# Minimum characters for tool result truncation (safety floor).
_MIN_TOOL_RESULT_CHARS = 8000

# Consecutive identical error signatures for a tool before injecting a
# circuit-breaker diagnostic observation (internal constant; no public knob).
_ERROR_SIGNATURE_THRESHOLD = 3


def _fit_recall_json_within_limit(
    raw_output: str,
    max_chars: int,
    *,
    target_index: int | None = None,
) -> str:
    """Trim a ``recall`` JSON payload so its serialized length stays ``<= max_chars``.

    Unlike plain string slicing (which breaks JSON when dense newlines, quotes,
    or backslashes expand under ``json.dumps``), this helper binary-searches
    message content lengths against the actual serialized JSON length so the
    returned tool message is always valid JSON within ``max_chars``.

    When the payload comes from chunked ``handle_recall()``, ``returned_range``,
    ``next_offset``, and ``note`` are updated to match the trimmed prefix so a
    subsequent ``recall(offset=next_offset)`` resumes without skipping bytes.
    """
    if len(raw_output) <= max_chars:
        return raw_output
    try:
        payload = json.loads(raw_output)
    except (json.JSONDecodeError, TypeError):
        return raw_output[:max_chars] + f"\n[truncated: {len(raw_output)} chars total]"

    if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
        return raw_output[:max_chars] + f"\n[truncated: {len(raw_output)} chars total]"

    payload["truncated"] = True
    msgs = payload["messages"]

    raw_range = payload.get("returned_range")
    stored_val = payload.get("stored_chars")
    total_val = payload.get("total_chars")
    stored_chars: int | None = (
        stored_val
        if isinstance(stored_val, int) and not isinstance(stored_val, bool)
        else None
    )
    total_chars: int | None = (
        total_val
        if isinstance(total_val, int) and not isinstance(total_val, bool)
        else None
    )
    chunk_range: tuple[int, int] | None = None
    if (
        isinstance(raw_range, list)
        and len(raw_range) == 2
        and isinstance(raw_range[0], int)
        and not isinstance(raw_range[0], bool)
        and isinstance(raw_range[1], int)
        and not isinstance(raw_range[1], bool)
    ):
        chunk_range = (raw_range[0], raw_range[1])

    def _serialized_len() -> int:
        return len(json.dumps(payload, ensure_ascii=False))

    # Pre-compute authoritative tool message refs (t<turn>#c<ordinal>) from
    # structural turn + tool ordinal FIRST so literal "recall(ref='...')" examples
    # inside raw tool output can never spoof a sibling's ref pointer.
    import re as _re

    _OMITTED_MARKER_RE = _re.compile(
        r"\[(?:omitted|arcana:spilled)[^\]]*(?:recall\(ref='([^']+)'\)|ref=([^\s\]]+))[^\]]*\]"
    )
    turn_num_for_refs = payload.get("turn")
    sibling_ref_by_idx: dict[int, str] = {}
    tool_ord = 0
    for idx, m in enumerate(msgs):
        if not isinstance(m, dict):
            continue
        if m.get("role") == "tool":
            tool_ord += 1
            if isinstance(turn_num_for_refs, int) and not isinstance(turn_num_for_refs, bool):
                sibling_ref_by_idx[idx] = f"t{turn_num_for_refs}#c{tool_ord}"
                continue
        c_val = m.get("content")
        if isinstance(c_val, str):
            ref_m = _OMITTED_MARKER_RE.search(c_val)
            if ref_m:
                sibling_ref_by_idx[idx] = ref_m.group(1) or ref_m.group(2)

    def _sibling_stub(idx: int) -> str:
        ref = sibling_ref_by_idx.get(idx)
        if ref:
            return f"[omitted; use recall(ref='{ref}')]"
        return "[truncated]"

    preserved_sibling_note = ""

    def _refresh_preserved_sibling_note() -> None:
        """Build a clean sibling-ref guidance sentence from actually omitted siblings.

        Rebuilding directly from ``sibling_ref_by_idx`` guarantees Phase 2 never
        splices stale ``Returned chars ... offset=...`` clauses from an earlier
        pagination note (eliminating conflicting dual-offset instructions).
        """
        nonlocal preserved_sibling_note
        refs: list[str] = []
        for idx, m in enumerate(msgs):
            if idx == chunk_idx or idx not in sibling_ref_by_idx:
                continue
            if not isinstance(m, dict):
                continue
            c_val = m.get("content")
            if isinstance(c_val, str) and (
                c_val.startswith("[omitted")
                or f"recall(ref='{sibling_ref_by_idx[idx]}'" in c_val
                or f"ref={sibling_ref_by_idx[idx]}]" in c_val
            ):
                refs.append(sibling_ref_by_idx[idx])
        preserved_sibling_note = (
            " Other tool outputs omitted; inspect individually via recall(ref=...): "
            f"{', '.join(refs)}."
            if refs
            else ""
        )

    def _apply_slice(
        idx: int,
        orig_text: str,
        prefix_len: int,
        suffix_text: str,
        *,
        sync_chunk: bool,
        start_off: int,
        eff_stored: int,
        rep_total: int,
        stor_note: str,
        prev_note: Any,
    ) -> None:
        msgs[idx]["content"] = orig_text[:prefix_len] + suffix_text
        if sync_chunk:
            new_end = start_off + prefix_len
            payload["returned_range"] = [start_off, new_end]
            if new_end < eff_stored:
                payload["next_offset"] = new_end
                payload["note"] = (
                    f"Returned chars [{start_off}:{new_end}) of {rep_total}; "
                    f"call recall with offset={new_end} to continue."
                    f"{stor_note}{preserved_sibling_note}"
                )
            else:
                payload["next_offset"] = None
                payload["note"] = prev_note

    # Identify the paginated target message index: prefer explicit target_index
    # when provided so equal-length sibling messages can never be misidentified.
    chunk_idx: int | None = None
    if (
        isinstance(target_index, int)
        and not isinstance(target_index, bool)
        and 0 <= target_index < len(msgs)
    ):
        chunk_idx = target_index
    elif chunk_range is not None:
        expected_chunk_len = chunk_range[1] - chunk_range[0]
        best_chunk_key: tuple[int, int] | None = None
        for idx, m in enumerate(msgs):
            if (
                isinstance(m, dict)
                and isinstance(m.get("content"), str)
                and len(m["content"]) == expected_chunk_len
            ):
                is_tool = 1 if m.get("role") == "tool" else 0
                cand_key = (is_tool, idx)
                if best_chunk_key is None or cand_key > best_chunk_key:
                    best_chunk_key = cand_key
                    chunk_idx = idx

    def _fit_single_message_binary(
        idx: int,
        orig: str,
        *,
        sync_chunk: bool,
        min_prefix: int,
    ) -> int | None:
        """Binary-search largest prefix in ``[min_prefix, len(orig)]`` that fits ``max_chars``.

        Returns the chosen prefix length, or ``None`` if even ``min_prefix`` cannot fit.
        """
        reported_total = (
            total_chars
            if sync_chunk and total_chars is not None and total_chars > len(orig)
            else len(orig)
        )
        suffix = f"\n[truncated: {reported_total} chars total]"
        start_offset = chunk_range[0] if chunk_range is not None else 0
        orig_note = payload.get("note")
        effective_stored = (
            stored_chars if stored_chars is not None else reported_total
        )
        storage_note = (
            f" Stored verbatim content was truncated to {stored_chars} of "
            f"{total_chars} original chars due to storage cap; trailing "
            "content was not retained."
            if stored_chars is not None
            and total_chars is not None
            and stored_chars < total_chars
            else ""
        )

        # Verify lower bound fits before binary search
        _apply_slice(
            idx,
            orig,
            min_prefix,
            suffix,
            sync_chunk=sync_chunk,
            start_off=start_offset,
            eff_stored=effective_stored,
            rep_total=reported_total,
            stor_note=storage_note,
            prev_note=orig_note,
        )
        if _serialized_len() > max_chars:
            # Restore original before returning failure so caller can decide
            msgs[idx]["content"] = orig
            if sync_chunk:
                payload["note"] = orig_note
            return None

        lo, hi = min_prefix, len(orig)
        best_prefix = min_prefix
        while lo <= hi:
            mid = (lo + hi) // 2
            _apply_slice(
                idx,
                orig,
                mid,
                suffix,
                sync_chunk=sync_chunk,
                start_off=start_offset,
                eff_stored=effective_stored,
                rep_total=reported_total,
                stor_note=storage_note,
                prev_note=orig_note,
            )
            if _serialized_len() <= max_chars:
                best_prefix = mid
                lo = mid + 1
            else:
                hi = mid - 1
        _apply_slice(
            idx,
            orig,
            best_prefix,
            suffix,
            sync_chunk=sync_chunk,
            start_off=start_offset,
            eff_stored=effective_stored,
            rep_total=reported_total,
            stor_note=storage_note,
            prev_note=orig_note,
        )
        return best_prefix

    # Phase 1: Compact non-target messages FIRST so sibling payloads cannot
    # starve the paginated target chunk into zero-progress stalls, while
    # preserving actionable recall(ref='tN#cM') stubs for tool siblings.
    while _serialized_len() > max_chars:
        best_idx = -1
        best_len = 0
        for idx, m in enumerate(msgs):
            if idx == chunk_idx:
                continue
            if isinstance(m, dict) and isinstance(m.get("content"), str):
                stub = _sibling_stub(idx)
                clen = len(m["content"])
                if clen > best_len and m["content"] != stub and clen > len(stub):
                    best_len = clen
                    best_idx = idx
        if best_idx < 0 or best_len == 0:
            break

        stub_text = _sibling_stub(best_idx)
        orig_sibling: str = msgs[best_idx]["content"]
        # For paginated payloads, collapse tool siblings directly to their
        # compact ref stub so actionable recall(ref='tN#cM') pointers survive.
        if chunk_idx is not None and best_idx in sibling_ref_by_idx:
            msgs[best_idx]["content"] = stub_text
            if len(stub_text) >= best_len:
                break
            continue

        fitted = _fit_single_message_binary(
            best_idx,
            orig_sibling,
            sync_chunk=False,
            min_prefix=0,
        )
        if fitted is not None:
            break
        msgs[best_idx]["content"] = stub_text
        if len(msgs[best_idx]["content"]) >= best_len:
            break

    # Phase 2: If still over max_chars and we have a paginated target chunk,
    # shrink the target chunk while guaranteeing strictly forward progress
    # (prefix >= 1 whenever orig is non-empty).
    _refresh_preserved_sibling_note()
    if _serialized_len() > max_chars and chunk_idx is not None and chunk_range is not None:
        start_offset = chunk_range[0]
        orig_chunk: str = msgs[chunk_idx]["content"]
        min_needed = 1 if len(orig_chunk) > 0 else 0
        fitted = _fit_single_message_binary(
            chunk_idx,
            orig_chunk,
            sync_chunk=True,
            min_prefix=min_needed,
        )
        if fitted is None and len(msgs) > 1:
            # Sibling stubs themselves crowded out even 1 char of the target chunk;
            # retain ONLY the target chunk and mention omitted siblings in note.
            turn_val = payload.get("turn")
            omitted_count = len(msgs) - 1
            dropped_refs = [
                sibling_ref_by_idx[i]
                for i in range(len(msgs))
                if i != chunk_idx and i in sibling_ref_by_idx
            ]
            target_msg = msgs[chunk_idx]
            payload["messages"] = [target_msg]
            msgs = payload["messages"]
            chunk_idx = 0
            if dropped_refs:
                preserved_sibling_note = (
                    f" Omitted {omitted_count} other message(s) to fit context limit "
                    f"({max_chars} chars); inspect via recall(ref=...): "
                    f"{', '.join(dropped_refs)}."
                )
            elif isinstance(turn_val, int):
                preserved_sibling_note = (
                    f" Omitted {omitted_count} other message(s) from turn {turn_val} "
                    f"to fit context limit ({max_chars} chars)."
                )
            else:
                preserved_sibling_note = (
                    f" Omitted {omitted_count} other message(s) to fit context limit."
                )
            fitted = _fit_single_message_binary(
                0,
                orig_chunk,
                sync_chunk=True,
                min_prefix=min_needed,
            )
        if fitted is None:
            # Pathologically tiny max_chars: NEVER emit next_offset == start_offset
            # (which would cause an infinite pagination loop).
            payload["returned_range"] = [start_offset, start_offset]
            payload["next_offset"] = None
            payload["note"] = (
                f"Recalled chunk at offset={start_offset} could not fit within "
                f"max_chars={max_chars}; pagination stopped to avoid a zero-progress loop."
            )
            msgs[chunk_idx]["content"] = "[truncated]"

    # Safety invariant: never return next_offset <= start_offset when paginated.
    if chunk_range is not None:
        nxt = payload.get("next_offset")
        if isinstance(nxt, int) and not isinstance(nxt, bool) and nxt <= chunk_range[0]:
            payload["next_offset"] = None

    result = json.dumps(payload, ensure_ascii=False)
    if len(result) <= max_chars:
        return result

    minimal = {
        "turn": payload.get("turn"),
        "found": payload.get("found", True),
        "truncated": True,
        "messages": [],
        "next_offset": None,
        "note": (
            f"Recalled payload ({len(raw_output)} chars) exceeded context limit "
            f"({max_chars} chars)."
        ),
    }
    return json.dumps(minimal, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Tool schemas & token estimation
# ---------------------------------------------------------------------------


def ask_user_tool_schema() -> dict[str, object]:
    """Return the ``ask_user`` tool definition in OpenAI function-calling format."""
    from arcana.runtime.ask_user import ASK_USER_SPEC
    from arcana.tool_gateway.formatter import format_tool_for_llm

    return {
        "type": "function",
        "function": {
            "name": ASK_USER_SPEC.name,
            "description": format_tool_for_llm(ASK_USER_SPEC),
            "parameters": ASK_USER_SPEC.input_schema,
        },
    }


def cognitive_tool_schemas(cognitive_handler: Any) -> list[dict[str, Any]]:
    """Return tool definitions for enabled cognitive primitives.

    When ``cognitive_primitives`` is empty (default), returns an empty list
    and no tools are injected into the LLM's tool list. If ``pin`` is enabled,
    ``unpin`` is also exposed (they form a symmetric pair).
    """
    from arcana.runtime.cognitive import (
        PIN_SPEC,
        PIN_TOOL_NAME,
        RECALL_SPEC,
        RECALL_TOOL_NAME,
        UNPIN_SPEC,
    )
    from arcana.tool_gateway.formatter import format_tool_for_llm

    specs: list[Any] = []
    enabled = cognitive_handler.enabled
    if RECALL_TOOL_NAME in enabled:
        specs.append(RECALL_SPEC)
    if PIN_TOOL_NAME in enabled:
        specs.append(PIN_SPEC)
        specs.append(UNPIN_SPEC)  # unpin rides with pin

    return [
        {
            "type": "function",
            "function": {
                "name": s.name,
                "description": format_tool_for_llm(s),
                "parameters": s.input_schema,
            },
        }
        for s in specs
    ]


def estimate_tool_tokens(tools: list[dict[str, object]] | None) -> int:
    """Estimate tokens consumed by tool schemas in the request."""
    if not tools:
        return 0
    from arcana.context.builder import estimate_tokens

    return sum(estimate_tokens(json.dumps(t)) for t in tools)


def inject_tool_calling_hint(
    messages: list[Message],
    active_tools: list[dict[str, Any]] | None,
    *,
    provider: str,
    default_hint: str | None,
    provider_hints: dict[str, str],
) -> list[Message]:
    """Inject the resolved tool-calling hint as an extra leading system block."""
    if not active_tools:
        return messages
    hint = provider_hints.get(provider) or default_hint
    if not hint:
        return messages
    hint_msg = Message(role=MessageRole.SYSTEM, content=hint)
    insert_idx = 0
    for i, m in enumerate(messages):
        if m.role == MessageRole.SYSTEM:
            insert_idx = i + 1
        else:
            break
    return messages[:insert_idx] + [hint_msg] + messages[insert_idx:]


def prepare_initial_tools(
    agent: ConversationAgent,
    goal: str,
) -> tuple[list[dict[str, Any]] | None, int]:
    """Select initial tool schemas (lazy or eager) and estimate their token cost."""
    if agent._lazy_registry:
        agent._lazy_registry.reset()
        agent._lazy_registry.select_initial_tools(goal)
        active_tools: list[dict[str, Any]] | None = (
            agent._lazy_registry.to_openai_tools() or []
        )
        assert active_tools is not None
        active_tools.append(agent._ask_user_tool_schema())
        active_tools.extend(agent._cognitive_tool_schemas())
        tool_token_cost = (
            agent._lazy_registry.tool_token_estimate
            + agent._ask_user_token_cost
            + agent._cognitive_token_cost
        )
        return active_tools, tool_token_cost
    active_tools = agent._get_current_tools()
    return active_tools, agent._estimate_tool_tokens(active_tools)


def refresh_lazy_tools(
    agent: ConversationAgent,
    tool_calls: list[ToolCallRequest],
    active_tools: list[dict[str, Any]] | None,
    tool_token_cost: int,
) -> tuple[list[dict[str, Any]] | None, int]:
    """Load any on-demand lazy tools referenced by ``tool_calls`` and refresh token cost."""
    if not agent._lazy_registry:
        return active_tools, tool_token_cost

    from arcana.runtime.cognitive import is_cognitive_tool

    for tc in tool_calls:
        if tc.name != ASK_USER_TOOL_NAME and not is_cognitive_tool(tc.name):
            agent._lazy_registry.get_tool_on_demand(tc.name)
    updated_tools: list[dict[str, Any]] = agent._lazy_registry.to_openai_tools() or []
    updated_tools.append(agent._ask_user_tool_schema())
    updated_tools.extend(agent._cognitive_tool_schemas())
    updated_cost = (
        agent._lazy_registry.tool_token_estimate
        + agent._ask_user_token_cost
        + agent._cognitive_token_cost
    )
    return updated_tools, updated_cost


# ---------------------------------------------------------------------------
# Tool execution & cognitive primitive interception
# ---------------------------------------------------------------------------


async def execute_tools(
    agent: ConversationAgent,
    tool_calls: list[ToolCallRequest],
    *,
    run_id: str = "",
    trace_ctx: Any = None,
) -> tuple[list[ToolResult], list[StreamEvent]]:
    """Execute tool calls via ToolGateway/channel, intercepting ask_user & cognitive tools.

    Returns ``(results, extra_events)`` with ``results`` ordered identically to
    ``tool_calls`` and ``extra_events`` containing any ``INPUT_NEEDED`` events.
    """
    results: list[ToolResult] = []
    extra_events: list[StreamEvent] = []

    for tc in tool_calls:
        logger.debug(
            "Tool call: %s(%s)",
            tc.name,
            tc.arguments[:200] if tc.arguments else "",
        )

    from arcana.runtime.cognitive import is_cognitive_tool

    ask_user_calls: list[ToolCallRequest] = []
    cognitive_calls: list[ToolCallRequest] = []
    gateway_tool_calls: list[ToolCallRequest] = []

    for tc in tool_calls:
        if tc.name == ASK_USER_TOOL_NAME:
            ask_user_calls.append(tc)
        elif is_cognitive_tool(tc.name):
            cognitive_calls.append(tc)
        else:
            gateway_tool_calls.append(tc)

    # Built-in ask_user (bypass ToolGateway)
    for tc in ask_user_calls:
        try:
            args = json.loads(tc.arguments) if tc.arguments else {}
        except json.JSONDecodeError:
            args = {}
        question = args.get("question", "")

        extra_events.append(
            agent._events.emit_input_needed(run_id=run_id, question=question)
        )

        answer = await agent._ask_user_handler.handle(question)
        results.append(
            ToolResult(
                tool_call_id=tc.id,
                name=ASK_USER_TOOL_NAME,
                success=True,
                output=answer,
            )
        )

    # Built-in cognitive primitives (recall / pin / unpin)
    for tc in cognitive_calls:
        result = agent._handle_cognitive_tool_call(tc, run_id=run_id)
        results.append(result)

    # Regular tool calls via channel (preferred) or ToolGateway
    if gateway_tool_calls:
        if not agent._channel and not agent.tool_gateway:
            for tc in gateway_tool_calls:
                results.append(
                    ToolResult(
                        tool_call_id=tc.id,
                        name=tc.name,
                        success=False,
                        output=(
                            f"Tool '{tc.name}' cannot be executed: no tools are registered. "
                            "Register tools with: Runtime(tools=[your_tool_function]) "
                            "or @arcana.tool decorator."
                        ),
                    )
                )
        else:
            gw_calls: list[ToolCall] = []
            parent_step_id = getattr(agent, "_current_turn_step_id", None)
            for tc in gateway_tool_calls:
                try:
                    args = json.loads(tc.arguments) if tc.arguments else {}
                except json.JSONDecodeError:
                    args = {"_raw": tc.arguments}
                gw_calls.append(
                    ToolCall(
                        id=tc.id,
                        name=tc.name,
                        arguments=args,
                        run_id=run_id,
                        parent_step_id=parent_step_id,
                    )
                )
            if agent._channel:
                gw_results = await agent._channel.execute_many(gw_calls)
            else:
                assert agent.tool_gateway is not None
                gw_results = await agent.tool_gateway.call_many(
                    gw_calls, trace_ctx=trace_ctx
                )
            results.extend(gw_results)

    for result in results:
        if result.success:
            logger.debug(
                "Tool result: %s -> %s",
                result.name,
                result.output_str[:200] if result.output_str else "",
            )
        else:
            logger.debug(
                "Tool failed: %s -> %s",
                result.name,
                result.output_str[:200] if result.output_str else "",
            )

    # Restore input order (finding F4): consume each result at most once by id,
    # preserving multiplicity so colliding/empty tool_call_ids never drop results.
    remaining: dict[str, list[ToolResult]] = {}
    for r in results:
        remaining.setdefault(r.tool_call_id, []).append(r)
    ordered: list[ToolResult] = []
    for tc in tool_calls:
        bucket = remaining.get(tc.id)
        if bucket:
            ordered.append(bucket.pop(0))
    leftovers = [r for bucket in remaining.values() for r in bucket]
    return ordered + leftovers, extra_events


def handle_cognitive_tool_call(
    agent: ConversationAgent,
    tc: ToolCallRequest,
    *,
    run_id: str,
) -> ToolResult:
    """Service a single ``recall`` / ``pin`` / ``unpin`` tool call."""
    from arcana.contracts.cognitive import (
        PinRequest,
        RecallRequest,
        UnpinRequest,
    )
    from arcana.runtime.cognitive import (
        PIN_TOOL_NAME,
        RECALL_TOOL_NAME,
        UNPIN_TOOL_NAME,
    )

    try:
        args = json.loads(tc.arguments) if tc.arguments else {}
    except json.JSONDecodeError:
        args = {}

    result_payload: dict[str, Any]
    recall_target_index: int | None = None
    success = True
    try:
        if tc.name == RECALL_TOOL_NAME:
            recall_req = RecallRequest.model_validate(args)
            recall_result = agent._cognitive_handler.handle_recall(recall_req)
            success = recall_result.found
            recall_target_index = recall_result._paginated_index
            result_payload = recall_result.model_dump()
        elif tc.name == PIN_TOOL_NAME:
            pin_req = PinRequest.model_validate(args)
            pin_result = agent._cognitive_handler.handle_pin(
                pin_req,
                current_turn=agent._current_turn,
            )
            success = pin_result.pinned
            result_payload = pin_result.model_dump()
            if pin_result.pinned and hasattr(
                agent._context_builder, "set_pin_state"
            ):
                agent._context_builder.set_pin_state(
                    agent._cognitive_handler.pin_state,
                )
            if (
                pin_result.pinned
                and not pin_result.already_pinned
                and pin_result.pin_id
                and agent._run_log is not None
            ):
                pin_entry = agent._cognitive_handler.pin_state.find_by_id(
                    pin_result.pin_id
                )
                if pin_entry is not None:
                    agent._run_log.append_pin(
                        pin_entry.model_dump(mode="json"),
                        turn=agent._current_turn if agent._current_turn >= 1 else None,
                    )
        elif tc.name == UNPIN_TOOL_NAME:
            unpin_req = UnpinRequest.model_validate(args)
            unpin_result = agent._cognitive_handler.handle_unpin(unpin_req)
            success = unpin_result.unpinned
            result_payload = unpin_result.model_dump()
            if hasattr(agent._context_builder, "set_pin_state"):
                agent._context_builder.set_pin_state(
                    agent._cognitive_handler.pin_state,
                )
            if unpin_result.unpinned and agent._run_log is not None:
                agent._run_log.append_unpin(
                    unpin_result.pin_id,
                    turn=agent._current_turn if agent._current_turn >= 1 else None,
                )
        else:  # pragma: no cover — defensive
            result_payload = {
                "error": "unknown_cognitive_primitive",
                "name": tc.name,
            }
            success = False
    except Exception as e:  # noqa: BLE001 — invalid args -> structured result
        result_payload = {
            "error": "invalid_arguments",
            "detail": str(e),
        }
        success = False

    agent._emit_cognitive_primitive_event(
        run_id=run_id,
        primitive=tc.name,
        args=args,
        result=result_payload,
    )

    res = ToolResult(
        tool_call_id=tc.id,
        name=tc.name,
        success=success,
        output=json.dumps(result_payload, ensure_ascii=False),
    )
    res._recall_target_index = recall_target_index
    return res


def add_tool_messages(
    agent: ConversationAgent,
    messages: list[Message],
    facts: TurnFacts,
    results: list[ToolResult],
) -> list[Message]:
    """Append assistant ``tool_calls`` message + ``role=TOOL`` result messages."""
    tool_call_requests = [
        ToolCallRequest(
            id=tc.id,
            name=tc.name,
            arguments=tc.arguments,
            extra_content=tc.extra_content,
        )
        for tc in facts.tool_calls
    ]
    messages.append(
        Message(
            role=MessageRole.ASSISTANT,
            content=facts.assistant_text,
            tool_calls=tool_call_requests,
        )
    )

    max_chars = max(
        agent._context_builder.budget.total_window,
        _MIN_TOOL_RESULT_CHARS,
    )
    strategy = getattr(agent._context_builder, "_strategy", None)
    strategy_mode = getattr(strategy, "mode", "adaptive")
    spill_chars = getattr(strategy, "tool_result_spill_chars", None)
    spill_preview_chars = getattr(strategy, "tool_result_spill_preview_chars", 800)
    recall_enabled = bool(getattr(agent._context_builder, "_recall_enabled", False))

    from arcana.runtime.cognitive import is_cognitive_tool
    from arcana.utils.tokens import estimate_tokens

    for call_idx, result in enumerate(results, start=1):
        raw_output = result.output_str
        verbatim: str | None = None
        if (
            result.success
            and recall_enabled
            and strategy_mode != "off"
            and not is_cognitive_tool(result.name)
            and isinstance(spill_chars, int)
            and spill_chars > 0
            and raw_output
            and len(raw_output) > spill_chars
        ):
            verbatim_max_chars = max(max_chars - 2048, 200_000)
            if len(raw_output) > verbatim_max_chars:
                verbatim = (
                    raw_output[:verbatim_max_chars]
                    + f"\n[truncated: {len(raw_output)} chars total]"
                )
            else:
                verbatim = raw_output
            half = max(spill_preview_chars // 2, 100)
            if len(raw_output) > half * 2:
                omitted = len(raw_output) - half * 2
                preview = (
                    f"{raw_output[:half]}\n"
                    f"... [omitted {omitted} chars] ...\n"
                    f"{raw_output[-half:]}"
                )
            else:
                preview = raw_output[:spill_preview_chars]
            orig_tok = estimate_tokens(raw_output)
            turn_num = agent._current_turn if agent._current_turn >= 1 else None
            ref_str = (
                f"t{turn_num}#c{call_idx}"
                if turn_num is not None
                else f"c{call_idx}"
            )
            tool_part = f" tool={result.name}" if result.name else ""
            recall_part = (
                f' · recall(ref="{ref_str}")'
                if turn_num is not None
                else ""
            )
            content = (
                f"[arcana:spilled ref={ref_str}{tool_part} "
                f"was≈{orig_tok}tok ({len(raw_output)} chars){recall_part}]\n"
                f"{preview}"
            )
        else:
            content = raw_output
            if content and len(content) > max_chars:
                if result.name == "recall":
                    content = _fit_recall_json_within_limit(
                        content,
                        max_chars,
                        target_index=result._recall_target_index,
                    )
                else:
                    content = (
                        content[:max_chars]
                        + f"\n[truncated: {len(raw_output)} chars total]"
                    )
        tool_msg = Message(
            role=MessageRole.TOOL,
            content=content,
            tool_call_id=result.tool_call_id,
        )
        tool_msg._tool_success = result.success
        if verbatim is not None:
            tool_msg._verbatim_content = verbatim
        messages.append(tool_msg)

    return messages


def diagnose_tool_failure(agent: ConversationAgent, result: ToolResult) -> str:
    """Generate a diagnostic recovery prompt for a failed tool call."""
    if result.error:
        from arcana.runtime.diagnosis.diagnoser import diagnose_tool_error

        diagnosis = diagnose_tool_error(
            tool_name=result.name,
            tool_error=result.error,
            available_tools=agent._get_tool_names(),
        )
        return diagnosis.to_recovery_prompt()

    return (
        f"[System] Tool '{result.name}' failed with an unknown error. "
        "Please adjust your approach or try an alternative."
    )


# ---------------------------------------------------------------------------
# Spin-loop & Error-Signature Circuit Breaker tracking
# ---------------------------------------------------------------------------


def _canonicalize_args(raw_args: str | None) -> str:
    """Return a canonical JSON representation of tool arguments."""
    try:
        return json.dumps(
            json.loads(raw_args) if raw_args else {},
            sort_keys=True,
            ensure_ascii=False,
        )
    except (ValueError, TypeError):
        return raw_args or ""


def seed_seen_tool_calls(
    messages: list[Message],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Seed exact-argument repeat-call tracking from prior assistant tool calls."""
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    assistant_turn = 0
    for msg in messages:
        if msg.role == MessageRole.ASSISTANT:
            assistant_turn += 1
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    key = (tc.name, _canonicalize_args(tc.arguments))
                    if key in seen:
                        seen[key]["count"] += 1
                    else:
                        seen[key] = {"first_turn": assistant_turn, "count": 1}
    return seen


def extract_error_signature(result: ToolResult) -> tuple[str, str, str]:
    """Extract canonical ``(tool_name, error_category, error_code)`` for a failed call."""
    if result.error is not None:
        cat = result.error.category
        cat_str = cat.value if hasattr(cat, "value") else str(cat)
        code_str = result.error.code or ""
        return (result.name, cat_str, code_str)
    return (result.name, "unknown", "")


class _ToolCallTracker:
    """Tracks repeat-call spin loops and consecutive error signatures across turns.

    Non-coercive (Constitution Principle 4 & Prohibition #4): produces
    ``[Runtime observation]`` diagnostic strings for the LLM to act on rather
    than hijacking control flow.
    """

    def __init__(
        self,
        *,
        has_input_handler: bool = False,
        seen_tool_calls: dict[tuple[str, str], dict[str, Any]] | None = None,
        error_signature_threshold: int = _ERROR_SIGNATURE_THRESHOLD,
    ) -> None:
        self._has_input_handler = has_input_handler
        self._seen_tool_calls: dict[tuple[str, str], dict[str, Any]] = (
            seen_tool_calls if seen_tool_calls is not None else {}
        )
        self._ask_user_no_handler_count = 0
        self._error_signature_threshold = error_signature_threshold
        # Maps tool_name -> (last_error_signature, consecutive_count)
        self._error_signatures: dict[str, tuple[tuple[str, str, str], int]] = {}

    @classmethod
    def for_loop(
        cls,
        *,
        messages: list[Message],
        is_resume: bool,
        has_input_handler: bool,
    ) -> _ToolCallTracker:
        """Create a tracker initialized for a fresh or resumed turn loop."""
        seen = seed_seen_tool_calls(messages) if is_resume else {}
        return cls(
            has_input_handler=has_input_handler,
            seen_tool_calls=seen,
        )

    def consecutive_error_count(self, tool_name: str) -> int:
        """Return the current consecutive identical-signature failure count for ``tool_name``."""
        entry = self._error_signatures.get(tool_name)
        return entry[1] if entry is not None else 0

    def record_and_observe(
        self,
        tool_calls: list[ToolCallRequest],
        results: list[ToolResult],
        *,
        current_turn: int,
    ) -> list[str]:
        """Record a turn's tool outcomes and return any diagnostic observation notes."""
        notes: list[str] = []

        for tc, res in zip(tool_calls, results, strict=False):
            if tc.name == ASK_USER_TOOL_NAME and not self._has_input_handler:
                self._ask_user_no_handler_count += 1
                if self._ask_user_no_handler_count >= 2:
                    notes.append(
                        f"`{ASK_USER_TOOL_NAME}` has now been called "
                        f"{self._ask_user_no_handler_count} times, but no interactive user "
                        "handler is configured for this run. Further `ask_user` calls "
                        "will continue returning the same fallback notice — proceed "
                        "using the information already available."
                    )
                continue

            # 1. Exact-argument spin-loop detection
            canon_args = _canonicalize_args(tc.arguments)
            key = (tc.name, canon_args)
            if key in self._seen_tool_calls:
                entry = self._seen_tool_calls[key]
                entry["count"] += 1
                args_preview = (
                    canon_args[:100] + "..." if len(canon_args) > 100 else canon_args
                )
                res_text = res.output_str or ""
                res_preview = (
                    res_text[:160] + "..." if len(res_text) > 160 else res_text
                )
                notes.append(
                    f"Identical tool call `{tc.name}({args_preview})` was already "
                    f"executed on turn {entry['first_turn']} (called {entry['count']} "
                    f"times with the same arguments) and returned: {res_preview!r}. "
                    "Calling it again with identical arguments is unlikely to yield "
                    "new information — consider proceeding with the result you have, "
                    "trying different arguments, or answering directly."
                )
            else:
                self._seen_tool_calls[key] = {
                    "first_turn": current_turn,
                    "count": 1,
                }

            # 2. Error-signature circuit breaker (catches argument-mutating retry loops)
            if res.success:
                self._error_signatures.pop(tc.name, None)
            else:
                sig = extract_error_signature(res)
                prev = self._error_signatures.get(tc.name)
                if prev is not None and prev[0] == sig:
                    count = prev[1] + 1
                else:
                    count = 1
                self._error_signatures[tc.name] = (sig, count)

                if count >= self._error_signature_threshold:
                    tool_name, err_cat, err_code = sig
                    code_part = f", code={err_code}" if err_code else ""
                    sig_label = f"({tool_name}, category={err_cat}{code_part})"
                    notes.append(
                        f"Repeating error signature detected for tool `{tool_name}`: "
                        f"{sig_label} has failed {count} consecutive times "
                        "(even across different arguments). "
                        "Continuing to retry this failing path is unlikely to succeed — "
                        "change your approach, switch to a different tool, or stop "
                        "retrying and report the blocker directly."
                    )

        return notes


@dataclass
class _ToolTurnBox:
    """Mutable holder carrying updated conversation state out of ``run_turn_tools``."""

    messages: list[Message]
    active_tools: list[dict[str, Any]] | None
    tool_token_cost: int


async def run_turn_tools(
    agent: ConversationAgent,
    *,
    state: AgentState,
    facts: TurnFacts,
    run_id: str,
    trace_ctx: TraceContext,
    tracker: _ToolCallTracker,
    out: _ToolTurnBox,
) -> AsyncGenerator[StreamEvent, None]:
    """Steps 7a-10b: Load lazy tools, execute calls, emit events, diagnose & track loops."""
    logger.debug(
        "LLM requested %d tool call(s): %s",
        len(facts.tool_calls),
        [tc.name for tc in facts.tool_calls],
    )
    out.active_tools, out.tool_token_cost = refresh_lazy_tools(
        agent, facts.tool_calls, out.active_tools, out.tool_token_cost
    )

    tool_start_times: dict[str, float] = {}
    for tc in facts.tool_calls:
        tool_start_times[tc.id] = time.monotonic()
        try:
            tc_args_parsed = json.loads(tc.arguments) if tc.arguments else {}
        except json.JSONDecodeError:
            tc_args_parsed = {}
        if not isinstance(tc_args_parsed, dict):
            tc_args_parsed = {}
        yield await agent._events.emit_tool_start(
            run_id=run_id,
            turn=agent._current_turn,
            step_id=str(state.current_step),
            tool_name=tc.name,
            tool_call_id=tc.id,
            arguments=tc_args_parsed,
        )

    results, ask_user_events = await agent._execute_tools(
        facts.tool_calls, run_id=run_id, trace_ctx=trace_ctx
    )
    for ev in ask_user_events:
        yield ev

    out.messages = agent._add_tool_messages(out.messages, facts, results)

    for result in results:
        duration_ms: int | None = None
        start_t = tool_start_times.get(result.tool_call_id or "")
        if start_t is not None:
            duration_ms = int((time.monotonic() - start_t) * 1000)
        yield await agent._events.emit_tool_end(
            run_id=run_id,
            turn=agent._current_turn,
            step_id=str(state.current_step),
            result=result,
            duration_ms=duration_ms,
        )

    for result in results:
        yield agent._events.emit_tool_result(run_id=run_id, result=result)

    # Step 10a: Diagnose first failed tool -> inject recovery guidance
    for result in results:
        if not result.success:
            diagnosis = agent._diagnose_tool_failure(result)
            out.messages.append(Message(role=MessageRole.USER, content=diagnosis))
            break

    # Step 10b: Spin-loop + Error-Signature Circuit Breaker observations
    observation_notes = tracker.record_and_observe(
        facts.tool_calls,
        results,
        current_turn=agent._current_turn,
    )
    if observation_notes:
        out.messages.append(
            Message(
                role=MessageRole.USER,
                content="[Runtime observation] " + " ".join(observation_notes),
            )
        )
