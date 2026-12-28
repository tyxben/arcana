"""Internal recall JSON budget fitting and tool-result spill/truncation helpers.

Extracted from ``_tool_runner.py`` to keep recall pagination/truncation sizing,
oversized-result spilling, and inline truncation logic cohesive and decoupled
from tool execution dispatch and spin-loop/circuit-breaker tracking.

Layering: L1 (``arcana.runtime``) — never imports facade, SDK, or eval modules.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arcana.contracts.tool import ToolResult

# Minimum characters for tool result truncation (safety floor).
_MIN_TOOL_RESULT_CHARS = 8000

# Verbatim spill storage bounds (preserves full outputs for subsequent recall()).
_VERBATIM_HEADROOM_CHARS = 2048
_VERBATIM_MIN_MAX_CHARS = 200_000
_MIN_SPILL_PREVIEW_HALF_CHARS = 100

# Matches omitted/spilled marker refs when a payload lacks structural turn metadata.
_OMITTED_MARKER_RE = re.compile(
    r"\[(?:omitted|arcana:spilled)[^\]]*(?:recall\(ref='([^']+)'\)|ref=([^\s\]]+))[^\]]*\]"
)


# ---------------------------------------------------------------------------
# Recall pagination & JSON budget-fitting helpers
# ---------------------------------------------------------------------------


def _as_non_bool_int(value: Any) -> int | None:
    """Return ``value`` if it is an ``int`` (and not a ``bool``), else ``None``."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _truncate_plain_text(raw_output: str, max_chars: int) -> str:
    """Slice plain text to ``max_chars`` with a total-length truncation suffix."""
    return raw_output[:max_chars] + f"\n[truncated: {len(raw_output)} chars total]"


def _parse_chunk_range(raw_range: Any) -> tuple[int, int] | None:
    """Parse a valid ``[start, end]`` pagination range from a recall payload."""
    if not isinstance(raw_range, list) or len(raw_range) != 2:
        return None
    start = _as_non_bool_int(raw_range[0])
    end = _as_non_bool_int(raw_range[1])
    if start is None or end is None:
        return None
    return (start, end)


def _extract_sibling_refs(payload: dict[str, Any], msgs: list[Any]) -> dict[int, str]:
    """Pre-compute authoritative ``t<turn>#c<ordinal>`` refs for sibling tool messages.

    Derives refs from structural turn + tool ordinal FIRST so literal
    ``recall(ref='...')`` examples inside raw tool output can never spoof a
    sibling's ref pointer.
    """
    turn_num = _as_non_bool_int(payload.get("turn"))
    sibling_ref_by_idx: dict[int, str] = {}
    tool_ord = 0
    for idx, msg in enumerate(msgs):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "tool":
            tool_ord += 1
            if turn_num is not None:
                sibling_ref_by_idx[idx] = f"t{turn_num}#c{tool_ord}"
                continue
        content_val = msg.get("content")
        if isinstance(content_val, str):
            ref_match = _OMITTED_MARKER_RE.search(content_val)
            if ref_match:
                sibling_ref_by_idx[idx] = ref_match.group(1) or ref_match.group(2)
    return sibling_ref_by_idx


def _sibling_stub(idx: int, sibling_ref_by_idx: dict[int, str]) -> str:
    """Build the compact replacement stub for an omitted sibling message."""
    ref = sibling_ref_by_idx.get(idx)
    if ref:
        return f"[omitted; use recall(ref='{ref}')]"
    return "[truncated]"


def _find_paginated_target_index(
    msgs: list[Any],
    *,
    target_index: int | None,
    chunk_range: tuple[int, int] | None,
) -> int | None:
    """Identify the paginated target message index inside a recall payload.

    Prefers an explicit ``target_index`` when provided so equal-length sibling
    messages can never be misidentified.
    """
    explicit = _as_non_bool_int(target_index)
    if explicit is not None and 0 <= explicit < len(msgs):
        return explicit
    if chunk_range is None:
        return None

    expected_chunk_len = chunk_range[1] - chunk_range[0]
    chunk_idx: int | None = None
    best_chunk_key: tuple[int, int] | None = None
    for idx, msg in enumerate(msgs):
        if (
            isinstance(msg, dict)
            and isinstance(msg.get("content"), str)
            and len(msg["content"]) == expected_chunk_len
        ):
            is_tool = 1 if msg.get("role") == "tool" else 0
            cand_key = (is_tool, idx)
            if best_chunk_key is None or cand_key > best_chunk_key:
                best_chunk_key = cand_key
                chunk_idx = idx
    return chunk_idx


def _build_preserved_sibling_note(
    msgs: list[Any],
    *,
    chunk_idx: int | None,
    sibling_ref_by_idx: dict[int, str],
) -> str:
    """Build a clean sibling-ref guidance sentence from actually omitted siblings.

    Rebuilding directly from ``sibling_ref_by_idx`` guarantees Phase 2 never
    splices stale ``Returned chars ... offset=...`` clauses from an earlier
    pagination note (eliminating conflicting dual-offset instructions).
    """
    refs: list[str] = []
    for idx, msg in enumerate(msgs):
        if idx == chunk_idx or idx not in sibling_ref_by_idx:
            continue
        if not isinstance(msg, dict):
            continue
        content_val = msg.get("content")
        ref = sibling_ref_by_idx[idx]
        if isinstance(content_val, str) and (
            content_val.startswith("[omitted")
            or f"recall(ref='{ref}'" in content_val
            or f"ref={ref}]" in content_val
        ):
            refs.append(ref)
    if not refs:
        return ""
    return (
        " Other tool outputs omitted; inspect individually via recall(ref=...): "
        f"{', '.join(refs)}."
    )


def _build_dropped_siblings_note(
    payload: dict[str, Any],
    *,
    omitted_count: int,
    dropped_refs: list[str],
    max_chars: int,
) -> str:
    """Build the omission note when sibling stubs had to be dropped completely."""
    if dropped_refs:
        return (
            f" Omitted {omitted_count} other message(s) to fit context limit "
            f"({max_chars} chars); inspect via recall(ref=...): "
            f"{', '.join(dropped_refs)}."
        )
    turn_val = payload.get("turn")
    if isinstance(turn_val, int):
        return (
            f" Omitted {omitted_count} other message(s) from turn {turn_val} "
            f"to fit context limit ({max_chars} chars)."
        )
    return f" Omitted {omitted_count} other message(s) to fit context limit."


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
        return _truncate_plain_text(raw_output, max_chars)

    if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
        return _truncate_plain_text(raw_output, max_chars)

    payload["truncated"] = True
    msgs: list[Any] = payload["messages"]

    stored_chars = _as_non_bool_int(payload.get("stored_chars"))
    total_chars = _as_non_bool_int(payload.get("total_chars"))
    chunk_range = _parse_chunk_range(payload.get("returned_range"))
    sibling_ref_by_idx = _extract_sibling_refs(payload, msgs)
    chunk_idx = _find_paginated_target_index(
        msgs,
        target_index=target_index,
        chunk_range=chunk_range,
    )
    preserved_sibling_note = ""

    def _serialized_len() -> int:
        return len(json.dumps(payload, ensure_ascii=False))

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

    def _fit_single_message_binary(
        idx: int,
        orig: str,
        *,
        sync_chunk: bool,
        min_prefix: int,
    ) -> int | None:
        """Binary-search largest prefix in ``[min_prefix, len(orig)]`` fitting ``max_chars``.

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
        for idx, msg in enumerate(msgs):
            if idx == chunk_idx:
                continue
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                stub = _sibling_stub(idx, sibling_ref_by_idx)
                clen = len(msg["content"])
                if clen > best_len and msg["content"] != stub and clen > len(stub):
                    best_len = clen
                    best_idx = idx
        if best_idx < 0 or best_len == 0:
            break

        stub_text = _sibling_stub(best_idx, sibling_ref_by_idx)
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
    preserved_sibling_note = _build_preserved_sibling_note(
        msgs,
        chunk_idx=chunk_idx,
        sibling_ref_by_idx=sibling_ref_by_idx,
    )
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
            preserved_sibling_note = _build_dropped_siblings_note(
                payload,
                omitted_count=omitted_count,
                dropped_refs=dropped_refs,
                max_chars=max_chars,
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
        nxt = _as_non_bool_int(payload.get("next_offset"))
        if nxt is not None and nxt <= chunk_range[0]:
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
# Tool result size budgeting, spill preview, and inline truncation helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolResultBudget:
    """Resolved per-turn sizing & spill configuration for tool result messages."""

    max_chars: int
    strategy_mode: str = "adaptive"
    spill_chars: int | None = None
    spill_preview_chars: int = 800
    recall_enabled: bool = False


def resolve_tool_result_budget(context_builder: Any) -> ToolResultBudget:
    """Resolve inline max-char ceiling and spill settings from ``context_builder``."""
    max_chars = max(
        int(context_builder.budget.total_window),
        _MIN_TOOL_RESULT_CHARS,
    )
    strategy = getattr(context_builder, "_strategy", None)
    raw_mode = getattr(strategy, "mode", "adaptive")
    strategy_mode = raw_mode if isinstance(raw_mode, str) else "adaptive"
    spill_chars = _as_non_bool_int(getattr(strategy, "tool_result_spill_chars", None))
    raw_preview = _as_non_bool_int(
        getattr(strategy, "tool_result_spill_preview_chars", 800)
    )
    spill_preview_chars = raw_preview if raw_preview is not None else 800
    recall_enabled = bool(getattr(context_builder, "_recall_enabled", False))
    return ToolResultBudget(
        max_chars=max_chars,
        strategy_mode=strategy_mode,
        spill_chars=spill_chars,
        spill_preview_chars=spill_preview_chars,
        recall_enabled=recall_enabled,
    )


def should_spill_tool_result(
    result: ToolResult,
    raw_output: str,
    budget: ToolResultBudget,
) -> bool:
    """Return True when an oversized tool result should spill to a preview placeholder."""
    if not (
        result.success
        and budget.recall_enabled
        and budget.strategy_mode != "off"
        and budget.spill_chars is not None
        and budget.spill_chars > 0
        and raw_output
        and len(raw_output) > budget.spill_chars
    ):
        return False

    from arcana.runtime.cognitive import is_cognitive_tool

    return not is_cognitive_tool(result.name)


def build_spill_preview(raw_output: str, spill_preview_chars: int) -> str:
    """Build a head+tail preview snippet for a spilled tool output."""
    half = max(spill_preview_chars // 2, _MIN_SPILL_PREVIEW_HALF_CHARS)
    if len(raw_output) > half * 2:
        omitted = len(raw_output) - half * 2
        return (
            f"{raw_output[:half]}\n"
            f"... [omitted {omitted} chars] ...\n"
            f"{raw_output[-half:]}"
        )
    return raw_output[:spill_preview_chars]


def build_spilled_tool_content(
    raw_output: str,
    *,
    tool_name: str,
    call_idx: int,
    turn_num: int | None,
    budget: ToolResultBudget,
) -> tuple[str, str]:
    """Return ``(placeholder_content, verbatim_content)`` for a spilled tool result."""
    from arcana.utils.tokens import estimate_tokens

    verbatim_max_chars = max(
        budget.max_chars - _VERBATIM_HEADROOM_CHARS,
        _VERBATIM_MIN_MAX_CHARS,
    )
    if len(raw_output) > verbatim_max_chars:
        verbatim = _truncate_plain_text(raw_output, verbatim_max_chars)
    else:
        verbatim = raw_output

    preview = build_spill_preview(raw_output, budget.spill_preview_chars)
    orig_tok = estimate_tokens(raw_output)
    ref_str = f"t{turn_num}#c{call_idx}" if turn_num is not None else f"c{call_idx}"
    tool_part = f" tool={tool_name}" if tool_name else ""
    recall_part = f' · recall(ref="{ref_str}")' if turn_num is not None else ""
    placeholder = (
        f"[arcana:spilled ref={ref_str}{tool_part} "
        f"was≈{orig_tok}tok ({len(raw_output)} chars){recall_part}]\n"
        f"{preview}"
    )
    return placeholder, verbatim


def fit_inline_tool_content(
    raw_output: str,
    *,
    tool_name: str,
    max_chars: int,
    recall_target_index: int | None = None,
) -> str:
    """Enforce ``max_chars`` on an inline (non-spilled) tool result."""
    if not raw_output or len(raw_output) <= max_chars:
        return raw_output
    if tool_name == "recall":
        return _fit_recall_json_within_limit(
            raw_output,
            max_chars,
            target_index=recall_target_index,
        )
    return _truncate_plain_text(raw_output, max_chars)


def budget_tool_result_content(
    result: ToolResult,
    *,
    call_idx: int,
    turn_num: int | None,
    budget: ToolResultBudget,
) -> tuple[str, str | None]:
    """Format a tool result into ``(message_content, optional_verbatim_content)``."""
    raw_output = result.output_str
    if should_spill_tool_result(result, raw_output, budget):
        placeholder, verbatim = build_spilled_tool_content(
            raw_output,
            tool_name=result.name,
            call_idx=call_idx,
            turn_num=turn_num,
            budget=budget,
        )
        return placeholder, verbatim

    content = fit_inline_tool_content(
        raw_output,
        tool_name=result.name,
        max_chars=budget.max_chars,
        recall_target_index=result._recall_target_index,
    )
    return content, None
