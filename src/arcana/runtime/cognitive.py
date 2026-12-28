"""Cognitive handler — services recall / pin / unpin tool invocations.

This is the runtime-side counterpart of ``arcana.contracts.cognitive``. The
handler is owned by a ``ConversationAgent`` (session-local) and is invoked
from ``_execute_tools`` when the LLM calls one of the cognitive primitive
tool names. No handler work goes through ``ToolGateway`` — same interception
pattern as ``ask_user``.

Design notes:

- Recall delegates to ``TraceReader`` (or an in-memory conversation log
  fallback) — no parallel trace parsing.
- Pin is idempotent by SHA-256 of content. The framework never auto-unpins
  and never truncates existing pins; pin requests that would exceed the
  budget cap are rejected with a structured ``PinResult`` the LLM can act on.
- The handler never calls a primitive on the LLM's behalf, and never inserts
  hint text into prompts. Primitives are a door the LLM may open.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from arcana.contracts.cognitive import (
    PinEntry,
    PinRequest,
    PinResult,
    PinState,
    RecallRequest,
    RecallResult,
    UnpinRequest,
    UnpinResult,
    _content_hash,
)
from arcana.contracts.tool import SideEffect, ToolSpec

if TYPE_CHECKING:
    from arcana.trace.reader import TraceReader

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tool specs (shown to the LLM when the primitive is enabled)
# ---------------------------------------------------------------------------

RECALL_TOOL_NAME = "recall"
PIN_TOOL_NAME = "pin"
UNPIN_TOOL_NAME = "unpin"


RECALL_SPEC = ToolSpec(
    name=RECALL_TOOL_NAME,
    description=(
        "Retrieve the full original content of a past turn, bypassing any "
        "working-set compression. Use when you need exact wording of an "
        "earlier message that may have been compressed or summarized. "
        "Supports chunked paging via `offset` and `limit` for large payloads."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "turn": {
                "type": "integer",
                "description": "Turn number (1-indexed) to recall. Optional if 'ref' is provided.",
            },
            "ref": {
                "type": "string",
                "description": (
                    "Addressable reference from a compression marker, e.g. 't7' "
                    "or sub-turn 't7#c2'. Optional if 'turn' is provided."
                ),
            },
            "include": {
                "type": "string",
                "enum": ["all", "assistant_only", "tool_calls"],
                "description": (
                    "Filter which messages to return from that turn. "
                    "Default 'all'."
                ),
            },
            "offset": {
                "type": "integer",
                "minimum": 0,
                "description": (
                    "0-indexed character offset for chunked recall (default 0). "
                    "When a recall result returns `truncated=true` and a non-null "
                    "`next_offset`, call `recall(ref=..., offset=next_offset)` to "
                    "read the next chunk."
                ),
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "description": (
                    "Optional maximum characters to return in this page. "
                    "Omit to use the default context-window-aware page size."
                ),
            },
        },
        "required": [],
    },
    when_to_use=(
        "When you need the exact wording of an earlier message that may "
        "have been compressed or dropped from the working set, or to page "
        "through a large spilled tool result. Useful for verifying specific "
        "details of a plan, assumption, or conclusion stated earlier."
    ),
    what_to_expect=(
        "A structured result with `found`, `turn`, `messages` (list of "
        "role/content dicts), pagination metadata (`total_chars`, `stored_chars`, "
        "`returned_range`, `truncated`, `next_offset`), and optional `note`. "
        "When `truncated` is true and `next_offset` is non-null, call "
        "`recall(ref=..., offset=next_offset)` to read subsequent chunks. "
        "When `found` is false, `note` explains why (e.g. turn out of range)."
    ),
    failure_meaning=(
        "Turn is out of range, invalid, or the trace is unavailable. "
        "Proceed with the working-set content you already have, or ask "
        "the user to re-supply the needed detail."
    ),
    side_effect=SideEffect.READ,
)


PIN_SPEC = ToolSpec(
    name=PIN_TOOL_NAME,
    description=(
        "Protect specific content from compression in future working sets. "
        "Use for critical conclusions or facts you will need at full "
        "fidelity in subsequent reasoning. Returns a pin_id you can use "
        "with unpin later."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "content": {
                "type": "string",
                "description": "Exact content to pin at full fidelity.",
            },
            "label": {
                "type": "string",
                "description": "Optional readable label for the pin.",
            },
            "until_turn": {
                "type": "integer",
                "description": (
                    "Auto-expire the pin after this turn number. Omit for "
                    "a session-long pin."
                ),
            },
        },
        "required": ["content"],
    },
    when_to_use=(
        "After deriving a conclusion, assumption, or fact you will need "
        "intact several turns later. Pin sparingly — the pin budget is "
        "capped, and over-pinning starves the working set."
    ),
    what_to_expect=(
        "A PinResult. On success, `pinned=True` with a `pin_id`. If the "
        "same content is already pinned, `already_pinned=True` and the "
        "existing pin_id is returned. If the pin would exceed the budget "
        "cap, `pinned=False` with a diagnostic `reason` and `suggestion`."
    ),
    failure_meaning=(
        "Pin budget exhausted. Consider unpinning older content, pinning "
        "a shorter excerpt, or proceeding without pinning."
    ),
    side_effect=SideEffect.WRITE,
)


UNPIN_SPEC = ToolSpec(
    name=UNPIN_TOOL_NAME,
    description=(
        "Remove a previously created pin by its pin_id. The content will "
        "be subject to normal compression on subsequent turns."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "pin_id": {
                "type": "string",
                "description": "The pin_id returned from a prior pin call.",
            },
        },
        "required": ["pin_id"],
    },
    when_to_use=(
        "When a pinned piece of content is no longer load-bearing for "
        "upcoming reasoning, or to free budget for a new pin."
    ),
    what_to_expect=(
        "An UnpinResult with `unpinned=True` on success, or `unpinned=False` "
        "with a `note` if the pin_id was unknown."
    ),
    failure_meaning=(
        "The pin_id did not exist. Either it was already unpinned, or the "
        "id is wrong. No action needed."
    ),
    side_effect=SideEffect.WRITE,
)


# Mapping from primitive name → spec, used by ConversationAgent when
# injecting cognitive tool schemas into the tool list.
COGNITIVE_TOOL_SPECS: dict[str, ToolSpec] = {
    RECALL_TOOL_NAME: RECALL_SPEC,
    PIN_TOOL_NAME: PIN_SPEC,
    # unpin is implicitly enabled whenever pin is.
}


COGNITIVE_TOOL_NAMES: frozenset[str] = frozenset(
    {RECALL_TOOL_NAME, PIN_TOOL_NAME, UNPIN_TOOL_NAME}
)


_STORED_TRUNCATION_RE = re.compile(
    r"\n\[truncated:\s*(\d+)\s+chars total\]\s*$"
)


def _split_stored_truncation(content: str) -> tuple[str, int, int]:
    """Split an optional trailing storage-cap marker from stored verbatim text.

    Returns ``(body, stored_chars, total_chars)`` where ``body`` is the raw
    sliceable verbatim payload with any trailing
    ``\\n[truncated: <N> chars total]`` storage-cap marker removed.
    """
    match = _STORED_TRUNCATION_RE.search(content)
    if match:
        stored_chars = match.start()
        orig_chars = int(match.group(1))
        if orig_chars > stored_chars:
            return content[:stored_chars], stored_chars, orig_chars
    length = len(content)
    return content, length, length


def _stored_truncation_note(messages: list[dict[str, Any]]) -> str | None:
    """Return an explicit note when any recalled message was truncated at storage time."""
    notes: list[str] = []
    for m in messages:
        content = m.get("content")
        if not isinstance(content, str):
            continue
        _body, stored_chars, orig_chars = _split_stored_truncation(content)
        if stored_chars < orig_chars:
            notes.append(
                f"Stored verbatim content was truncated to {stored_chars} of "
                f"{orig_chars} original chars due to storage cap; trailing "
                "content was not retained."
            )
    if not notes:
        return None
    return " ".join(notes)


def _copy_message_dict(m: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of a message dict (also copying tool_calls dicts)."""
    out = dict(m)
    tool_calls = out.get("tool_calls")
    if isinstance(tool_calls, list):
        out["tool_calls"] = [
            dict(tc) if isinstance(tc, dict) else tc for tc in tool_calls
        ]
    return out


def _paginate_recalled_messages(
    messages: list[dict[str, Any]],
    *,
    offset: int,
    limit: int,
    target_index: int | None = None,
    turn: int | None = None,
) -> tuple[
    list[dict[str, Any]],
    int,
    int,
    tuple[int, int],
    bool,
    int | None,
    str | None,
]:
    """Paginate recalled messages without mutating stored turn-log dicts.

    Returns ``(messages, total_chars, stored_chars, returned_range, truncated,
    next_offset, note)``.
    """
    copied = [_copy_message_dict(m) for m in messages]

    idx: int | None = None
    if target_index is not None and 0 <= target_index < len(copied):
        idx = target_index
    else:
        best_key: tuple[int, int, int] | None = None
        for i, m in enumerate(copied):
            c = m.get("content")
            if isinstance(c, str):
                _b, _s, tot = _split_stored_truncation(c)
                is_tool = 1 if m.get("role") == "tool" else 0
                key = (tot, is_tool, i)
                if best_key is None or key > best_key:
                    best_key = key
                    idx = i

    if idx is None or not isinstance(copied[idx].get("content"), str):
        empty_note = (
            f"offset={offset} is at or beyond stored length (0 chars)."
            if offset > 0
            else None
        )
        return copied, 0, 0, (0, 0), False, None, empty_note

    raw_content: str = copied[idx]["content"]
    body, stored_chars, total_chars = _split_stored_truncation(raw_content)

    start = min(offset, stored_chars)
    end = min(start + limit, stored_chars)
    sliced = body[start:end]

    has_more_stored = end < stored_chars
    storage_truncated = stored_chars < total_chars
    truncated = has_more_stored or storage_truncated
    next_offset: int | None = end if has_more_stored else None
    returned_range = (start, end)

    copied[idx]["content"] = sliced

    # Map tool messages to their 1-indexed sub-turn ref (t<N>#c<M>) so compacted
    # sibling messages in turn-level recall always give an addressable pointer.
    tool_ref_by_index: dict[int, str] = {}
    if turn is not None:
        tool_ordinal = 0
        for j, m in enumerate(copied):
            if m.get("role") == "tool":
                tool_ordinal += 1
                tool_ref_by_index[j] = f"t{turn}#c{tool_ordinal}"

    # Surface storage truncation on any other messages in a turn-level recall
    # and enforce ``limit`` across sibling messages so multi-result turns cannot
    # repeat megabytes of unpaginated sibling payloads on every page.
    other_truncation_notes: list[str] = []
    other_bodies: dict[int, tuple[str, int, int]] = {}
    for j, m in enumerate(copied):
        if j == idx:
            continue
        other_content = m.get("content")
        if isinstance(other_content, str):
            other_body, other_stored, other_total = _split_stored_truncation(
                other_content
            )
            other_bodies[j] = (other_body, other_stored, other_total)
            if other_stored < other_total:
                m["content"] = other_body
                truncated = True
                other_truncation_notes.append(
                    f"Stored verbatim content was truncated to {other_stored} of "
                    f"{other_total} original chars due to storage cap; trailing "
                    "content was not retained."
                )

    omitted_sibling_refs: list[str] = []
    if target_index is None and other_bodies:
        total_other_chars = sum(len(v[0]) for v in other_bodies.values())
        # Reserve ~512 chars for JSON envelope/metadata so sibling messages
        # cannot push serialized output past limit/max_chars or collide in
        # length with a sliced tail page.
        sibling_budget = max(256, limit - len(sliced) - 512)
        if total_other_chars > sibling_budget:
            n_others = max(len(other_bodies), 1)
            per_msg_threshold = max(0, sibling_budget // n_others)
            large_indices = [
                j
                for j, (ob, _, _) in other_bodies.items()
                if len(ob) > per_msg_threshold
            ]
            if large_indices:
                per_msg_preview = min(
                    200,
                    max(0, sibling_budget // max(len(large_indices), 1)),
                )
                for j in large_indices:
                    ob, _os, ot = other_bodies[j]
                    item_ref = tool_ref_by_index.get(j)
                    if per_msg_preview < 40 and item_ref is not None:
                        stub = f"[omitted; ref={item_ref}]"
                        if len(stub) < len(ob):
                            copied[j]["content"] = stub
                            omitted_sibling_refs.append(item_ref)
                            truncated = True
                    elif item_ref is not None:
                        omitted_chars = max(0, ot - per_msg_preview)
                        copied[j]["content"] = (
                            f"{ob[:per_msg_preview]}\n"
                            f"[omitted {omitted_chars} chars of {ot}; "
                            f"use recall(ref='{item_ref}', offset=0, limit={limit}) to inspect]"
                        )
                        omitted_sibling_refs.append(item_ref)
                        truncated = True
                    else:
                        preview_len = max(40, per_msg_preview)
                        omitted_chars = max(0, ot - preview_len)
                        copied[j]["content"] = (
                            f"{ob[:preview_len]}\n"
                            f"[omitted {omitted_chars} chars of {ot} to fit recall limit={limit}]"
                        )
                        truncated = True

    note_parts: list[str] = []
    if omitted_sibling_refs:
        note_parts.append(
            "Other large tool outputs in this turn were summarized to stay within "
            f"limit={limit}; inspect individually via recall(ref=...): "
            f"{', '.join(omitted_sibling_refs)}."
        )
    out_of_range = (offset >= stored_chars and stored_chars > 0) or (
        stored_chars == 0 and offset > 0
    )
    if out_of_range:
        note_parts.append(
            f"offset={offset} is at or beyond stored length ({stored_chars} chars)."
        )
        if storage_truncated:
            note_parts.append(
                f"Stored verbatim content was truncated to {stored_chars} of "
                f"{total_chars} original chars due to storage cap; trailing "
                "content was not retained."
            )
    elif storage_truncated:
        if has_more_stored:
            note_parts.append(
                f"Returned chars [{start}:{end}) of {total_chars} "
                f"({stored_chars} stored); call recall with offset={next_offset} "
                "to continue."
            )
        elif start > 0:
            note_parts.append(
                f"Returned final stored chars [{start}:{end}) of {total_chars}."
            )
        note_parts.append(
            f"Stored verbatim content was truncated to {stored_chars} of "
            f"{total_chars} original chars due to storage cap; trailing "
            "content was not retained."
        )
    elif has_more_stored:
        note_parts.append(
            f"Returned chars [{start}:{end}) of {total_chars}; "
            f"call recall with offset={next_offset} to continue."
        )
    elif start > 0:
        note_parts.append(
            f"Returned final chars [{start}:{end}) of {total_chars}."
        )

    note_parts.extend(other_truncation_notes)
    note = " ".join(note_parts) if note_parts else None

    return (
        copied,
        total_chars,
        stored_chars,
        returned_range,
        truncated,
        next_offset,
        note,
    )


def is_cognitive_tool(name: str) -> bool:
    """Return True if ``name`` is a cognitive primitive tool name."""
    return name in COGNITIVE_TOOL_NAMES


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------


def _estimate_tokens(text: str) -> int:
    """Reuse the WorkingSetBuilder token estimator."""
    from arcana.context.builder import estimate_tokens

    return estimate_tokens(text)


class CognitiveHandler:
    """Runtime handler for cognitive primitive tool calls.

    One handler per session. The handler:

    - Knows which primitives are enabled (``enabled``).
    - Owns the session's ``PinState``.
    - Services ``recall`` using in-memory conversation history (preferred)
      or a ``TraceReader`` as fallback.
    - Enforces the pin budget cap (``pin_budget_fraction * total_window``).

    The handler never invokes a primitive on its own — only when
    ``ConversationAgent._execute_tools`` dispatches here because the LLM
    made an explicit tool call.
    """

    def __init__(
        self,
        *,
        enabled: set[str] | None = None,
        pin_budget_fraction: float = 0.5,
        total_token_window: int = 128_000,
        trace_reader: TraceReader | None = None,
        run_id: str | None = None,
    ) -> None:
        self.enabled: set[str] = set(enabled or set())
        self.pin_budget_fraction = pin_budget_fraction
        self.total_token_window = total_token_window
        self._trace_reader = trace_reader
        self._run_id = run_id
        self.pin_state = PinState()

        # Conversation log fallback for standalone CognitiveHandler usage or
        # legacy ChatSession history seeding. When a live ``_RunLog`` is
        # attached via ``attach_run_log()``, recall reads directly from the
        # append-only ledger as the single source of truth.
        self._turn_log: list[list[dict[str, Any]]] = []
        self._run_log: Any = None

    def attach_run_log(self, run_log: Any) -> None:
        """Attach the run's live ``_RunLog`` as the authoritative recall/pin ledger."""
        self._run_log = run_log

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def recall_enabled(self) -> bool:
        return RECALL_TOOL_NAME in self.enabled

    @property
    def pin_enabled(self) -> bool:
        return PIN_TOOL_NAME in self.enabled

    @property
    def pin_budget_cap_tokens(self) -> int:
        return int(self.total_token_window * self.pin_budget_fraction)

    # ------------------------------------------------------------------
    # Turn log — populated by the agent as the conversation progresses
    # ------------------------------------------------------------------

    def record_turn(self, turn: int, messages: list[dict[str, Any]]) -> None:
        """Store messages produced during ``turn`` (1-indexed).

        Called by the ``ConversationAgent`` after each turn so that
        ``recall`` can serve content from the live session without
        depending on the trace writer being enabled.
        """
        # turn is 1-indexed; ensure the list is long enough.
        while len(self._turn_log) < turn:
            self._turn_log.append([])
        self._turn_log[turn - 1] = list(messages)

    def max_turn(self) -> int:
        run_log_max = (
            self._run_log.max_turn()
            if self._run_log is not None and hasattr(self._run_log, "max_turn")
            else 0
        )
        return max(run_log_max, len(self._turn_log))

    def export_turn_log(self) -> dict[int, list[dict[str, Any]]]:
        """Export per-turn recall dicts merging legacy ``_turn_log`` and ``_RunLog``."""
        merged: dict[int, list[dict[str, Any]]] = {}
        for idx, turn_msgs in enumerate(self._turn_log, start=1):
            if turn_msgs:
                merged[idx] = list(turn_msgs)
        if self._run_log is not None and hasattr(self._run_log, "project_turn_log"):
            for t_num, turn_msgs in self._run_log.project_turn_log().items():
                if turn_msgs and len(turn_msgs) >= len(merged.get(t_num, [])):
                    merged[t_num] = list(turn_msgs)
        return merged

    def rebuild_turn_log_from_messages(self, messages: list[Any]) -> int:
        """Populate ``_turn_log`` from messages carrying ``_turn`` metadata.

        Groups messages by 1-indexed ``_turn`` and records each turn into
        ``_turn_log`` (without erasing turns already seeded, e.g. from a
        ``ChatSession`` whose ``max_history`` trimmed older messages).

        Returns:
            Highest ``_turn`` value observed across ``messages`` (0 if none).
        """
        turns_grouped: dict[int, list[dict[str, Any]]] = {}
        for m in messages:
            t_num = getattr(m, "_turn", None)
            if isinstance(t_num, int) and not isinstance(t_num, bool) and t_num >= 1:
                d = m.model_dump()
                verbatim = getattr(m, "_verbatim_content", None)
                if isinstance(verbatim, str):
                    d["content"] = verbatim
                turns_grouped.setdefault(t_num, []).append(d)
        for t_num in sorted(turns_grouped):
            if t_num > len(self._turn_log) or not self._turn_log[t_num - 1]:
                self.record_turn(t_num, turns_grouped[t_num])
        return max(turns_grouped, default=0)

    # ------------------------------------------------------------------
    # Recall
    # ------------------------------------------------------------------

    def handle_recall(self, req: RecallRequest) -> RecallResult:
        """Service a recall tool call.

        All failure modes return structured results, never raise.
        """
        target_turn = req.resolved_turn
        call_index = req.resolved_call_index

        if target_turn <= 0:
            return RecallResult(
                turn=target_turn,
                found=False,
                note=(
                    "turn must be 1 or greater (turns are 1-indexed). "
                    f"received: {target_turn}"
                ),
            )

        max_turn = self.max_turn()
        # Prefer in-memory turn log for mid-session calls.
        if max_turn > 0 and target_turn > max_turn:
            return RecallResult(
                turn=target_turn,
                found=False,
                note=f"turn out of range: {target_turn}, max={max_turn}",
            )

        run_log_msgs: list[dict[str, Any]] = []
        if self._run_log is not None and hasattr(self._run_log, "project_turn_messages"):
            run_log_msgs = list(self._run_log.project_turn_messages(target_turn))
        seeded_msgs: list[dict[str, Any]] = (
            list(self._turn_log[target_turn - 1])
            if target_turn <= len(self._turn_log)
            else []
        )
        # Prefer authoritative _RunLog; if a ChatSession seeded complete prior
        # turns into _turn_log while trimming initial_messages via max_history,
        # keep the fuller seeded turn record.
        messages: list[dict[str, Any]] = (
            run_log_msgs if len(run_log_msgs) >= len(seeded_msgs) else seeded_msgs
        )
        if not messages and max_turn == 0:
            if self._trace_reader is not None and self._run_id is not None:
                # Fallback: try to pull from a completed trace on disk.
                messages = self._recall_from_trace(target_turn)
            else:
                return RecallResult(
                    turn=target_turn,
                    found=False,
                    note=(
                        "trace not available for this run; no in-memory "
                        "history has been recorded yet."
                    ),
                )

        if not messages:
            return RecallResult(
                turn=target_turn,
                found=False,
                note=f"no messages recorded for turn {target_turn}",
            )

        # Reserve JSON envelope headroom below tool-result max_chars (which is
        # bounded by total_window) and cap default page size to 32,000 chars so
        # default recall pages stay valid JSON without post-hoc truncation or
        # dumping 1M-char pages into large context windows.
        default_limit = max(2_000, min(32_000, int(self.total_token_window) - 2_048))
        page_limit = req.limit if req.limit is not None else default_limit

        if call_index is not None:
            # Sub-turn ref t<N>#c<M>: extract the M-th (1-indexed) tool result
            # (and its matching tool_call metadata if present).
            tool_msgs = [m for m in messages if m.get("role") == "tool"]
            if call_index > len(tool_msgs):
                return RecallResult(
                    turn=target_turn,
                    found=False,
                    note=(
                        f"tool call index #c{call_index} out of range for turn "
                        f"{target_turn} (recorded tool results: {len(tool_msgs)})"
                    ),
                )
            selected_tool_msg = tool_msgs[call_index - 1]
            selected_id = selected_tool_msg.get("tool_call_id")
            sub_out: list[dict[str, Any]] = []
            if selected_id is not None:
                for m in messages:
                    if m.get("role") == "assistant" and m.get("tool_calls"):
                        matching = [
                            tc
                            for tc in m["tool_calls"]
                            if isinstance(tc, dict) and tc.get("id") == selected_id
                        ]
                        if matching:
                            sub_out.append({**m, "tool_calls": matching})
                            break
            sub_out.append(selected_tool_msg)
            (
                paged_sub,
                total_chars,
                stored_chars,
                returned_range,
                truncated,
                next_offset,
                note,
            ) = _paginate_recalled_messages(
                sub_out,
                offset=req.offset,
                limit=page_limit,
                target_index=len(sub_out) - 1,
            )
            res_sub = RecallResult(
                turn=target_turn,
                found=True,
                messages=paged_sub,
                note=note,
                total_chars=total_chars,
                stored_chars=stored_chars,
                returned_range=returned_range,
                truncated=truncated,
                next_offset=next_offset,
            )
            res_sub._paginated_index = len(sub_out) - 1
            return res_sub

        filtered = self._filter_messages(messages, req.include)
        # Identify the exact paginated target index so downstream JSON fitting
        # never relies on length-equality heuristics.
        best_target_idx: int | None = None
        best_target_key: tuple[int, int, int] | None = None
        for i, m in enumerate(filtered):
            c = m.get("content")
            if isinstance(c, str):
                _b, _s, tot = _split_stored_truncation(c)
                is_tool = 1 if m.get("role") == "tool" else 0
                key = (tot, is_tool, i)
                if best_target_key is None or key > best_target_key:
                    best_target_key = key
                    best_target_idx = i
        (
            paged_filtered,
            total_chars,
            stored_chars,
            returned_range,
            truncated,
            next_offset,
            note,
        ) = _paginate_recalled_messages(
            filtered,
            offset=req.offset,
            limit=page_limit,
            turn=target_turn,
        )
        res_turn = RecallResult(
            turn=target_turn,
            found=True,
            messages=paged_filtered,
            note=note,
            total_chars=total_chars,
            stored_chars=stored_chars,
            returned_range=returned_range,
            truncated=truncated,
            next_offset=next_offset,
        )
        res_turn._paginated_index = best_target_idx
        return res_turn

    def _recall_from_trace(self, turn: int) -> list[dict[str, Any]]:
        """Pull messages for ``turn`` from the prompt-snapshot trace event.

        Requires ``trace_include_prompt_snapshots`` to have been enabled
        when the run was recorded; otherwise returns an empty list.
        """
        if self._trace_reader is None or self._run_id is None:
            return []
        try:
            replay = self._trace_reader.replay_prompt(
                self._run_id, turn=turn - 1,
            )
        except Exception:  # noqa: BLE001 — trace read is best-effort
            return []
        if replay is None or replay.prompt_snapshot is None:
            return []
        return list(replay.prompt_snapshot.messages)

    @staticmethod
    def _filter_messages(
        messages: list[dict[str, Any]],
        include: str,
    ) -> list[dict[str, Any]]:
        if include == "all":
            return messages
        if include == "assistant_only":
            return [m for m in messages if m.get("role") == "assistant"]
        if include == "tool_calls":
            out: list[dict[str, Any]] = []
            for m in messages:
                if m.get("role") == "tool":
                    out.append(m)
                    continue
                # Assistant messages that contain tool_calls
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    out.append(m)
            return out
        # Unknown include value — return everything rather than failing.
        return messages

    # ------------------------------------------------------------------
    # Pin
    # ------------------------------------------------------------------

    def handle_pin(self, req: PinRequest, *, current_turn: int) -> PinResult:
        """Service a pin tool call.

        - Idempotent: same content returns the existing pin_id.
        - Hard budget cap: total pinned tokens <= cap.
        - Never auto-unpins; never truncates existing pins.
        """
        if not req.content:
            return PinResult(
                pinned=False,
                reason="empty_content",
                suggestion="pass non-empty content to pin.",
            )

        content_hash = _content_hash(req.content)

        # Idempotency: same content → return existing pin as no-op.
        existing = self.pin_state.find_by_hash(content_hash)
        if existing is not None:
            return PinResult(
                pinned=True,
                pin_id=existing.pin_id,
                label=existing.label,
                until_turn=existing.until_turn,
                already_pinned=True,
            )

        requested_tokens = _estimate_tokens(req.content)
        current_tokens = self.pin_state.total_tokens()
        cap = self.pin_budget_cap_tokens

        if current_tokens + requested_tokens > cap:
            return PinResult(
                pinned=False,
                reason="pin_budget_exceeded",
                current_pin_tokens=current_tokens,
                requested_tokens=requested_tokens,
                cap=cap,
                suggestion=(
                    "unpin older content (see active pins listed in prior "
                    "working-set decisions) or pin a shorter excerpt."
                ),
            )

        pin_id = f"p_{uuid4().hex[:8]}"
        entry = PinEntry(
            pin_id=pin_id,
            content=req.content,
            content_hash=content_hash,
            label=req.label,
            until_turn=req.until_turn,
            created_turn=current_turn,
            token_count=requested_tokens,
        )
        self.pin_state.add(entry)
        if self._run_log is not None and hasattr(self._run_log, "append_pin"):
            self._run_log.append_pin(entry.model_dump(mode="json"), turn=current_turn)

        return PinResult(
            pinned=True,
            pin_id=pin_id,
            label=req.label,
            until_turn=req.until_turn,
            already_pinned=False,
        )

    def handle_unpin(
        self, req: UnpinRequest, *, current_turn: int | None = None
    ) -> UnpinResult:
        """Service an unpin tool call.

        Returns a structured result whether or not the pin existed.
        """
        removed = self.pin_state.remove(req.pin_id)
        if removed:
            if self._run_log is not None and hasattr(self._run_log, "append_unpin"):
                self._run_log.append_unpin(req.pin_id, turn=current_turn)
            return UnpinResult(unpinned=True, pin_id=req.pin_id)
        return UnpinResult(
            unpinned=False,
            pin_id=req.pin_id,
            note="unknown pin_id (already removed or never existed)",
        )

    # ------------------------------------------------------------------
    # Rendering pins into context blocks
    # ------------------------------------------------------------------

    def active_pin_blocks(self, *, current_turn: int) -> list[Any]:
        """Return a list of ``ContextBlock`` for pins active at ``current_turn``.

        Late import to avoid a circular dependency with ``contracts.context``
        (which is imported elsewhere in the runtime).
        """
        from arcana.contracts.context import ContextBlock, ContextLayer

        blocks: list[ContextBlock] = []
        for entry in self.pin_state.active_at(current_turn):
            key = f"pin:{entry.pin_id}"
            label = entry.label or "pinned content"
            # Include the label in the rendered block so the LLM sees
            # why it was pinned.
            content = f"[pinned: {label}]\n{entry.content}"
            blocks.append(
                ContextBlock(
                    layer=ContextLayer.WORKING,
                    key=key,
                    content=content,
                    token_count=entry.token_count
                    + _estimate_tokens(f"[pinned: {label}]\n"),
                    priority=1.0,
                    compressible=False,
                    source="cognitive_pin",
                    pinned=True,
                )
            )
        return blocks


__all__ = [
    "COGNITIVE_TOOL_NAMES",
    "COGNITIVE_TOOL_SPECS",
    "CognitiveHandler",
    "PIN_SPEC",
    "PIN_TOOL_NAME",
    "RECALL_SPEC",
    "RECALL_TOOL_NAME",
    "UNPIN_SPEC",
    "UNPIN_TOOL_NAME",
    "is_cognitive_tool",
]
