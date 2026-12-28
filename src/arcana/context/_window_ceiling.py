"""Hard context-window ceiling enforcement via proportional message shrinking.

Internal module extracted from :mod:`arcana.context.compression`.
Enforces a hard token ceiling across curated messages without dropping messages,
mutating caller-owned ``Message`` instances, or breaking atomic tool-call pairs.
"""

from __future__ import annotations

import logging
from typing import Any

from arcana.context._compaction_ops import msg_role
from arcana.contracts.llm import Message
from arcana.utils.tokens import estimate_tokens

logger = logging.getLogger("arcana.context.compression")

# Minimum preserved original content length (chars) when window-truncating a message.
_WINDOW_TRUNCATE_MIN_CHARS = 120
# Approximate token overhead of the truncation marker itself:
# "\n... [arcana:window-truncated N chars to fit context limit] ...\n"
_WINDOW_TRUNCATE_MARKER_TOKENS = 18


def _clone_message_with_content(msg: Message, new_content: Any) -> Message:
    """Return a copy of ``msg`` with ``new_content`` and reset token cache."""
    copy = msg.model_copy(update={"content": new_content})
    copy._cached_tokens = None
    copy._fidelity = msg._fidelity
    copy._tool_success = msg._tool_success
    copy._turn = msg._turn
    copy._origin_index = msg._origin_index
    copy._verbatim_content = msg._verbatim_content
    for extra_attr in ("_pinned", "_pin_id", "_pin_label"):
        if hasattr(msg, extra_attr):
            setattr(copy, extra_attr, getattr(msg, extra_attr))
    return copy


def _truncate_text_head_tail(text: str, target_chars: int) -> str:
    """Truncate ``text`` keeping head + tail + arcana window-truncated marker."""
    keep_total = max(_WINDOW_TRUNCATE_MIN_CHARS, target_chars)
    if len(text) <= keep_total:
        return text
    keep_head = (keep_total * 2) // 3
    keep_tail = keep_total - keep_head
    omitted = len(text) - keep_total
    marker = f"\n... [arcana:window-truncated {omitted} chars to fit context limit] ...\n"
    candidate = (
        f"{text[:keep_head]}{marker}{text[-keep_tail:]}"
        if keep_tail > 0
        else f"{text[:keep_head]}{marker}"
    )
    if len(candidate) >= len(text):
        return text
    return candidate


def _message_text_len(msg: Message) -> int:
    """Return total character count of shrinkable text in ``msg``."""
    if msg.content is None:
        return 0
    if isinstance(msg.content, str):
        return len(msg.content)
    return sum(
        len(blk.text)
        for blk in msg.content
        if getattr(blk, "type", None) == "text" and isinstance(blk.text, str)
    )


def _is_message_shrinkable(orig_msg: Message) -> bool:
    """Return True if truncating ``orig_msg`` to the floor can actually reduce tokens."""
    if orig_msg.content is None:
        return False
    if isinstance(orig_msg.content, str):
        text = orig_msg.content
        if len(text) <= _WINDOW_TRUNCATE_MIN_CHARS:
            return False
        floored = _truncate_text_head_tail(text, _WINDOW_TRUNCATE_MIN_CHARS)
        return floored != text and estimate_tokens(floored) < orig_msg.token_count
    # Multimodal list[ContentBlock]: check whether any text block can shrink.
    return any(
        getattr(blk, "type", None) == "text"
        and isinstance(blk.text, str)
        and len(blk.text) > _WINDOW_TRUNCATE_MIN_CHARS
        and _truncate_text_head_tail(blk.text, _WINDOW_TRUNCATE_MIN_CHARS) != blk.text
        for blk in orig_msg.content
    )


def _shrink_message_to_chars(orig_msg: Message, target_chars: int) -> Message:
    """Return a copy of ``orig_msg`` truncated from original text to ``target_chars``."""
    if orig_msg.content is None:
        return orig_msg

    if isinstance(orig_msg.content, str):
        new_text = _truncate_text_head_tail(orig_msg.content, target_chars)
        if new_text == orig_msg.content:
            return orig_msg
        return _clone_message_with_content(orig_msg, new_text)

    blocks = orig_msg.content
    text_indices = [
        idx
        for idx, blk in enumerate(blocks)
        if getattr(blk, "type", None) == "text"
        and isinstance(blk.text, str)
        and len(blk.text) > _WINDOW_TRUNCATE_MIN_CHARS
    ]
    if not text_indices:
        return orig_msg

    total_text_chars = sum(len(blocks[idx].text or "") for idx in text_indices)
    new_blocks = list(blocks)
    changed = False
    for idx in text_indices:
        blk = blocks[idx]
        blk_text = blk.text or ""
        share = max(
            _WINDOW_TRUNCATE_MIN_CHARS,
            int(target_chars * (len(blk_text) / max(total_text_chars, 1))),
        )
        truncated = _truncate_text_head_tail(blk_text, share)
        if truncated != blk_text:
            new_blocks[idx] = blk.model_copy(update={"text": truncated})
            changed = True
    if not changed:
        return orig_msg
    return _clone_message_with_content(orig_msg, new_blocks)


def _shrink_indices_to_budget(
    result: list[Message],
    originals: list[Message],
    indices: list[int],
    *,
    target_tokens: int,
) -> None:
    """Proportionally shrink the largest messages in ``indices`` to fit ``target_tokens``.

    Always derives truncated text from ``originals[i]`` so multi-pass refinement
    never nests truncation markers and never mutates caller-owned ``Message``s.
    """
    if not indices:
        return

    current_char_limits: dict[int, int] = {i: _message_text_len(originals[i]) for i in indices}

    for _pass in range(6):
        cur_sum = sum(result[i].token_count for i in indices)
        if cur_sum <= target_tokens:
            return

        shrinkable: list[int] = []
        fixed_tokens = 0
        for i in indices:
            if _is_message_shrinkable(originals[i]) and current_char_limits[i] > _WINDOW_TRUNCATE_MIN_CHARS:
                shrinkable.append(i)
            else:
                fixed_tokens += result[i].token_count

        if not shrinkable:
            return

        remaining_budget = max(0, target_tokens - fixed_tokens)

        # Classic water-filling: keep smaller messages intact when only oversized
        # messages need to shrink to fit ``remaining_budget``.
        shrinkable.sort(key=lambda idx: (result[idx].token_count, idx))
        sum_smaller = 0
        split_at = 0
        for k, idx in enumerate(shrinkable):
            remaining_count = len(shrinkable) - k
            if sum_smaller + remaining_count * result[idx].token_count <= remaining_budget:
                sum_smaller += result[idx].token_count
                split_at = k + 1
            else:
                break

        oversized = shrinkable[split_at:]
        if not oversized:
            return

        oversized_budget = max(0, remaining_budget - sum_smaller)
        oversized_total = sum(result[i].token_count for i in oversized)
        prev_sum = cur_sum

        for i in oversized:
            cur_tok = max(result[i].token_count, 1)
            desired_tok = int(oversized_budget * (cur_tok / max(oversized_total, 1)))
            if desired_tok >= cur_tok:
                continue

            if _pass == 0:
                orig_text_len = _message_text_len(originals[i])
                orig_tok = max(originals[i].token_count, 1)
                chars_per_tok = orig_text_len / orig_tok
                usable_tok = max(1, desired_tok - _WINDOW_TRUNCATE_MARKER_TOKENS)
                next_chars = max(_WINDOW_TRUNCATE_MIN_CHARS, int(usable_tok * chars_per_tok))
            else:
                # Refinement pass: scale previous char target strictly downward
                # to account for CJK/ASCII density differences between omitted
                # middle and preserved head+tail.
                prev_chars = current_char_limits[i]
                ratio = max(0.0, desired_tok / cur_tok)
                next_chars = max(
                    _WINDOW_TRUNCATE_MIN_CHARS,
                    min(prev_chars - 1, int(prev_chars * ratio)),
                )

            current_char_limits[i] = next_chars
            result[i] = _shrink_message_to_chars(originals[i], next_chars)

        new_sum = sum(result[i].token_count for i in indices)
        if new_sum >= prev_sum:
            return


def enforce_hard_window_ceiling(
    messages: list[Message],
    *,
    max_tokens: int,
) -> list[Message]:
    """Enforce a hard token ceiling across ``messages`` without breaking invariants.

    Guarantees:
    - Never mutates caller's ``messages`` list or any ``Message`` instance in place.
    - Never drops any message (preserving pinned system messages and atomic
      ``assistant(tool_calls)`` / ``tool(tool_call_id)`` pairing invariants).
    - Never modifies ``role == "system"`` messages unless system messages alone
      exceed ``max_tokens``.
    - Proportionally shrinks the largest non-system message contents (keeping
      head + tail + ``[arcana:window-truncated N chars to fit context limit]``
      down to a minimum floor of 120 chars per message) and resets
      ``_cached_tokens`` on every modified copy.
    """
    if not messages or max_tokens <= 0:
        return list(messages)

    result = list(messages)
    if sum(m.token_count for m in result) <= max_tokens:
        return result

    sys_indices: list[int] = []
    non_sys_indices: list[int] = []
    for i, msg in enumerate(result):
        if msg_role(msg) == "system":
            sys_indices.append(i)
        else:
            non_sys_indices.append(i)

    system_tokens = sum(result[i].token_count for i in sys_indices)

    # Stage 1: Shrink oversized non-system messages while keeping system intact.
    if non_sys_indices:
        non_sys_budget = max(0, max_tokens - system_tokens)
        _shrink_indices_to_budget(
            result,
            messages,
            non_sys_indices,
            target_tokens=non_sys_budget,
        )

    if sum(m.token_count for m in result) <= max_tokens:
        return result

    # Stage 2: Only touch system messages if system messages ALONE exceed max_tokens
    # (never dropping pinned system messages; shrink unpinned system messages first).
    if system_tokens > max_tokens and sys_indices:
        non_sys_tokens = sum(result[i].token_count for i in non_sys_indices)
        sys_budget = max(0, max_tokens - non_sys_tokens)

        unpinned_sys = [i for i in sys_indices if not getattr(result[i], "_pinned", False)]
        pinned_sys = [i for i in sys_indices if getattr(result[i], "_pinned", False)]

        if unpinned_sys:
            pinned_tokens = sum(result[i].token_count for i in pinned_sys)
            _shrink_indices_to_budget(
                result,
                messages,
                unpinned_sys,
                target_tokens=max(0, sys_budget - pinned_tokens),
            )

        if sum(m.token_count for m in result) > max_tokens and pinned_sys:
            unpinned_tokens = sum(result[i].token_count for i in unpinned_sys)
            _shrink_indices_to_budget(
                result,
                messages,
                pinned_sys,
                target_tokens=max(0, sys_budget - unpinned_tokens),
            )

    final_tokens = sum(m.token_count for m in result)
    if final_tokens > max_tokens:
        logger.warning(
            "Hard window ceiling floor reached: remaining %d tokens exceeds target "
            "ceiling %d across %d messages (minimum per-message floor / non-shrinkable "
            "tool_calls preserved).",
            final_tokens,
            max_tokens,
            len(result),
        )

    return result
