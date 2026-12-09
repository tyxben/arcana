"""Text normalization helpers (zero internal Arcana dependencies)."""

from __future__ import annotations

import re

_THINK_PREFIX_RE = re.compile(
    r"^(?:\s*<think>.*?</think>\s*)+",
    re.DOTALL | re.IGNORECASE,
)

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json|JSON)?\s*\n(.*?)\n\s*```\s*$",
    re.DOTALL,
)


def strip_code_fences(text: str) -> str:
    """Strip reasoning ``<think>`` prefixes and markdown code fences wrapping JSON output.

    Some providers (GLM, MiniMax, DeepSeek-R1, Qwen reasoning models) prepend
    ``<think>...</think>`` tags and/or wrap JSON in markdown fences::

        <think>internal reasoning</think>

        ```json
        {"key": "value"}
        ```

    This helper removes leading closed ``<think>...</think>`` blocks (when
    followed by non-empty content) and surrounding code fences so
    ``json.loads()`` succeeds. If neither pattern matches, ``text`` is
    returned unchanged.
    """
    cleaned = text
    think_match = _THINK_PREFIX_RE.match(cleaned)
    if think_match:
        remainder = cleaned[think_match.end() :]
        if remainder.strip():
            cleaned = remainder
    m = _CODE_FENCE_RE.match(cleaned)
    if m:
        return m.group(1).strip()
    return cleaned
