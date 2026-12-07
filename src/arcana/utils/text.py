"""Text normalization helpers (zero internal Arcana dependencies)."""

from __future__ import annotations

import re

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json|JSON)?\s*\n(.*?)\n\s*```\s*$",
    re.DOTALL,
)


def strip_code_fences(text: str) -> str:
    """Strip markdown code fences wrapping JSON output.

    Some providers (GLM, MiniMax) return JSON wrapped like::

        ```json
        {"key": "value"}
        ```

    This helper removes the fences so ``json.loads()`` succeeds.
    If the text does not match the fence pattern it is returned unchanged.
    """
    m = _CODE_FENCE_RE.match(text)
    if m:
        return m.group(1).strip()
    return text
