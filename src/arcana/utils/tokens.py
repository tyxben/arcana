"""Lightweight token estimation and message-content text helpers.

Lives under ``arcana.utils`` (zero internal Arcana dependencies) so both
``arcana.contracts`` and ``arcana.context`` can import it without reverse
coupling.
"""

from __future__ import annotations

import re
from typing import Any

# Long hexadecimal strings (hashes, digests, hex tables) tokenize far more
# densely (~1.5-1.7 chars/token) than ordinary English prose (~4 chars/token).
_HEX_RUN_RE = re.compile(r"(?:0x)?[0-9a-fA-F]{16,}")


def _content_text(content: str | list[Any] | None) -> str:
    """Extract plain text from Message.content (handles str, list[ContentBlock], None)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    # list[ContentBlock] — join text blocks
    return " ".join(
        block.text for block in content if hasattr(block, "text") and block.text
    )


def estimate_tokens(text: str) -> int:
    """Rough token estimation. ~4 chars/token English, ~2 for CJK, ~1.6 for hex runs."""
    cjk_count = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    hex_extra_chars = 0
    for m in _HEX_RUN_RE.finditer(text):
        seg = m.group(0)
        # Only boost genuinely mixed/numeric hex payloads (skip pure English words
        # like "facade..." if any were ever >=16 chars).
        if any("0" <= ch <= "9" for ch in seg):
            hex_extra_chars += len(seg)
    other_count = max(0, len(text) - cjk_count - hex_extra_chars)
    hex_tokens = (hex_extra_chars * 5) // 8  # ~1.6 chars per token
    return (cjk_count // 2) + (other_count // 4) + hex_tokens + 1
