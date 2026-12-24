"""Lightweight token estimation and message-content text helpers.

Lives under ``arcana.utils`` (zero internal Arcana dependencies) so both
``arcana.contracts`` and ``arcana.context`` can import it without reverse
coupling.
"""

from __future__ import annotations

import re
from typing import Any

# Dense alphanumeric/Base64/hex runs tokenize far more densely (~1.2-1.7 chars/tok)
# than ordinary English prose (~4 chars/tok). Single non-backtracking scan.
_HIGH_ENTROPY_ASCII_RE = re.compile(r"[A-Za-z0-9+/=]{8,}")
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")


def _is_high_entropy_ascii_run(seg: str) -> bool:
    """Return True if an ASCII run looks like hex, Base64, or a dense random token.

    Leaves ordinary English words, snake_case/CamelCase identifiers, short
    numeric tokens, and normal prose untouched (~4 chars/token).
    """
    n = len(seg)
    body = seg[2:] if (n >= 10 and seg[0] == "0" and seg[1] in ("x", "X")) else seg
    has_digit = False
    has_upper = False
    has_lower = False
    has_hex_letter = False
    has_b64_sym = False
    all_hex = True
    for ch in body:
        if "0" <= ch <= "9":
            has_digit = True
        elif "a" <= ch <= "z":
            has_lower = True
            if ch <= "f":
                has_hex_letter = True
            else:
                all_hex = False
        elif "A" <= ch <= "Z":
            has_upper = True
            if ch <= "F":
                has_hex_letter = True
            else:
                all_hex = False
        else:
            all_hex = False
            if ch in ("+", "/", "="):
                has_b64_sym = True

    # 1. Short/long hex digests (>=8 chars with digit + hex letter) or >=16 pure digits
    if all_hex and has_digit and (has_hex_letter or len(body) >= 16):
        return True
    # 2. Base64 / mixed-case+digit random tokens (>=12 chars)
    if n >= 12:
        if has_digit and has_upper and has_lower:
            return True
        if has_b64_sym and (has_digit or (has_upper and has_lower)):
            return True
    return False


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
    """Conservative heuristic token estimation (O(N), zero external deps).

    Accounts for:
    - Non-BMP characters (U+10000+: CJK Ext B+, emoji) at 4 tokens/char (UTF-8 byte bound)
    - Non-CJK 3-byte BMP scripts (Hangul, Kana, Thai, CJK Ext A, symbols) at 2 tokens/char
    - 2-byte non-ASCII scripts (Cyrillic, Greek, Arabic, Latin ext) at 1 token/char
    - BMP CJK Unified Ideographs (U+4E00..U+9FFF) at ~0.67 tokens/char
    - High-entropy ASCII runs (short/long hex, Base64, random tokens) at ~0.75 tokens/char
    - Ordinary English prose and code at ~4 chars/token
    """
    if not text:
        return 1

    cjk_count = 0
    non_bmp_count = 0
    other_3byte_count = 0
    other_2byte_count = 0
    if not text.isascii():
        for c in text:
            o = ord(c)
            if o < 0x80:
                continue
            if 0x4E00 <= o <= 0x9FFF:
                cjk_count += 1
            elif o > 0xFFFF:
                non_bmp_count += 1
            elif o >= 0x0800:
                other_3byte_count += 1
            else:
                other_2byte_count += 1

    high_entropy_chars = 0
    for m in _HIGH_ENTROPY_ASCII_RE.finditer(text):
        seg = m.group(0)
        if _is_high_entropy_ascii_run(seg):
            high_entropy_chars += len(seg)

    non_ascii_count = cjk_count + non_bmp_count + other_3byte_count + other_2byte_count
    plain_ascii_count = max(0, len(text) - non_ascii_count - high_entropy_chars)

    cjk_tokens = (cjk_count * 2 + 1) // 3
    high_entropy_tokens = (high_entropy_chars * 3) // 4
    return (
        cjk_tokens
        + non_bmp_count * 4
        + other_3byte_count * 2
        + other_2byte_count
        + high_entropy_tokens
        + (plain_ascii_count // 4)
        + 1
    )
