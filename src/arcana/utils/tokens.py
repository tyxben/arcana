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

    Leaves ordinary English words, snake_case/CamelCase identifiers (even with
    1-2 embedded digits such as ``HttpClient12Factory``), short numeric tokens,
    and normal prose untouched (~4 chars/token).
    """
    n = len(seg)
    body = seg[2:] if (n >= 10 and seg[0] == "0" and seg[1] in ("x", "X")) else seg
    digit_count = 0
    has_upper = False
    has_lower = False
    has_hex_letter = False
    has_b64_sym = False
    all_hex = True
    for ch in body:
        if "0" <= ch <= "9":
            digit_count += 1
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

    has_digit = digit_count > 0
    # 1. Short/long hex digests (>=8 chars with digit + hex letter) or >=16 pure digits
    if all_hex and has_digit and (has_hex_letter or len(body) >= 16):
        return True
    # 2. Base64 / mixed-case+digit random tokens (>=12 chars; require >=3 digits
    #    or >=20 chars or Base64 punctuation to avoid CamelCase false positives)
    if n >= 12:
        if has_b64_sym and (has_digit or (has_upper and has_lower)):
            return True
        if has_digit and has_upper and has_lower and (digit_count >= 3 or n >= 20):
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
    """Heuristic token estimation (O(N), zero external deps).

    Calibrated to modern BPE tokenizers without massive non-ASCII overestimation:
    - BMP CJK Unified Ideographs (U+4E00..U+9FFF): ~0.67 tokens/char
    - Korean Hangul, Japanese Kana, CJK punctuation/fullwidth, 2-byte scripts: 1 token/char
    - Common Emoji / dingbats / variation selectors: 2 tokens/char
    - Rare non-BMP scripts (U+20000+ CJK Ext B+, etc. that fall back to byte tokens): 4 tokens/char
    - Other 3-byte BMP scripts (Thai, Indic, etc.): 2 tokens/char
    - High-entropy ASCII runs (hex, Base64, random tokens): ~0.75 tokens/char
    - Ordinary English prose and code: ~4 chars/token
    """
    if not text:
        return 1

    cjk_count = 0
    one_tok_count = 0
    two_tok_count = 0
    four_tok_count = 0
    if not text.isascii():
        for c in text:
            o = ord(c)
            if o < 0x80:
                continue
            if 0x4E00 <= o <= 0x9FFF:
                cjk_count += 1
            elif (
                0x3000 <= o <= 0x30FF      # CJK punctuation + Hiragana + Katakana
                or 0x3130 <= o <= 0x318F   # Hangul Compatibility Jamo
                or 0x1100 <= o <= 0x11FF   # Hangul Jamo
                or 0xAC00 <= o <= 0xD7AF   # Hangul Syllables
                or 0xFF00 <= o <= 0xFFEF   # Halfwidth & Fullwidth Forms
                or o < 0x0800              # 2-byte UTF-8 (Latin ext, Cyrillic, Greek, Arabic)
            ):
                one_tok_count += 1
            elif (
                0x1F000 <= o <= 0x1FAFF    # Common Emoji blocks
                or 0x2600 <= o <= 0x27BF   # Misc symbols & dingbats
                or 0xFE00 <= o <= 0xFE0F   # Variation selectors
                or o == 0x200D             # ZWJ
            ):
                two_tok_count += 1
            elif o > 0xFFFF:
                four_tok_count += 1
            else:
                two_tok_count += 1

    high_entropy_chars = 0
    for m in _HIGH_ENTROPY_ASCII_RE.finditer(text):
        seg = m.group(0)
        if _is_high_entropy_ascii_run(seg):
            high_entropy_chars += len(seg)

    non_ascii_count = cjk_count + one_tok_count + two_tok_count + four_tok_count
    plain_ascii_count = max(0, len(text) - non_ascii_count - high_entropy_chars)

    cjk_tokens = (cjk_count * 2 + 1) // 3
    high_entropy_tokens = (high_entropy_chars * 3) // 4
    return (
        cjk_tokens
        + one_tok_count
        + two_tok_count * 2
        + four_tok_count * 4
        + high_entropy_tokens
        + (plain_ascii_count // 4)
        + 1
    )
