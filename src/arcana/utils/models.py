"""Model-name heuristics shared by the runtime and gateway.

Keeps provider/model knowledge in one place so call sites can pick sane
defaults (e.g. a larger ``max_tokens`` for reasoning models) without
re-implementing name sniffing.
"""

from __future__ import annotations

#: Default ``max_tokens`` for reasoning models. Reasoning tokens consume the
#: completion budget, so the generic 4096 default starves these models
#: (the whole budget goes to thinking and the visible answer is truncated
#: or empty).
DEFAULT_REASONING_MAX_TOKENS = 16384

_REASONING_SUBSTRINGS = ("reasoner", "reasoning", "thinking", "qwq", "deepseek-r1", "-z1")
_REASONING_PREFIXES = ("o1", "o3", "o4")


def is_reasoning_model(model_id: str) -> bool:
    """Heuristic: does this model spend completion tokens on reasoning?

    Matches DeepSeek reasoner/R1, OpenAI o-series, QwQ, GLM-Z1, and
    Gemini/Kimi "thinking" variants by name. False negatives only mean the
    generic ``max_tokens`` default applies -- never a hard error.
    """
    m = model_id.lower()
    if any(s in m for s in _REASONING_SUBSTRINGS):
        return True
    base = m.rsplit("/", 1)[-1]  # strip "provider/" prefixes (OpenRouter etc.)
    return base.startswith(_REASONING_PREFIXES)


def default_max_tokens_for(model_id: str) -> int | None:
    """Reasoning-aware ``max_tokens`` default.

    Returns ``DEFAULT_REASONING_MAX_TOKENS`` for reasoning models, else
    ``None`` (caller keeps the regular ``ModelConfig`` default). Only
    consulted when the user did not pin ``max_tokens`` explicitly.
    """
    if is_reasoning_model(model_id):
        return DEFAULT_REASONING_MAX_TOKENS
    return None
