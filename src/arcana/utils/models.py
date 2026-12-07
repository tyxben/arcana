"""Model capability registry shared by the runtime and gateway.

Replaces ad-hoc substring name sniffing with an explicit, extensible capability
table so call sites pick sane defaults (reasoning ``max_tokens``, temperature
constraints, ``json_schema`` support) for known models while allowing callers
to register custom models at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Default ``max_tokens`` for reasoning models. Reasoning tokens consume the
#: completion budget, so the generic 4096 default starves these models
#: (the whole budget goes to thinking and the visible answer is truncated
#: or empty).
DEFAULT_REASONING_MAX_TOKENS = 16384

#: Default per-request timeout (ms) for reasoning models. Reasoning models
#: (and Gemini 3.x structured-output calls) routinely exceed the generic 30s
#: timeout on multi-step turns; only applied when the caller did not pin
#: ``default_timeout_ms`` explicitly.
DEFAULT_REASONING_TIMEOUT_MS = 120_000


@dataclass(frozen=True)
class ModelCapabilities:
    """Declared capabilities and constraints for a model family or ID."""

    is_reasoning: bool = False
    default_max_tokens: int | None = None
    default_timeout_ms: int | None = None
    supports_temperature: bool = True
    fixed_temperature: float | None = None
    supports_json_schema: bool | None = None
    context_window: int | None = None
    # OpenAI gpt-5 / o1 / o3 / o4 reject `max_tokens` with HTTP 400 and require
    # `max_completion_tokens` instead.
    use_max_completion_tokens: bool = False


# Prefix-ordered table (matched longest-prefix first against lowercased base model name).
_DEFAULT_CAPABILITIES = ModelCapabilities()

MODEL_CAPABILITIES: dict[str, ModelCapabilities] = {
    # OpenAI GPT-5 & o-series (reasoning, fixed temperature=1.0, max_completion_tokens)
    "gpt-5": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        fixed_temperature=1.0,
        supports_json_schema=True,
        context_window=256_000,
        use_max_completion_tokens=True,
    ),
    "o1": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        fixed_temperature=1.0,
        supports_json_schema=True,
        context_window=200_000,
        use_max_completion_tokens=True,
    ),
    "o3": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        fixed_temperature=1.0,
        supports_json_schema=True,
        context_window=200_000,
        use_max_completion_tokens=True,
    ),
    "o4": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        fixed_temperature=1.0,
        supports_json_schema=True,
        context_window=200_000,
        use_max_completion_tokens=True,
    ),
    "gpt-4.1": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        supports_json_schema=True,
        context_window=1_000_000,
    ),
    "gpt-4o": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        supports_json_schema=True,
        context_window=128_000,
    ),
    # Kimi / Moonshot
    "kimi-for-coding": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        fixed_temperature=1.0,
        supports_json_schema=False,
        context_window=256_000,
    ),
    "kimi-k2-thinking": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=True,
        supports_json_schema=False,
        context_window=256_000,
    ),
    "kimi-k2.5": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        fixed_temperature=1.0,
        supports_json_schema=False,
        context_window=256_000,
    ),
    "kimi-k2": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        supports_json_schema=False,
        context_window=128_000,
    ),
    # DeepSeek
    "deepseek-reasoner": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        supports_json_schema=False,
        context_window=128_000,
    ),
    "deepseek-r1": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        supports_json_schema=False,
        context_window=128_000,
    ),
    "deepseek-chat": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        supports_json_schema=False,
        context_window=128_000,
    ),
    # Google Gemini 2.5 & 3.x
    "gemini-3": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=True,
        supports_json_schema=True,
        context_window=1_000_000,
    ),
    "gemini-2.5-pro": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=True,
        supports_json_schema=True,
        context_window=1_000_000,
    ),
    "gemini-2.5-flash": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=True,
        supports_json_schema=True,
        context_window=1_000_000,
    ),
    # Qwen QwQ / GLM-Z1
    "qwq": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=True,
    ),
    "glm-z1": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=True,
        supports_json_schema=False,
    ),
    "glm-4.5": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        supports_json_schema=False,
        context_window=128_000,
    ),
    # Anthropic Claude
    "claude-": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=200_000,
    ),
}

# Fallback markers only for unknown custom/third-party reasoning model names
# not explicitly listed in MODEL_CAPABILITIES (e.g. OpenRouter variants).
_FALLBACK_REASONING_MARKERS = ("reasoner", "reasoning", "thinking", "-z1", "deepseek-r1", "qwq")


def register_model_capabilities(prefix: str, capabilities: ModelCapabilities) -> None:
    """Register or override capabilities for a model ID or prefix."""
    MODEL_CAPABILITIES[prefix.lower()] = capabilities


def get_model_capabilities(model_id: str) -> ModelCapabilities:
    """Look up ``ModelCapabilities`` for ``model_id``.

    Strips provider namespace prefixes (e.g. ``openai/gpt-5`` -> ``gpt-5``)
    and matches the longest prefix entry in :data:`MODEL_CAPABILITIES`.
    """
    if not isinstance(model_id, str) or not model_id:
        return _DEFAULT_CAPABILITIES

    base = model_id.strip().lower().rsplit("/", 1)[-1]

    # Exact match first
    if base in MODEL_CAPABILITIES:
        return MODEL_CAPABILITIES[base]

    # Longest prefix match
    best_prefix = ""
    best_caps: ModelCapabilities | None = None
    for prefix, caps in MODEL_CAPABILITIES.items():
        if base.startswith(prefix) and len(prefix) > len(best_prefix):
            best_prefix = prefix
            best_caps = caps
    if best_caps is not None:
        return best_caps

    # Fallback heuristic for unlisted custom reasoning variants
    if any(marker in base for marker in _FALLBACK_REASONING_MARKERS):
        return ModelCapabilities(
            is_reasoning=True,
            default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        )
    return _DEFAULT_CAPABILITIES


def is_reasoning_model(model_id: str) -> bool:
    """Return True if ``model_id`` spends completion tokens on reasoning."""
    return get_model_capabilities(model_id).is_reasoning


def default_max_tokens_for(model_id: str) -> int | None:
    """Return capability-aware default ``max_tokens`` for ``model_id``, or ``None``."""
    return get_model_capabilities(model_id).default_max_tokens


def default_timeout_ms_for(model_id: str) -> int | None:
    """Return capability-aware default ``timeout_ms`` for ``model_id``, or ``None``.

    Reasoning models return ``DEFAULT_REASONING_TIMEOUT_MS`` (120s) unless a
    model-specific ``default_timeout_ms`` is set in :data:`MODEL_CAPABILITIES`.
    """
    caps = get_model_capabilities(model_id)
    if caps.default_timeout_ms is not None:
        return caps.default_timeout_ms
    if caps.is_reasoning:
        return DEFAULT_REASONING_TIMEOUT_MS
    return None
