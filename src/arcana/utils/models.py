"""Model capability registry shared by the runtime and gateway.

Replaces ad-hoc substring name sniffing with an explicit, extensible capability
table so call sites pick sane defaults (reasoning ``max_tokens``, temperature
constraints, ``json_schema`` support) for known models while allowing callers
to register custom models at runtime.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)
_WARNED_FALLBACK_MODELS: set[str] = set()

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


#: Default fallback pricing (USD per 1M tokens) when a model has no explicit
#: pricing configured in :data:`MODEL_CAPABILITIES`.
DEFAULT_FALLBACK_INPUT_COST_PER_1M = 0.15
DEFAULT_FALLBACK_OUTPUT_COST_PER_1M = 0.60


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
    # Reference pricing in USD per 1M tokens (None = unpriced / fallback estimate)
    input_cost_per_1m: float | None = None
    output_cost_per_1m: float | None = None
    cache_read_cost_per_1m: float | None = None
    cache_write_cost_per_1m: float | None = None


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
        input_cost_per_1m=1.25,
        output_cost_per_1m=10.00,
        cache_read_cost_per_1m=0.125,
    ),
    "gpt-5-pro": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        fixed_temperature=1.0,
        supports_json_schema=True,
        context_window=256_000,
        use_max_completion_tokens=True,
        input_cost_per_1m=15.00,
        output_cost_per_1m=120.00,
        cache_read_cost_per_1m=1.50,
    ),
    "gpt-5.2-pro": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        fixed_temperature=1.0,
        supports_json_schema=True,
        context_window=256_000,
        use_max_completion_tokens=True,
        input_cost_per_1m=21.00,
        output_cost_per_1m=168.00,
        cache_read_cost_per_1m=2.10,
    ),
    "gpt-5-mini": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        fixed_temperature=1.0,
        supports_json_schema=True,
        context_window=256_000,
        use_max_completion_tokens=True,
        input_cost_per_1m=0.25,
        output_cost_per_1m=2.00,
        cache_read_cost_per_1m=0.025,
    ),
    "gpt-5-nano": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        fixed_temperature=1.0,
        supports_json_schema=True,
        context_window=256_000,
        use_max_completion_tokens=True,
        input_cost_per_1m=0.05,
        output_cost_per_1m=0.40,
        cache_read_cost_per_1m=0.005,
    ),
    "o1": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        fixed_temperature=1.0,
        supports_json_schema=True,
        context_window=200_000,
        use_max_completion_tokens=True,
        input_cost_per_1m=15.00,
        output_cost_per_1m=60.00,
        cache_read_cost_per_1m=7.50,
    ),
    "o1-pro": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        fixed_temperature=1.0,
        supports_json_schema=True,
        context_window=200_000,
        use_max_completion_tokens=True,
        input_cost_per_1m=150.00,
        output_cost_per_1m=600.00,
        cache_read_cost_per_1m=75.00,
    ),
    "o1-mini": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        fixed_temperature=1.0,
        supports_json_schema=True,
        context_window=128_000,
        use_max_completion_tokens=True,
        input_cost_per_1m=1.10,
        output_cost_per_1m=4.40,
        cache_read_cost_per_1m=0.55,
    ),
    "o3": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        fixed_temperature=1.0,
        supports_json_schema=True,
        context_window=200_000,
        use_max_completion_tokens=True,
        input_cost_per_1m=2.00,
        output_cost_per_1m=8.00,
        cache_read_cost_per_1m=0.50,
    ),
    "o3-pro": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        fixed_temperature=1.0,
        supports_json_schema=True,
        context_window=200_000,
        use_max_completion_tokens=True,
        input_cost_per_1m=20.00,
        output_cost_per_1m=80.00,
        cache_read_cost_per_1m=5.00,
    ),
    "o3-mini": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        fixed_temperature=1.0,
        supports_json_schema=True,
        context_window=200_000,
        use_max_completion_tokens=True,
        input_cost_per_1m=1.10,
        output_cost_per_1m=4.40,
        cache_read_cost_per_1m=0.55,
    ),
    "o4": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        fixed_temperature=1.0,
        supports_json_schema=True,
        context_window=200_000,
        use_max_completion_tokens=True,
        input_cost_per_1m=1.10,
        output_cost_per_1m=4.40,
        cache_read_cost_per_1m=0.275,
    ),
    "gpt-4.1": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        supports_json_schema=True,
        context_window=1_000_000,
        input_cost_per_1m=2.00,
        output_cost_per_1m=8.00,
        cache_read_cost_per_1m=0.50,
    ),
    "gpt-4.1-mini": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        supports_json_schema=True,
        context_window=1_000_000,
        input_cost_per_1m=0.40,
        output_cost_per_1m=1.60,
        cache_read_cost_per_1m=0.10,
    ),
    "gpt-4.1-nano": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        supports_json_schema=True,
        context_window=1_000_000,
        input_cost_per_1m=0.10,
        output_cost_per_1m=0.40,
        cache_read_cost_per_1m=0.025,
    ),
    "gpt-4o": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        supports_json_schema=True,
        context_window=128_000,
        input_cost_per_1m=2.50,
        output_cost_per_1m=10.00,
        cache_read_cost_per_1m=1.25,
    ),
    "gpt-4o-mini": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        supports_json_schema=True,
        context_window=128_000,
        input_cost_per_1m=0.15,
        output_cost_per_1m=0.60,
        cache_read_cost_per_1m=0.075,
    ),
    # Kimi / Moonshot
    "kimi-for-coding": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        fixed_temperature=1.0,
        supports_json_schema=False,
        context_window=256_000,
        input_cost_per_1m=0.60,
        output_cost_per_1m=2.50,
        cache_read_cost_per_1m=0.06,
        cache_write_cost_per_1m=0.75,
    ),
    "kimi-k2-thinking": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=True,
        supports_json_schema=False,
        context_window=256_000,
        input_cost_per_1m=0.60,
        output_cost_per_1m=2.50,
        cache_read_cost_per_1m=0.06,
        cache_write_cost_per_1m=0.75,
    ),
    "kimi-k2.5": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        fixed_temperature=1.0,
        supports_json_schema=False,
        context_window=256_000,
        input_cost_per_1m=0.60,
        output_cost_per_1m=3.00,
        cache_read_cost_per_1m=0.06,
        cache_write_cost_per_1m=0.75,
    ),
    "kimi-k2": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        supports_json_schema=False,
        context_window=128_000,
        input_cost_per_1m=0.60,
        output_cost_per_1m=2.50,
        cache_read_cost_per_1m=0.06,
        cache_write_cost_per_1m=0.75,
    ),
    # MiniMax
    "minimax-m2": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=True,
        supports_json_schema=False,
        context_window=200_000,
        input_cost_per_1m=0.30,
        output_cost_per_1m=1.20,
        cache_read_cost_per_1m=0.03,
        cache_write_cost_per_1m=0.375,
    ),
    # DeepSeek
    "deepseek-reasoner": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        supports_json_schema=False,
        context_window=128_000,
        input_cost_per_1m=0.55,
        output_cost_per_1m=2.19,
        cache_read_cost_per_1m=0.14,
    ),
    "deepseek-r1": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=False,
        supports_json_schema=False,
        context_window=128_000,
        input_cost_per_1m=0.55,
        output_cost_per_1m=2.19,
        cache_read_cost_per_1m=0.14,
    ),
    "deepseek-chat": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        supports_json_schema=False,
        context_window=128_000,
        input_cost_per_1m=0.28,
        output_cost_per_1m=0.42,
        cache_read_cost_per_1m=0.07,
    ),
    # Google Gemini 2.5 & 3.x
    "gemini-3-flash": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=True,
        supports_json_schema=True,
        context_window=1_000_000,
        input_cost_per_1m=0.50,
        output_cost_per_1m=3.00,
        cache_read_cost_per_1m=0.125,
    ),
    "gemini-3": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=True,
        supports_json_schema=True,
        context_window=1_000_000,
        input_cost_per_1m=2.00,
        output_cost_per_1m=12.00,
        cache_read_cost_per_1m=0.50,
    ),
    "gemini-2.5-pro": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=True,
        supports_json_schema=True,
        context_window=1_000_000,
        input_cost_per_1m=1.25,
        output_cost_per_1m=10.00,
        cache_read_cost_per_1m=0.3125,
    ),
    "gemini-2.5-flash": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=True,
        supports_json_schema=True,
        context_window=1_000_000,
        input_cost_per_1m=0.30,
        output_cost_per_1m=2.50,
        cache_read_cost_per_1m=0.075,
    ),
    "gemini-2.5-flash-lite": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        supports_json_schema=True,
        context_window=1_000_000,
        input_cost_per_1m=0.10,
        output_cost_per_1m=0.40,
        cache_read_cost_per_1m=0.025,
    ),
    "gemini-2.0-flash": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        supports_json_schema=True,
        context_window=1_000_000,
        input_cost_per_1m=0.10,
        output_cost_per_1m=0.40,
        cache_read_cost_per_1m=0.025,
    ),
    # Qwen QwQ / GLM-Z1
    "qwq": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=True,
        input_cost_per_1m=0.20,
        output_cost_per_1m=0.60,
        cache_read_cost_per_1m=0.10,
    ),
    "glm-z1": ModelCapabilities(
        is_reasoning=True,
        default_max_tokens=DEFAULT_REASONING_MAX_TOKENS,
        supports_temperature=True,
        supports_json_schema=False,
        input_cost_per_1m=0.50,
        output_cost_per_1m=2.00,
        cache_read_cost_per_1m=0.125,
    ),
    "glm-4.5": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        supports_json_schema=False,
        context_window=128_000,
        input_cost_per_1m=0.60,
        output_cost_per_1m=2.20,
        cache_read_cost_per_1m=0.15,
    ),
    # Anthropic Claude 5 family (1M context window; standard <=100K tier for Haiku 5.5)
    "claude-fable-5-2": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=1_000_000,
        input_cost_per_1m=8.00,
        output_cost_per_1m=40.00,
        cache_read_cost_per_1m=0.20,
        cache_write_cost_per_1m=10.00,
    ),
    "claude-fable-5-1": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=1_000_000,
        input_cost_per_1m=10.00,
        output_cost_per_1m=50.00,
        cache_read_cost_per_1m=0.25,
        cache_write_cost_per_1m=12.50,
    ),
    "claude-fable-5": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=1_000_000,
        input_cost_per_1m=10.00,
        output_cost_per_1m=50.00,
        cache_read_cost_per_1m=1.00,
        cache_write_cost_per_1m=12.50,
    ),
    "claude-mythos-5-2": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=1_000_000,
        input_cost_per_1m=8.00,
        output_cost_per_1m=40.00,
        cache_read_cost_per_1m=0.20,
        cache_write_cost_per_1m=10.00,
    ),
    "claude-mythos-5-1": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=1_000_000,
        input_cost_per_1m=10.00,
        output_cost_per_1m=50.00,
        cache_read_cost_per_1m=0.25,
        cache_write_cost_per_1m=12.50,
    ),
    "claude-mythos-5": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=1_000_000,
        input_cost_per_1m=10.00,
        output_cost_per_1m=50.00,
        cache_read_cost_per_1m=1.00,
        cache_write_cost_per_1m=12.50,
    ),
    "claude-opus-5-6": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=1_000_000,
        input_cost_per_1m=4.00,
        output_cost_per_1m=20.00,
        cache_read_cost_per_1m=0.20,
        cache_write_cost_per_1m=5.00,
    ),
    "claude-opus-5-5": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=1_000_000,
        input_cost_per_1m=4.00,
        output_cost_per_1m=20.00,
        cache_read_cost_per_1m=0.20,
        cache_write_cost_per_1m=5.00,
    ),
    "claude-opus-5": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=1_000_000,
        input_cost_per_1m=5.00,
        output_cost_per_1m=25.00,
        cache_read_cost_per_1m=0.50,
        cache_write_cost_per_1m=6.25,
    ),
    "claude-sonnet-5-6": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=1_000_000,
        input_cost_per_1m=2.00,
        output_cost_per_1m=10.00,
        cache_read_cost_per_1m=0.10,
        cache_write_cost_per_1m=2.50,
    ),
    "claude-sonnet-5-5": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=1_000_000,
        input_cost_per_1m=2.00,
        output_cost_per_1m=10.00,
        cache_read_cost_per_1m=0.10,
        cache_write_cost_per_1m=2.50,
    ),
    "claude-sonnet-5": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=1_000_000,
        input_cost_per_1m=2.00,
        output_cost_per_1m=10.00,
        cache_read_cost_per_1m=0.20,
        cache_write_cost_per_1m=2.50,
    ),
    "claude-haiku-5-5": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=1_000_000,
        input_cost_per_1m=0.10,
        output_cost_per_1m=0.50,
        cache_read_cost_per_1m=0.01,
        cache_write_cost_per_1m=0.125,
    ),
    "claude-haiku-5": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=1_000_000,
        input_cost_per_1m=0.10,
        output_cost_per_1m=0.50,
        cache_read_cost_per_1m=0.01,
        cache_write_cost_per_1m=0.125,
    ),
    # Anthropic Claude 4 / 3 family
    "claude-opus-4-7": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=200_000,
        input_cost_per_1m=5.00,
        output_cost_per_1m=25.00,
        cache_read_cost_per_1m=0.50,
        cache_write_cost_per_1m=6.25,
    ),
    "claude-opus-4-6": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=200_000,
        input_cost_per_1m=5.00,
        output_cost_per_1m=25.00,
        cache_read_cost_per_1m=0.50,
        cache_write_cost_per_1m=6.25,
    ),
    "claude-opus-4-5": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=200_000,
        input_cost_per_1m=5.00,
        output_cost_per_1m=25.00,
        cache_read_cost_per_1m=0.50,
        cache_write_cost_per_1m=6.25,
    ),
    "claude-opus-4": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=200_000,
        input_cost_per_1m=15.00,
        output_cost_per_1m=75.00,
        cache_read_cost_per_1m=1.50,
        cache_write_cost_per_1m=18.75,
    ),
    "claude-sonnet-4": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=200_000,
        input_cost_per_1m=3.00,
        output_cost_per_1m=15.00,
        cache_read_cost_per_1m=0.30,
        cache_write_cost_per_1m=3.75,
    ),
    "claude-haiku-4": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=200_000,
        input_cost_per_1m=1.00,
        output_cost_per_1m=5.00,
        cache_read_cost_per_1m=0.10,
        cache_write_cost_per_1m=1.25,
    ),
    "claude-3-7-sonnet": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=200_000,
        input_cost_per_1m=3.00,
        output_cost_per_1m=15.00,
        cache_read_cost_per_1m=0.30,
        cache_write_cost_per_1m=3.75,
    ),
    "claude-3-5-sonnet": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=200_000,
        input_cost_per_1m=3.00,
        output_cost_per_1m=15.00,
        cache_read_cost_per_1m=0.30,
        cache_write_cost_per_1m=3.75,
    ),
    "claude-3-5-haiku": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=200_000,
        input_cost_per_1m=0.80,
        output_cost_per_1m=4.00,
        cache_read_cost_per_1m=0.08,
        cache_write_cost_per_1m=1.00,
    ),
    "claude-3-opus": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=200_000,
        input_cost_per_1m=15.00,
        output_cost_per_1m=75.00,
        cache_read_cost_per_1m=1.50,
        cache_write_cost_per_1m=18.75,
    ),
    "claude-3-haiku": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=200_000,
        input_cost_per_1m=0.25,
        output_cost_per_1m=1.25,
        cache_read_cost_per_1m=0.03,
        cache_write_cost_per_1m=0.30,
    ),
    # Family-level fallbacks for unlisted Claude versions (e.g. claude-opus-6)
    # so frontier Claude models never silently fall back to $0.15/$0.60.
    "claude-fable-": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=1_000_000,
        input_cost_per_1m=8.00,
        output_cost_per_1m=40.00,
        cache_read_cost_per_1m=0.20,
        cache_write_cost_per_1m=10.00,
    ),
    "claude-mythos-": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=1_000_000,
        input_cost_per_1m=8.00,
        output_cost_per_1m=40.00,
        cache_read_cost_per_1m=0.20,
        cache_write_cost_per_1m=10.00,
    ),
    "claude-opus-": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=200_000,
        input_cost_per_1m=5.00,
        output_cost_per_1m=25.00,
        cache_read_cost_per_1m=0.50,
        cache_write_cost_per_1m=6.25,
    ),
    "claude-sonnet-": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=200_000,
        input_cost_per_1m=3.00,
        output_cost_per_1m=15.00,
        cache_read_cost_per_1m=0.30,
        cache_write_cost_per_1m=3.75,
    ),
    "claude-haiku-": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=200_000,
        input_cost_per_1m=1.00,
        output_cost_per_1m=5.00,
        cache_read_cost_per_1m=0.10,
        cache_write_cost_per_1m=1.25,
    ),
    "claude-3-opus-": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=200_000,
        input_cost_per_1m=15.00,
        output_cost_per_1m=75.00,
        cache_read_cost_per_1m=1.50,
        cache_write_cost_per_1m=18.75,
    ),
    "claude-3-5-sonnet-": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=200_000,
        input_cost_per_1m=3.00,
        output_cost_per_1m=15.00,
        cache_read_cost_per_1m=0.30,
        cache_write_cost_per_1m=3.75,
    ),
    "claude-3-sonnet-": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=200_000,
        input_cost_per_1m=3.00,
        output_cost_per_1m=15.00,
        cache_read_cost_per_1m=0.30,
        cache_write_cost_per_1m=3.75,
    ),
    "claude-3-5-haiku-": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=200_000,
        input_cost_per_1m=0.80,
        output_cost_per_1m=4.00,
        cache_read_cost_per_1m=0.08,
        cache_write_cost_per_1m=1.00,
    ),
    "claude-3-haiku-": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=200_000,
        input_cost_per_1m=0.25,
        output_cost_per_1m=1.25,
        cache_read_cost_per_1m=0.03,
        cache_write_cost_per_1m=0.30,
    ),
    "claude-": ModelCapabilities(
        is_reasoning=False,
        supports_temperature=True,
        context_window=200_000,
    ),
}

# Cloud/Bedrock vendor prefix stripper: handles forms like
# "anthropic.claude-opus-4-20250514-v1:0", "us.anthropic.claude-opus-4-6-v1:0",
# "global.anthropic.claude-sonnet-5-5-v1:0", "arn:...:foundation-model/anthropic.claude-..."
_CLOUD_VENDOR_PREFIX_RE = re.compile(
    r"^(?:(?:us|eu|ap|global|apac|jp|au|ca|uk)\.)?"
    r"(?:anthropic|amazon|meta|mistral|cohere|deepseek|ai21|google|openai)\."
)

# Fallback markers only for unknown custom/third-party reasoning model names
# not explicitly listed in MODEL_CAPABILITIES (e.g. OpenRouter variants).
_FALLBACK_REASONING_MARKERS = ("reasoner", "reasoning", "thinking", "-z1", "deepseek-r1", "qwq")


# Track caller-registered prefixes separately so explicit runtime overrides via
# register_model_capabilities() always take precedence over built-in fallbacks.
_CALLER_REGISTERED_KEYS: set[str] = set()


def register_model_capabilities(prefix: str, capabilities: ModelCapabilities) -> None:
    """Register or override capabilities for a model ID or prefix."""
    key = prefix.lower()
    MODEL_CAPABILITIES[key] = capabilities
    _CALLER_REGISTERED_KEYS.add(key)


def _match_in_mapping(
    candidates: tuple[str, ...], keys: set[str] | dict[str, ModelCapabilities]
) -> ModelCapabilities | None:
    for candidate in candidates:
        if candidate in keys and candidate in MODEL_CAPABILITIES:
            return MODEL_CAPABILITIES[candidate]
    for candidate in candidates:
        best_prefix = ""
        best_caps: ModelCapabilities | None = None
        for prefix in keys:
            if (
                prefix in MODEL_CAPABILITIES
                and candidate.startswith(prefix)
                and len(prefix) > len(best_prefix)
            ):
                best_prefix = prefix
                best_caps = MODEL_CAPABILITIES[prefix]
        if best_caps is not None:
            return best_caps
    return None


def get_model_capabilities(model_id: str) -> ModelCapabilities:
    """Look up ``ModelCapabilities`` for ``model_id``.

    Caller-registered overrides via :func:`register_model_capabilities` always
    take precedence over built-in entries (checked on raw ID, namespace-stripped
    tail, and cloud/Bedrock-stripped name before built-in fallbacks).
    """
    if not isinstance(model_id, str) or not model_id:
        return _DEFAULT_CAPABILITIES

    raw = model_id.strip().lower()
    tail = raw.rsplit("/", 1)[-1]
    stripped = _CLOUD_VENDOR_PREFIX_RE.sub("", tail)
    candidates = (raw, tail, stripped)

    if _CALLER_REGISTERED_KEYS:
        caller_hit = _match_in_mapping(candidates, _CALLER_REGISTERED_KEYS)
        if caller_hit is not None:
            return caller_hit

    builtin_hit = _match_in_mapping(candidates, MODEL_CAPABILITIES)
    if builtin_hit is not None:
        return builtin_hit

    # Fallback heuristic for unlisted custom reasoning variants
    if any(marker in stripped for marker in _FALLBACK_REASONING_MARKERS):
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


def estimate_usage_cost(
    *,
    prompt_tokens: int,
    completion_tokens: int,
    model_id: str | None = None,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> tuple[float, bool]:
    """Estimate USD cost for a single LLM call and report whether model pricing was used.

    Arcana normalizes ``prompt_tokens`` across OpenAI and Anthropic as the
    **total** prompt tokens inclusive of cache reads and cache writes. Cached
    counts are clamped to ``prompt_tokens`` so malformed provider payloads
    never produce negative uncached input counts.

    Returns:
        ``(cost_usd, is_model_priced)``. When ``model_id`` is ``None`` or has
        no pricing configured in :data:`MODEL_CAPABILITIES`, falls back to
        ``DEFAULT_FALLBACK_INPUT_COST_PER_1M`` /
        ``DEFAULT_FALLBACK_OUTPUT_COST_PER_1M`` and returns ``is_model_priced=False``.
    """
    safe_prompt = max(0, prompt_tokens)
    safe_completion = max(0, completion_tokens)

    caps = get_model_capabilities(model_id) if model_id else _DEFAULT_CAPABILITIES
    in_rate = caps.input_cost_per_1m
    out_rate = caps.output_cost_per_1m

    if in_rate is not None and out_rate is not None:
        cr_rate = (
            caps.cache_read_cost_per_1m
            if caps.cache_read_cost_per_1m is not None
            else in_rate
        )
        cw_rate = (
            caps.cache_write_cost_per_1m
            if caps.cache_write_cost_per_1m is not None
            else in_rate
        )
        cr = max(0, min(cache_read_tokens, safe_prompt))
        cw = max(0, min(cache_write_tokens, safe_prompt - cr))
        uncached_input = max(0, safe_prompt - cr - cw)
        cost = (
            uncached_input * in_rate
            + cr * cr_rate
            + cw * cw_rate
            + safe_completion * out_rate
        ) / 1_000_000
        return (cost, True)

    if model_id and model_id not in _WARNED_FALLBACK_MODELS:
        _WARNED_FALLBACK_MODELS.add(model_id)
        logger.warning(
            "No pricing configured for model %r; falling back to generic "
            "estimate ($%.2f/M in, $%.2f/M out). Call register_model_capabilities() "
            "to configure exact rates.",
            model_id,
            DEFAULT_FALLBACK_INPUT_COST_PER_1M,
            DEFAULT_FALLBACK_OUTPUT_COST_PER_1M,
        )

    cost = (
        safe_prompt * DEFAULT_FALLBACK_INPUT_COST_PER_1M
        + safe_completion * DEFAULT_FALLBACK_OUTPUT_COST_PER_1M
    ) / 1_000_000
    return (cost, False)


def estimate_preflight_cost(
    *,
    estimated_input_tokens: int,
    reserved_output_tokens: int = 0,
    model_id: str | None = None,
) -> tuple[float, bool]:
    """Conservative pre-flight USD cost estimate prior to dispatching an LLM call.

    Assumes zero cache hits (worst-case uncached input billing) plus
    ``reserved_output_tokens`` billed at the model's output rate.
    """
    return estimate_usage_cost(
        prompt_tokens=max(0, estimated_input_tokens),
        completion_tokens=max(0, reserved_output_tokens),
        model_id=model_id,
    )
