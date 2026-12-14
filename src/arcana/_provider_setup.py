"""Internal provider registration and ModelConfig resolution helpers.

Extracted from ``arcana.runtime_core`` to keep the runtime facade focused on
lifecycle orchestration rather than provider factory boilerplate and model
default resolution.

Layering: L2 internal helper — must NEVER import ``arcana.sdk`` or
``arcana.runtime_core`` at runtime (AST Redline 3).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

from arcana._config import RuntimeConfig
from arcana.contracts.llm import ModelConfig

logger = logging.getLogger(__name__)


def _as_bool(v: Any, default: bool) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        s = v.strip().lower()
        if s in {"true", "1", "yes", "on"}:
            return True
        if s in {"false", "0", "no", "off", ""}:
            return False
    return default


def _build_profile(name: str, cfg: dict[str, Any]) -> Any:
    """Build a ProviderProfile merging built-in defaults with user overrides."""
    from arcana.gateway.providers.openai_compatible import PROFILES, ProviderProfile

    if name in PROFILES:
        base = ProviderProfile(**PROFILES[name].__dict__)
    else:
        base = ProviderProfile(json_schema=False, stream_options=False)
    for flag in ("tool_calls", "json_schema", "json_mode", "streaming", "stream_options"):
        if flag in cfg and cfg[flag] is not None:
            setattr(base, flag, _as_bool(cfg[flag], getattr(base, flag)))
    return base


def setup_providers(
    providers: dict[str, str | dict[str, Any]],
    *,
    default_provider: str,
    trace_writer: Any = None,
) -> Any:
    """Setup provider registry from ``{name: api_key}`` or ``{name: {config...}}``.

    Supported per-provider dict keys (honored uniformly for BOTH built-in
    and custom providers — never silently ignored):
    - ``api_key``: API key string (falls back to ``<NAME>_API_KEY`` env var)
    - ``model``: default model override
    - ``base_url``: custom API base URL override
    - ``temperature``: optional provider-level default temperature
    - ``max_retries``: SDK-level retry count (default ``0``)
    - ``extra_headers``: optional dict of extra HTTP headers
    - ``tool_calls``, ``json_schema``, ``json_mode``, ``streaming``,
      ``stream_options``: capability profile overrides
    """
    from arcana.gateway.providers.openai_compatible import (
        OpenAICompatibleProvider,
        create_deepseek_provider,
        create_gemini_provider,
        create_glm_provider,
        create_kimi_provider,
        create_minimax_provider,
        create_ollama_provider,
    )
    from arcana.gateway.registry import ModelGatewayRegistry

    gateway = ModelGatewayRegistry()

    builtin_openai_compat: dict[str, Callable[..., Any]] = {
        "deepseek": create_deepseek_provider,
        "gemini": create_gemini_provider,
        "kimi": create_kimi_provider,
        "glm": create_glm_provider,
        "minimax": create_minimax_provider,
        "ollama": create_ollama_provider,
    }

    for name, config_value in providers.items():
        cfg_dict: dict[str, Any] = config_value if isinstance(config_value, dict) else {}
        api_key = (
            str(cfg_dict.get("api_key", ""))
            if isinstance(config_value, dict)
            else str(config_value)
        )
        model_override = cfg_dict.get("model")
        base_url_override = cfg_dict.get("base_url")
        temp_override = cfg_dict.get("temperature")
        if isinstance(temp_override, str) and temp_override.strip():
            temp_override = float(temp_override)
        elif not isinstance(temp_override, (int, float)):
            temp_override = None
        else:
            temp_override = float(temp_override)

        raw_retries = cfg_dict.get("max_retries", 0)
        max_retries = int(raw_retries) if raw_retries is not None else 0
        extra_headers = cfg_dict.get("extra_headers")
        if not isinstance(extra_headers, dict):
            extra_headers = None

        # Resolve from env if empty
        if not api_key and name != "ollama":
            env_var = f"{name.upper()}_API_KEY"
            api_key = os.environ.get(env_var, "")

        if name == "anthropic":
            from arcana.gateway.providers.anthropic import AnthropicProvider

            provider_instance: Any = AnthropicProvider(
                api_key=api_key,
                trace_writer=trace_writer,
                base_url=str(base_url_override) if base_url_override else None,
                default_model=str(model_override) if model_override else None,
                default_temperature=temp_override,
                max_retries=max_retries,
                extra_headers=extra_headers,
            )
            gateway.register(name, provider_instance)
        elif name == "openai":
            provider_instance = OpenAICompatibleProvider(
                provider_name="openai",
                api_key=api_key,
                base_url=(
                    str(base_url_override)
                    if base_url_override
                    else "https://api.openai.com/v1"
                ),
                default_model=str(model_override) if model_override else "gpt-4.1-mini",
                supported_models=[
                    "gpt-4.1-mini",
                    "gpt-4.1",
                    "gpt-4o-mini",
                    "gpt-5",
                    "o3",
                    "o4-mini",
                ],
                trace_writer=trace_writer,
                extra_headers=extra_headers,
                profile=_build_profile("openai", cfg_dict),
                default_temperature=temp_override,
                max_retries=max_retries,
            )
            gateway.register(name, provider_instance)
        elif name in builtin_openai_compat:
            factory = builtin_openai_compat[name]
            kw: dict[str, Any] = {
                "trace_writer": trace_writer,
                "default_temperature": temp_override,
                "max_retries": max_retries,
                "extra_headers": extra_headers,
                "profile": _build_profile(name, cfg_dict),
            }
            if base_url_override:
                kw["base_url"] = str(base_url_override)
            if model_override:
                kw["default_model"] = str(model_override)
            if name == "ollama":
                provider_instance = factory(**kw)
            else:
                provider_instance = factory(api_key, **kw)
            gateway.register(name, provider_instance)
        elif isinstance(config_value, dict) and base_url_override:
            provider_instance = OpenAICompatibleProvider(
                provider_name=name,
                api_key=api_key,
                base_url=str(base_url_override),
                default_model=str(model_override) if model_override else None,
                trace_writer=trace_writer,
                extra_headers=extra_headers,
                profile=_build_profile(name, cfg_dict),
                default_temperature=temp_override,
                max_retries=max_retries,
            )
            gateway.register(name, provider_instance)
        else:
            supported = [*builtin_openai_compat.keys(), "openai", "anthropic"]
            raise ValueError(
                f"Unknown provider '{name}'. "
                f"Supported: {supported}. "
                f"For custom providers, pass a dict with 'base_url': "
                f"providers={{'{name}': {{'api_key': '...', 'base_url': '...', 'model': '...'}}}}"
            )

    if providers:
        gateway.set_default(default_provider)

        # Auto-build fallback chain: default provider falls back to the
        # remaining registered providers in dict insertion order.
        provider_names = list(providers.keys())
        fallbacks = [n for n in provider_names if n != default_provider]
        if fallbacks:
            gateway.set_fallback_chain(default_provider, fallbacks)
            logger.info(
                "Provider fallback chain: %s -> %s",
                default_provider,
                " -> ".join(fallbacks),
            )

    return gateway


def build_model_config(
    provider_name: str,
    model_id: str,
    *,
    config: RuntimeConfig,
    gateway: Any = None,
    temperature: float | None = None,
) -> ModelConfig:
    """Build a ModelConfig, applying runtime-level LLM call defaults.

    ``RuntimeConfig.default_temperature`` / ``default_timeout_ms`` /
    ``default_max_tokens`` apply when set. Temperature precedence is:
    explicit ``temperature`` > ``RuntimeConfig.default_temperature`` >
    provider ``_default_temperature`` > ``None`` (omitted from API params).
    When ``default_max_tokens`` is None, reasoning models identified via
    :func:`arcana.utils.models.default_max_tokens_for` receive
    ``DEFAULT_REASONING_MAX_TOKENS`` so thinking does not starve output.
    """
    from arcana.utils.models import default_max_tokens_for, default_timeout_ms_for

    overrides: dict[str, Any] = {}
    effective_temp = temperature
    if effective_temp is None:
        effective_temp = config.default_temperature
    if effective_temp is None and gateway is not None:
        provider = gateway.get(provider_name)
        prov_temp = getattr(provider, "_default_temperature", None)
        if isinstance(prov_temp, (int, float)):
            effective_temp = float(prov_temp)
    if effective_temp is not None:
        overrides["temperature"] = effective_temp

    if config.default_timeout_ms is not None:
        overrides["timeout_ms"] = config.default_timeout_ms
    elif (reasoning_timeout := default_timeout_ms_for(model_id)) is not None:
        overrides["timeout_ms"] = reasoning_timeout

    if config.default_max_tokens is not None:
        overrides["max_tokens"] = config.default_max_tokens
    elif (reasoning_mt := default_max_tokens_for(model_id)) is not None:
        overrides["max_tokens"] = reasoning_mt

    return ModelConfig(provider=provider_name, model_id=model_id, **overrides)


def resolve_model_config(
    *,
    config: RuntimeConfig,
    gateway: Any,
    build_fn: Callable[..., ModelConfig] | None = None,
) -> ModelConfig:
    """Resolve the default ModelConfig from RuntimeConfig and gateway.

    Resolution order:
    1. ``RuntimeConfig.default_model`` (user-provided)
    2. Provider's ``default_model`` attribute
    3. Raise ``ValueError`` -- never guess a hardcoded model name
    """
    provider_name = config.default_provider
    model_id = config.default_model
    if not model_id:
        provider = gateway.get(provider_name)
        if (
            provider
            and hasattr(provider, "default_model")
            and isinstance(provider.default_model, str)
        ):
            model_id = provider.default_model
        else:
            msg = (
                f"No default model configured for provider '{provider_name}'. "
                "Pass default_model in RuntimeConfig or register a provider with a default_model."
            )
            raise ValueError(msg)
    if build_fn is not None:
        return build_fn(provider_name, model_id)
    return build_model_config(provider_name, model_id, config=config, gateway=gateway)


def resolve_override_model_config(
    *,
    config: RuntimeConfig,
    gateway: Any,
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    build_fn: Callable[..., ModelConfig] | None = None,
) -> ModelConfig:
    """Resolve a ModelConfig when per-run provider/model/temperature overrides are set."""
    resolved_provider = provider or config.default_provider
    resolved_model_id = model or config.default_model
    if not resolved_model_id:
        p = gateway.get(resolved_provider)
        if p and hasattr(p, "default_model") and isinstance(p.default_model, str):
            resolved_model_id = p.default_model
        else:
            raise ValueError(f"No default model for provider '{resolved_provider}'")
    if build_fn is not None:
        return build_fn(
            resolved_provider,
            resolved_model_id,
            temperature=temperature,
        )
    return build_model_config(
        resolved_provider,
        resolved_model_id,
        config=config,
        gateway=gateway,
        temperature=temperature,
    )


def resolve_resumed_model_config(
    run_id: str,
    saved_cfg: dict[str, Any],
    *,
    config: RuntimeConfig,
    gateway: Any,
    resolve_default_fn: Callable[[], ModelConfig] | None = None,
    build_fn: Callable[..., ModelConfig] | None = None,
) -> ModelConfig:
    """Restore per-run provider/model/LLM parameter config captured in a checkpoint."""
    _resolve_default = resolve_default_fn or (
        lambda: resolve_model_config(config=config, gateway=gateway, build_fn=build_fn)
    )
    _build = build_fn or (
        lambda p, m: build_model_config(p, m, config=config, gateway=gateway)
    )

    saved_provider = saved_cfg.get("provider")
    saved_model = saved_cfg.get("model_id")
    if isinstance(saved_provider, str) and saved_provider:
        if gateway.get(saved_provider) is None:
            registered = gateway.list_providers()
            raise ValueError(
                f"Cannot resume run '{run_id}': checkpoint requires provider "
                f"'{saved_provider}' (model '{saved_model or 'default'}'), which is "
                f"not registered on this Runtime (registered: {registered}). "
                f"Register '{saved_provider}' before calling resume()."
            )
        if isinstance(saved_model, str) and saved_model:
            resumed_model_config = _build(saved_provider, saved_model)
        else:
            resumed_model_config = _resolve_default().model_copy(
                update={"provider": saved_provider}
            )
    else:
        resumed_model_config = _resolve_default()
        if isinstance(saved_model, str) and saved_model:
            resumed_model_config = resumed_model_config.model_copy(
                update={"model_id": saved_model}
            )

    cfg_overrides: dict[str, Any] = {}
    if isinstance(saved_cfg.get("temperature"), (int, float)):
        cfg_overrides["temperature"] = float(saved_cfg["temperature"])
    if isinstance(saved_cfg.get("max_tokens"), int) and saved_cfg["max_tokens"] > 0:
        cfg_overrides["max_tokens"] = saved_cfg["max_tokens"]
    if isinstance(saved_cfg.get("timeout_ms"), int) and saved_cfg["timeout_ms"] > 0:
        cfg_overrides["timeout_ms"] = saved_cfg["timeout_ms"]
    if cfg_overrides:
        resumed_model_config = resumed_model_config.model_copy(update=cfg_overrides)

    return resumed_model_config
