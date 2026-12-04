"""Tests for reasoning-model heuristics and max_tokens default resolution."""

from __future__ import annotations

import inspect

import pytest

import arcana
from arcana.runtime_core import Runtime, RuntimeConfig
from arcana.utils.models import (
    DEFAULT_REASONING_MAX_TOKENS,
    DEFAULT_REASONING_TIMEOUT_MS,
    default_max_tokens_for,
    default_timeout_ms_for,
    is_reasoning_model,
)


class TestIsReasoningModel:
    @pytest.mark.parametrize(
        "model_id",
        [
            "deepseek-reasoner",
            "deepseek-r1",
            "o1",
            "o1-mini",
            "o3-mini",
            "o4-mini",
            "qwq-32b",
            "glm-z1-air",
            "gemini-2.5-flash-thinking",
            "openrouter/openai/o3",
        ],
    )
    def test_reasoning_models_detected(self, model_id: str):
        assert is_reasoning_model(model_id)
        assert default_max_tokens_for(model_id) == DEFAULT_REASONING_MAX_TOKENS

    @pytest.mark.parametrize(
        "model_id",
        ["deepseek-chat", "gpt-4o-mini", "claude-sonnet-4", "gemini-2.0-flash", "llama3.2"],
    )
    def test_non_reasoning_models(self, model_id: str):
        assert not is_reasoning_model(model_id)
        assert default_max_tokens_for(model_id) is None


class TestReasoningMaxTokensDefault:
    """Reasoning models get a larger max_tokens default when the user
    did not pin one explicitly; explicit values always win."""

    def test_reasoning_default_model_gets_reasoning_max_tokens(self):
        rt = Runtime(
            providers={"deepseek": {"api_key": "sk-xxx", "model": "deepseek-reasoner"}},
        )
        mc = rt._resolve_model_config()
        assert mc.model_id == "deepseek-reasoner"
        assert mc.max_tokens == DEFAULT_REASONING_MAX_TOKENS

    def test_non_reasoning_default_unchanged(self):
        rt = Runtime(providers={"deepseek": "sk-xxx"})
        mc = rt._resolve_model_config()
        assert mc.model_id == "deepseek-chat"
        assert mc.max_tokens == 4096
        assert mc.timeout_ms == 30000

    def test_explicit_max_tokens_wins_over_reasoning_default(self):
        rt = Runtime(
            providers={"deepseek": {"api_key": "sk-xxx", "model": "deepseek-reasoner"}},
            config=RuntimeConfig(default_max_tokens=8192),
        )
        mc = rt._resolve_model_config()
        assert mc.max_tokens == 8192

    def test_build_model_config_reasoning_via_override(self):
        rt = Runtime(providers={"deepseek": "sk-xxx"})
        mc = rt._build_model_config("deepseek", "o3-mini")
        assert mc.max_tokens == DEFAULT_REASONING_MAX_TOKENS
        assert mc.timeout_ms == DEFAULT_REASONING_TIMEOUT_MS

    def test_explicit_timeout_wins_over_reasoning_default(self):
        rt = Runtime(
            providers={"gemini": {"api_key": "AIza-xxx", "model": "gemini-3-flash-preview"}},
            config=RuntimeConfig(default_provider="gemini", default_timeout_ms=60_000),
        )
        mc = rt._resolve_model_config()
        assert mc.timeout_ms == 60_000
        assert default_timeout_ms_for("gemini-3-flash-preview") == DEFAULT_REASONING_TIMEOUT_MS
        assert default_timeout_ms_for("deepseek-chat") is None


class TestSdkRunSignature:
    def test_run_exposes_timeout_and_max_tokens(self):
        params = inspect.signature(arcana.run).parameters
        assert "timeout_ms" in params
        assert "max_tokens" in params
        assert params["timeout_ms"].default is None
        assert params["max_tokens"].default is None
