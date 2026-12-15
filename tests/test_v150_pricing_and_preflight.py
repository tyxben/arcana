"""Unit and Hypothesis property tests for Arcana v1.5.0 model pricing & pre-flight budgets.

Covers:
1. Model-aware pricing with cache-read discounts and cache-write premiums across
   Anthropic, OpenAI, Kimi, MiniMax, DeepSeek, and Gemini families.
2. Codex 76,416-token cache-read scenario demonstrating exact cache discount savings.
3. Unknown model fallback behavior, backward-compatible ``TokenUsage.cost_estimate``,
   and ``BudgetTracker.has_estimated_fallback_cost`` propagation & reset.
4. Custom ``register_model_capabilities`` pricing (including zero-cost local models).
5. ``BudgetTracker.check_preflight`` fail-fast enforcement on tokens, cost, and time,
   including multi-tier parent-child hierarchical trackers.
6. Hypothesis properties: non-negativity, cache-read discount dominance, token-count
   monotonicity, malformed-cache clamping, and hierarchical pre-flight monotonicity.
"""

from __future__ import annotations

import math
import time

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from arcana.contracts.llm import TokenUsage
from arcana.gateway.base import BudgetExceededError
from arcana.gateway.budget import BudgetTracker
from arcana.utils.models import (
    DEFAULT_FALLBACK_INPUT_COST_PER_1M,
    DEFAULT_FALLBACK_OUTPUT_COST_PER_1M,
    MODEL_CAPABILITIES,
    ModelCapabilities,
    estimate_preflight_cost,
    estimate_usage_cost,
    get_model_capabilities,
    register_model_capabilities,
)

# ---------------------------------------------------------------------------
# 1. Model table & cache-read / cache-write pricing
# ---------------------------------------------------------------------------


class TestModelPricingAndCacheDiscounts:
    """Verify cache-read discounts, cache-write premiums, and family coverage."""

    @pytest.mark.parametrize(
        "model_id",
        [
            "claude-opus-4-20250514",
            "claude-sonnet-4-20250514",
            "claude-haiku-4-5",
            "claude-3-5-sonnet-20241022",
            "claude-3-5-haiku-20241022",
            "deepseek-chat",
            "deepseek-reasoner",
            "gemini-2.5-pro",
            "gemini-2.5-flash",
            "gemini-3-flash-preview",
            "minimax-m2.5",
            "kimi-for-coding",
            "kimi-k2-0711-preview",
            "gpt-5",
            "gpt-4.1",
            "gpt-4o",
            "o1",
            "o3",
            "o4-mini",
        ],
    )
    def test_required_families_are_priced_with_cache_read_discount(self, model_id: str) -> None:
        caps = get_model_capabilities(model_id)
        assert caps.input_cost_per_1m is not None and caps.input_cost_per_1m > 0
        assert caps.output_cost_per_1m is not None and caps.output_cost_per_1m > 0
        assert caps.cache_read_cost_per_1m is not None
        assert 0 < caps.cache_read_cost_per_1m < caps.input_cost_per_1m

        uncached_cost, priced_u = estimate_usage_cost(
            prompt_tokens=10_000,
            completion_tokens=1_000,
            model_id=model_id,
        )
        cached_cost, priced_c = estimate_usage_cost(
            prompt_tokens=10_000,
            completion_tokens=1_000,
            model_id=model_id,
            cache_read_tokens=8_000,
        )
        assert priced_u is True
        assert priced_c is True
        assert cached_cost < uncached_cost

    def test_anthropic_cache_read_strictly_reduces_cost(self) -> None:
        """Anthropic cache_read_input_tokens bills at 0.1x input rate."""
        uncached = TokenUsage(prompt_tokens=100_000, completion_tokens=2_000, total_tokens=102_000)
        cached = TokenUsage(
            prompt_tokens=100_000,
            completion_tokens=2_000,
            total_tokens=102_000,
            cache_read_input_tokens=80_000,
        )

        cost_uncached, priced_u = uncached.cost_breakdown("claude-sonnet-4-20250514")
        cost_cached, priced_c = cached.cost_breakdown("claude-sonnet-4-20250514")

        assert priced_u is True and priced_c is True
        # Sonnet 4: $3/M input, $0.30/M cache read, $15/M output
        expected_uncached = (100_000 * 3.0 + 2_000 * 15.0) / 1_000_000
        expected_cached = (20_000 * 3.0 + 80_000 * 0.30 + 2_000 * 15.0) / 1_000_000
        assert math.isclose(cost_uncached, expected_uncached, rel_tol=1e-12)
        assert math.isclose(cost_cached, expected_cached, rel_tol=1e-12)
        assert cost_cached < cost_uncached
        assert math.isclose(cached.cost_for_model("claude-sonnet-4-20250514"), cost_cached)

    def test_openai_cached_tokens_strictly_reduces_cost(self) -> None:
        """OpenAI cached_tokens bills at discounted cache_read_cost_per_1m."""
        uncached = TokenUsage(prompt_tokens=50_000, completion_tokens=1_000, total_tokens=51_000)
        cached = TokenUsage(
            prompt_tokens=50_000,
            completion_tokens=1_000,
            total_tokens=51_000,
            cached_tokens=40_000,
        )

        cost_uncached, priced_u = uncached.cost_breakdown("gpt-4o-2024-11-20")
        cost_cached, priced_c = cached.cost_breakdown("gpt-4o-2024-11-20")

        assert priced_u is True and priced_c is True
        # GPT-4o: $2.50/M input, $1.25/M cache read (0.5x), $10/M output
        expected_uncached = (50_000 * 2.50 + 1_000 * 10.0) / 1_000_000
        expected_cached = (10_000 * 2.50 + 40_000 * 1.25 + 1_000 * 10.0) / 1_000_000
        assert math.isclose(cost_uncached, expected_uncached, rel_tol=1e-12)
        assert math.isclose(cost_cached, expected_cached, rel_tol=1e-12)
        assert cost_cached < cost_uncached

    def test_codex_76416_token_cache_read_scenario_anthropic_and_openai(self) -> None:
        """Regression for the Codex 76,416-token cache-read scenario.

        Verifies exact billing when 76,416 of 80,000 prompt tokens are served
        from prompt cache on both Anthropic (cache_read_input_tokens) and
        OpenAI (cached_tokens).
        """
        prompt_total = 80_000
        cache_read = 76_416
        uncached_part = prompt_total - cache_read  # 3,584
        completion = 1_500

        # Anthropic Claude Sonnet 4
        anthro_usage = TokenUsage(
            prompt_tokens=prompt_total,
            completion_tokens=completion,
            total_tokens=prompt_total + completion,
            cache_read_input_tokens=cache_read,
        )
        anthro_cached, priced_a = anthro_usage.cost_breakdown("claude-sonnet-4-20250514")
        anthro_uncached, _ = TokenUsage(
            prompt_tokens=prompt_total,
            completion_tokens=completion,
            total_tokens=prompt_total + completion,
        ).cost_breakdown("claude-sonnet-4-20250514")
        expected_anthro = (
            uncached_part * 3.00 + cache_read * 0.30 + completion * 15.00
        ) / 1_000_000
        assert priced_a is True
        assert math.isclose(anthro_cached, expected_anthro, rel_tol=1e-12)
        # 76,416 tokens at 90% discount saves > 75% of total call cost here
        assert anthro_cached < anthro_uncached * 0.30

        # OpenAI GPT-5 (with provider prefix to also exercise namespace stripping)
        openai_usage = TokenUsage(
            prompt_tokens=prompt_total,
            completion_tokens=completion,
            total_tokens=prompt_total + completion,
            cached_tokens=cache_read,
        )
        openai_cached, priced_o = openai_usage.cost_breakdown("openai/gpt-5")
        openai_uncached, _ = TokenUsage(
            prompt_tokens=prompt_total,
            completion_tokens=completion,
            total_tokens=prompt_total + completion,
        ).cost_breakdown("openai/gpt-5")
        expected_openai = (
            uncached_part * 1.25 + cache_read * 0.125 + completion * 10.00
        ) / 1_000_000
        assert priced_o is True
        assert math.isclose(openai_cached, expected_openai, rel_tol=1e-12)
        assert openai_cached < openai_uncached * 0.30

    @pytest.mark.parametrize(
        "model_id",
        ["claude-sonnet-4-20250514", "claude-opus-4", "kimi-for-coding", "minimax-m2"],
    )
    def test_cache_write_premium_billed_at_cache_write_rate(self, model_id: str) -> None:
        """Anthropic/Kimi/MiniMax cache creation tokens bill at cache_write_cost_per_1m."""
        caps = get_model_capabilities(model_id)
        assert caps.input_cost_per_1m is not None
        assert caps.output_cost_per_1m is not None
        assert caps.cache_write_cost_per_1m is not None
        assert caps.cache_write_cost_per_1m > caps.input_cost_per_1m

        usage_write = TokenUsage(
            prompt_tokens=10_000,
            completion_tokens=500,
            total_tokens=10_500,
            cache_creation_input_tokens=6_000,
        )
        usage_plain = TokenUsage(
            prompt_tokens=10_000,
            completion_tokens=500,
            total_tokens=10_500,
        )

        cost_write, priced = usage_write.cost_breakdown(model_id)
        cost_plain, _ = usage_plain.cost_breakdown(model_id)

        expected = (
            4_000 * caps.input_cost_per_1m
            + 6_000 * caps.cache_write_cost_per_1m
            + 500 * caps.output_cost_per_1m
        ) / 1_000_000
        assert priced is True
        assert math.isclose(cost_write, expected, rel_tol=1e-12)
        assert cost_write > cost_plain

    def test_combined_cache_read_and_cache_write_partitioning(self) -> None:
        """Anthropic responses carrying both cache_read and cache_creation partition cleanly."""
        # prompt_tokens = 1_500 uncached + 6_000 cache_read + 2_500 cache_write = 10_000
        usage = TokenUsage(
            prompt_tokens=10_000,
            completion_tokens=400,
            total_tokens=10_400,
            cache_read_input_tokens=6_000,
            cache_creation_input_tokens=2_500,
        )
        cost, priced = usage.cost_breakdown("claude-sonnet-4-20250514")
        expected = (
            1_500 * 3.00 + 6_000 * 0.30 + 2_500 * 3.75 + 400 * 15.00
        ) / 1_000_000
        assert priced is True
        assert math.isclose(cost, expected, rel_tol=1e-12)

    def test_cache_write_defaults_to_input_rate_when_none(self) -> None:
        """Models without cache_write_cost_per_1m bill cache writes at input_cost_per_1m."""
        caps = get_model_capabilities("gpt-4.1")
        assert caps.cache_write_cost_per_1m is None

        cost_with_cw, priced = estimate_usage_cost(
            prompt_tokens=10_000,
            completion_tokens=1_000,
            model_id="gpt-4.1",
            cache_write_tokens=4_000,
        )
        cost_plain, _ = estimate_usage_cost(
            prompt_tokens=10_000,
            completion_tokens=1_000,
            model_id="gpt-4.1",
        )
        assert priced is True
        assert math.isclose(cost_with_cw, cost_plain, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# 2. Unknown models, fallback tracking, and custom registration
# ---------------------------------------------------------------------------


class TestFallbackAndCustomPricing:
    """Verify unknown model fallback behavior and custom capability registration."""

    @pytest.mark.parametrize("model_id", [None, "", "unknown-model-v99", "claude-unknown-future"])
    def test_unknown_model_uses_legacy_fallback_and_sets_flag(
        self, model_id: str | None
    ) -> None:
        usage = TokenUsage(
            prompt_tokens=20_000,
            completion_tokens=5_000,
            total_tokens=25_000,
            cache_read_input_tokens=10_000,
        )
        cost, is_priced = usage.cost_breakdown(model_id)
        expected_fallback = (
            20_000 * DEFAULT_FALLBACK_INPUT_COST_PER_1M
            + 5_000 * DEFAULT_FALLBACK_OUTPUT_COST_PER_1M
        ) / 1_000_000

        assert is_priced is False
        assert math.isclose(cost, expected_fallback, rel_tol=1e-12)
        assert math.isclose(cost, usage.cost_estimate, rel_tol=1e-12)

        tracker = BudgetTracker()
        tracker.add_usage(usage, model_id=model_id)
        assert tracker.has_estimated_fallback_cost is True
        assert math.isclose(tracker.cost_usd, usage.cost_estimate, rel_tol=1e-12)

    def test_known_model_and_explicit_cost_do_not_set_fallback_flag(self) -> None:
        usage = TokenUsage(prompt_tokens=10_000, completion_tokens=1_000, total_tokens=11_000)

        tracker_priced = BudgetTracker()
        tracker_priced.add_usage(usage, model_id="claude-sonnet-4-20250514")
        assert tracker_priced.has_estimated_fallback_cost is False
        assert math.isclose(
            tracker_priced.cost_usd,
            usage.cost_for_model("claude-sonnet-4-20250514"),
            rel_tol=1e-12,
        )

        tracker_explicit = BudgetTracker()
        tracker_explicit.add_usage(usage, cost=0.42, model_id="unknown-model")
        assert tracker_explicit.has_estimated_fallback_cost is False
        assert math.isclose(tracker_explicit.cost_usd, 0.42, rel_tol=1e-12)

    def test_fallback_flag_propagates_to_parent_and_resets(self) -> None:
        grandparent = BudgetTracker()
        parent = BudgetTracker(parent=grandparent)
        child = BudgetTracker(parent=parent)

        usage = TokenUsage(prompt_tokens=5_000, completion_tokens=1_000, total_tokens=6_000)

        # Known model first -> flag stays False everywhere
        child.add_usage(usage, model_id="gpt-4o")
        assert child.has_estimated_fallback_cost is False
        assert parent.has_estimated_fallback_cost is False
        assert grandparent.has_estimated_fallback_cost is False

        # Unknown model -> flag flips True up the entire parent chain
        child.add_usage(usage, model_id="totally-unlisted-model")
        assert child.has_estimated_fallback_cost is True
        assert parent.has_estimated_fallback_cost is True
        assert grandparent.has_estimated_fallback_cost is True
        assert math.isclose(child.cost_usd, parent.cost_usd, rel_tol=1e-12)
        assert math.isclose(parent.cost_usd, grandparent.cost_usd, rel_tol=1e-12)

        # reset() clears the flag on that tracker
        child.reset()
        assert child.has_estimated_fallback_cost is False
        assert child.cost_usd == 0.0
        assert child.tokens_used == 0

    def test_custom_register_model_capabilities_pricing(self) -> None:
        prefix = "acme-custom-v150-test"
        free_prefix = "local-ollama-free-v150-test"
        try:
            register_model_capabilities(
                prefix,
                ModelCapabilities(
                    is_reasoning=False,
                    context_window=64_000,
                    input_cost_per_1m=4.0,
                    output_cost_per_1m=16.0,
                    cache_read_cost_per_1m=0.4,
                    cache_write_cost_per_1m=5.0,
                ),
            )
            register_model_capabilities(
                free_prefix,
                ModelCapabilities(
                    input_cost_per_1m=0.0,
                    output_cost_per_1m=0.0,
                ),
            )

            usage = TokenUsage(
                prompt_tokens=10_000,
                completion_tokens=2_000,
                total_tokens=12_000,
                cache_read_input_tokens=5_000,
                cache_creation_input_tokens=2_000,
            )
            cost, is_priced = usage.cost_breakdown(f"{prefix}-2026")
            expected = (3_000 * 4.0 + 5_000 * 0.4 + 2_000 * 5.0 + 2_000 * 16.0) / 1_000_000
            assert is_priced is True
            assert math.isclose(cost, expected, rel_tol=1e-12)

            # Explicit zero-cost model is recognized as priced (not fallback!)
            free_cost, free_priced = usage.cost_breakdown(f"{free_prefix}:7b")
            assert free_priced is True
            assert free_cost == 0.0

            tracker = BudgetTracker()
            tracker.add_usage(usage, model_id=f"{free_prefix}:7b")
            assert tracker.has_estimated_fallback_cost is False
            assert tracker.cost_usd == 0.0
        finally:
            MODEL_CAPABILITIES.pop(prefix, None)
            MODEL_CAPABILITIES.pop(free_prefix, None)


# ---------------------------------------------------------------------------
# 3. Pre-flight budget enforcement (single & hierarchical)
# ---------------------------------------------------------------------------


class TestCheckPreflight:
    """Verify BudgetTracker.check_preflight blocks calls before limits are exceeded."""

    def test_preflight_blocks_token_overflow_before_call(self) -> None:
        tracker = BudgetTracker(max_tokens=10_000, tokens_used=6_000)

        # 6,000 + 3,000 + 1,000 == 10,000 exact limit -> allowed
        tracker.check_preflight(3_000, reserved_output_tokens=1_000, model_id="gpt-4o")

        # 6,000 + 3,000 + 1,001 == 10,001 > 10,000 -> raises
        with pytest.raises(BudgetExceededError) as exc_info:
            tracker.check_preflight(3_000, reserved_output_tokens=1_001, model_id="gpt-4o")
        assert exc_info.value.budget_type == "tokens"
        msg = str(exc_info.value)
        assert "6,000" in msg
        assert "4,001" in msg
        assert "10,000" in msg

    def test_preflight_blocks_cost_overflow_with_model_pricing(self) -> None:
        """Model-specific pre-flight cost catches expensive models before dispatch."""
        # Claude Opus 4: $15/M input, $75/M output.
        # 10,000 input + 2,000 output = $0.15 + $0.15 = $0.30
        projected, priced = estimate_preflight_cost(
            estimated_input_tokens=10_000,
            reserved_output_tokens=2_000,
            model_id="claude-opus-4",
        )
        assert priced is True
        assert math.isclose(projected, 0.30, rel_tol=1e-12)

        tracker = BudgetTracker(max_cost_usd=0.25)
        # Same token count would easily pass under fallback pricing ($0.0027),
        # but MUST be rejected pre-flight for claude-opus-4!
        tracker.check_preflight(10_000, reserved_output_tokens=2_000, model_id=None)

        with pytest.raises(BudgetExceededError) as exc_info:
            tracker.check_preflight(10_000, reserved_output_tokens=2_000, model_id="claude-opus-4")
        assert exc_info.value.budget_type == "cost"
        assert "$0.2500" in str(exc_info.value)

    def test_preflight_blocks_time_overflow(self) -> None:
        tracker = BudgetTracker(
            max_time_ms=100,
            start_time_ms=int(time.time() * 1000) - 500,
        )
        with pytest.raises(BudgetExceededError) as exc_info:
            tracker.check_preflight(10, reserved_output_tokens=10, model_id="gpt-4o")
        assert exc_info.value.budget_type == "time"

    def test_preflight_enforces_parent_and_grandparent_limits(self) -> None:
        root = BudgetTracker(max_tokens=5_000, max_cost_usd=0.05)
        mid = BudgetTracker(max_tokens=50_000, max_cost_usd=5.0, parent=root)
        leaf = BudgetTracker(max_tokens=100_000, max_cost_usd=10.0, parent=mid)

        # Within root limits
        leaf.check_preflight(2_000, reserved_output_tokens=500, model_id="deepseek-chat")

        # Exceeds root token limit (5,000) even though leaf allows 100,000
        with pytest.raises(BudgetExceededError) as tok_exc:
            leaf.check_preflight(4_000, reserved_output_tokens=1_500, model_id="deepseek-chat")
        assert tok_exc.value.budget_type == "tokens"

        # Exceeds root cost limit ($0.05) on claude-opus-4 ($0.015 input + $0.075 output = $0.09)
        with pytest.raises(BudgetExceededError) as cost_exc:
            leaf.check_preflight(1_000, reserved_output_tokens=1_000, model_id="claude-opus-4")
        assert cost_exc.value.budget_type == "cost"

        # After spending some budget via child, root's remaining budget shrinks
        leaf.add_usage(
            TokenUsage(prompt_tokens=3_000, completion_tokens=500, total_tokens=3_500),
            model_id="deepseek-chat",
        )
        assert root.tokens_used == 3_500
        with pytest.raises(BudgetExceededError) as post_exc:
            leaf.check_preflight(1_000, reserved_output_tokens=600, model_id="deepseek-chat")
        assert post_exc.value.budget_type == "tokens"


# ---------------------------------------------------------------------------
# 4. Hypothesis property-based tests
# ---------------------------------------------------------------------------

_PRICED_MODELS = sorted(
    prefix
    for prefix, caps in MODEL_CAPABILITIES.items()
    if caps.input_cost_per_1m is not None and caps.output_cost_per_1m is not None
)
_ALL_MODEL_CHOICES: list[str | None] = [None, "unlisted-custom-model", *_PRICED_MODELS]


class TestPricingAndPreflightProperties:
    """Property-based invariants for model pricing and pre-flight budgets."""

    @settings(max_examples=200, deadline=None)
    @given(
        model_id=st.sampled_from(_ALL_MODEL_CHOICES),
        prompt_tokens=st.integers(min_value=0, max_value=2_000_000),
        completion_tokens=st.integers(min_value=0, max_value=500_000),
        cache_ratio=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
        delta_prompt=st.integers(min_value=0, max_value=100_000),
        delta_completion=st.integers(min_value=0, max_value=100_000),
    )
    def test_cost_non_negative_cache_discounted_and_monotonic(
        self,
        model_id: str | None,
        prompt_tokens: int,
        completion_tokens: int,
        cache_ratio: float,
        delta_prompt: int,
        delta_completion: int,
    ) -> None:
        cache_read = int(prompt_tokens * cache_ratio)
        assert 0 <= cache_read <= prompt_tokens

        cost_uncached, is_priced = estimate_usage_cost(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model_id=model_id,
            cache_read_tokens=0,
        )
        cost_cached, is_priced_cached = estimate_usage_cost(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model_id=model_id,
            cache_read_tokens=cache_read,
        )

        # 1. Non-negativity & consistent priced flag
        assert is_priced == is_priced_cached
        assert cost_uncached >= 0.0
        assert cost_cached >= 0.0

        # 2. Cache-read never increases cost (strictly cheaper when priced & cache_read > 0)
        assert cost_cached <= cost_uncached + 1e-15
        if is_priced and cache_read > 0:
            caps = get_model_capabilities(model_id or "")
            if (
                caps.cache_read_cost_per_1m is not None
                and caps.input_cost_per_1m is not None
                and caps.cache_read_cost_per_1m < caps.input_cost_per_1m
            ):
                assert cost_cached < cost_uncached

        # 3. Monotonic with prompt_tokens (keeping cache_read fixed)
        cost_more_prompt, _ = estimate_usage_cost(
            prompt_tokens=prompt_tokens + delta_prompt,
            completion_tokens=completion_tokens,
            model_id=model_id,
            cache_read_tokens=cache_read,
        )
        assert cost_more_prompt + 1e-15 >= cost_cached

        # 4. Monotonic with completion_tokens
        cost_more_completion, _ = estimate_usage_cost(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens + delta_completion,
            model_id=model_id,
            cache_read_tokens=cache_read,
        )
        assert cost_more_completion + 1e-15 >= cost_cached

    @settings(max_examples=120, deadline=None)
    @given(
        model_id=st.sampled_from(_ALL_MODEL_CHOICES),
        prompt_tokens=st.integers(min_value=-100, max_value=500_000),
        completion_tokens=st.integers(min_value=-100, max_value=100_000),
        cache_read=st.integers(min_value=-100, max_value=600_000),
        cache_write=st.integers(min_value=-100, max_value=600_000),
    )
    def test_malformed_or_overflowing_cache_counts_clamped_safely(
        self,
        model_id: str | None,
        prompt_tokens: int,
        completion_tokens: int,
        cache_read: int,
        cache_write: int,
    ) -> None:
        cost, _ = estimate_usage_cost(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model_id=model_id,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
        )
        assert cost >= 0.0
        assert math.isfinite(cost)

    @settings(max_examples=100, deadline=None)
    @given(
        parent_max_tokens=st.integers(min_value=100, max_value=20_000),
        child_max_tokens=st.integers(min_value=100, max_value=50_000),
        parent_max_cost=st.floats(min_value=0.001, max_value=2.0, allow_nan=False),
        child_max_cost=st.floats(min_value=0.001, max_value=5.0, allow_nan=False),
        est_in=st.integers(min_value=0, max_value=30_000),
        est_out=st.integers(min_value=0, max_value=10_000),
        model_id=st.sampled_from(_ALL_MODEL_CHOICES),
    )
    def test_hierarchical_preflight_never_widens_parent(
        self,
        parent_max_tokens: int,
        child_max_tokens: int,
        parent_max_cost: float,
        child_max_cost: float,
        est_in: int,
        est_out: int,
        model_id: str | None,
    ) -> None:
        parent = BudgetTracker(max_tokens=parent_max_tokens, max_cost_usd=parent_max_cost)
        child = BudgetTracker(
            max_tokens=child_max_tokens,
            max_cost_usd=child_max_cost,
            parent=parent,
        )

        parent_allowed = True
        try:
            parent.check_preflight(est_in, reserved_output_tokens=est_out, model_id=model_id)
        except BudgetExceededError:
            parent_allowed = False

        child_allowed = True
        try:
            child.check_preflight(est_in, reserved_output_tokens=est_out, model_id=model_id)
        except BudgetExceededError:
            child_allowed = False

        if not parent_allowed:
            assert not child_allowed, "Child check_preflight succeeded when parent rejected!"
