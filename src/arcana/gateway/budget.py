"""Budget tracking for LLM usage."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from arcana.contracts.llm import Budget, TokenUsage
from arcana.contracts.trace import BudgetSnapshot
from arcana.gateway.base import BudgetExceededError
from arcana.utils.models import estimate_preflight_cost


@dataclass
class BudgetTracker:
    """
    Tracks token usage, cost, time, and iterations against budget limits.

    Thread-safe budget tracking with real-time limit enforcement.
    """

    # Limits
    max_tokens: int | None = None
    max_cost_usd: float | None = None
    max_time_ms: int | None = None
    max_iterations: int | None = None

    # Consumed
    tokens_used: int = field(default=0)
    cost_usd: float = field(default=0.0)
    start_time_ms: int = field(default_factory=lambda: int(time.time() * 1000))
    iterations_used: int = field(default=0)
    has_estimated_fallback_cost: bool = field(default=False)

    # Optional parent tracker for hierarchical enforcement (e.g., AgentPool
    # shared cap governing per-agent sub-budgets so an agent cannot exceed the
    # pool cap even with a larger per-agent budget).
    parent: BudgetTracker | None = field(default=None, repr=False, compare=False)

    # Thread safety
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    @classmethod
    def from_budget(cls, budget: Budget | None) -> BudgetTracker:
        """Create a tracker from a Budget object."""
        if budget is None:
            return cls()

        return cls(
            max_tokens=budget.max_tokens,
            max_cost_usd=budget.max_cost_usd,
            max_time_ms=budget.max_time_ms,
            max_iterations=budget.max_iterations,
        )

    @property
    def elapsed_ms(self) -> int:
        """Get elapsed time in milliseconds."""
        return int(time.time() * 1000) - self.start_time_ms

    @staticmethod
    def _min_optional_int(a: int | None, b: int | None) -> int | None:
        if a is None:
            return b
        if b is None:
            return a
        return min(a, b)

    @staticmethod
    def _min_optional_float(a: float | None, b: float | None) -> float | None:
        if a is None:
            return b
        if b is None:
            return a
        return min(a, b)

    @property
    def tokens_remaining(self) -> int | None:
        """Get remaining token budget (bounded by parent if linked)."""
        own = None if self.max_tokens is None else max(0, self.max_tokens - self.tokens_used)
        if self.parent is None:
            return own
        return self._min_optional_int(own, self.parent.tokens_remaining)

    @property
    def cost_remaining(self) -> float | None:
        """Get remaining cost budget (bounded by parent if linked)."""
        own = None if self.max_cost_usd is None else max(0.0, self.max_cost_usd - self.cost_usd)
        if self.parent is None:
            return own
        return self._min_optional_float(own, self.parent.cost_remaining)

    @property
    def time_remaining_ms(self) -> int | None:
        """Get remaining time budget in milliseconds (bounded by parent if linked)."""
        own = None if self.max_time_ms is None else max(0, self.max_time_ms - self.elapsed_ms)
        if self.parent is None:
            return own
        return self._min_optional_int(own, self.parent.time_remaining_ms)

    @property
    def iterations_remaining(self) -> int | None:
        """Get remaining iteration budget (bounded by parent if linked)."""
        own = (
            None
            if self.max_iterations is None
            else max(0, self.max_iterations - self.iterations_used)
        )
        if self.parent is None:
            return own
        return self._min_optional_int(own, self.parent.iterations_remaining)

    def check_budget(self) -> None:
        """
        Check if any budget limit has been exceeded.

        Raises:
            BudgetExceededError: If a budget limit is exceeded
        """
        with self._lock:
            if self.max_tokens and self.tokens_used > self.max_tokens:
                raise BudgetExceededError(
                    f"Token budget exceeded: used {self.tokens_used:,} / limit {self.max_tokens:,} tokens. "
                    f"Increase budget with Budget(max_tokens={self.max_tokens * 2:,}) or reduce max_turns.",
                    budget_type="tokens",
                )

            if self.max_cost_usd and self.cost_usd > self.max_cost_usd:
                raise BudgetExceededError(
                    f"Cost budget exceeded: spent ${self.cost_usd:.4f} / limit ${self.max_cost_usd:.4f}. "
                    f"Increase budget with Budget(max_cost_usd={self.max_cost_usd * 2:.2f}) or reduce max_turns.",
                    budget_type="cost",
                )

            if self.max_time_ms and self.elapsed_ms > self.max_time_ms:
                raise BudgetExceededError(
                    f"Time budget exceeded: elapsed {self.elapsed_ms:,}ms / limit {self.max_time_ms:,}ms. "
                    f"Increase budget with Budget(max_time_ms={self.max_time_ms * 2:,}) or simplify the task.",
                    budget_type="time",
                )

            if self.max_iterations and self.iterations_used >= self.max_iterations:
                raise BudgetExceededError(
                    f"Iteration budget exceeded: used {self.iterations_used:,} / limit {self.max_iterations:,} iterations. "
                    f"Increase budget with Budget(max_iterations={self.max_iterations * 2:,}) or reduce task complexity.",
                    budget_type="iterations",
                )
        if self.parent is not None:
            self.parent.check_budget()

    def check_cost_budget(self) -> None:
        """Check only cost limits on this tracker and any linked parent."""
        with self._lock:
            if self.max_cost_usd is not None and self.cost_usd > self.max_cost_usd:
                raise BudgetExceededError(
                    f"Cost budget exceeded: spent ${self.cost_usd:.5f} / "
                    f"limit ${self.max_cost_usd:.5f}.",
                    budget_type="cost",
                )
        if self.parent is not None:
            self.parent.check_cost_budget()

    def check_preflight(
        self,
        estimated_input_tokens: int,
        *,
        reserved_output_tokens: int = 0,
        model_id: str | None = None,
    ) -> None:
        """Fail fast before dispatching an LLM call if projected usage exceeds budget.

        Checks token, cost, and time ceilings on this tracker and recursively on
        any linked parent tracker so a single large request cannot blow past the
        configured cap.

        Raises:
            BudgetExceededError: If projected tokens, projected cost, or elapsed
                time exceeds the configured limit.
        """
        projected_tokens = max(0, estimated_input_tokens) + max(0, reserved_output_tokens)
        projected_cost, _ = estimate_preflight_cost(
            estimated_input_tokens=estimated_input_tokens,
            reserved_output_tokens=reserved_output_tokens,
            model_id=model_id,
        )

        with self._lock:
            if (
                self.max_tokens is not None
                and (self.tokens_used + projected_tokens) > self.max_tokens
            ):
                raise BudgetExceededError(
                    f"Pre-flight token budget exceeded: used {self.tokens_used:,} + "
                    f"projected {projected_tokens:,} = {self.tokens_used + projected_tokens:,} "
                    f"> limit {self.max_tokens:,} tokens.",
                    budget_type="tokens",
                )

            if (
                self.max_cost_usd is not None
                and (self.cost_usd + projected_cost) > self.max_cost_usd
            ):
                raise BudgetExceededError(
                    f"Pre-flight cost budget exceeded: spent ${self.cost_usd:.4f} + "
                    f"projected ${projected_cost:.4f} = ${self.cost_usd + projected_cost:.4f} "
                    f"> limit ${self.max_cost_usd:.4f}.",
                    budget_type="cost",
                )

            if self.max_time_ms is not None and self.elapsed_ms > self.max_time_ms:
                raise BudgetExceededError(
                    f"Pre-flight time budget exceeded: elapsed {self.elapsed_ms:,}ms "
                    f"> limit {self.max_time_ms:,}ms.",
                    budget_type="time",
                )

        if self.parent is not None:
            self.parent.check_preflight(
                estimated_input_tokens,
                reserved_output_tokens=reserved_output_tokens,
                model_id=model_id,
            )

    def consume_iteration(self) -> None:
        """
        Consume one iteration from the budget. Thread-safe.

        Call at the start of each agent turn to track iteration usage
        across all agents sharing this budget. Propagates to parent tracker.
        """
        with self._lock:
            self.iterations_used += 1
        if self.parent is not None:
            self.parent.consume_iteration()

    def _record_resolved_usage(
        self,
        *,
        tokens: int,
        resolved_cost: float,
        used_fallback: bool,
    ) -> None:
        """Atomically record pre-resolved usage/cost and propagate up the parent chain."""
        with self._lock:
            self.tokens_used += tokens
            self.cost_usd += resolved_cost
            if used_fallback:
                self.has_estimated_fallback_cost = True
        if self.parent is not None:
            self.parent._record_resolved_usage(
                tokens=tokens,
                resolved_cost=resolved_cost,
                used_fallback=used_fallback,
            )

    def add_usage(
        self,
        usage: TokenUsage,
        cost: float | None = None,
        *,
        model_id: str | None = None,
    ) -> None:
        """
        Add token usage and optionally cost. Propagates to parent tracker.

        Args:
            usage: Token usage from LLM response
            cost: Optional explicit cost (takes precedence when provided)
            model_id: Optional model identifier used for model- and cache-aware
                cost estimation when ``cost`` is not explicitly provided
        """
        used_fallback = False
        if cost is not None:
            resolved_cost = cost
        elif model_id:
            resolved_cost, is_model_priced = usage.cost_breakdown(model_id)
            used_fallback = not is_model_priced
        else:
            resolved_cost = usage.cost_estimate
            used_fallback = True

        self._record_resolved_usage(
            tokens=usage.total_tokens,
            resolved_cost=resolved_cost,
            used_fallback=used_fallback,
        )

    def can_afford(
        self,
        estimated_tokens: int,
        estimated_cost: float = 0.0,
        iterations: int = 0,
    ) -> bool:
        """
        Check if the budget (and any parent budget) can afford an estimated call.

        Args:
            estimated_tokens: Estimated tokens for the next call
            estimated_cost: Estimated cost in USD for the next call
            iterations: Estimated iterations for the next call

        Returns:
            True if affordable across this tracker and all parents, False otherwise
        """
        if self.max_tokens and (self.tokens_used + estimated_tokens) > self.max_tokens:
            return False
        if self.max_cost_usd and (self.cost_usd + estimated_cost) > self.max_cost_usd:
            return False
        if self.max_iterations and (self.iterations_used + iterations) > self.max_iterations:
            return False
        if self.parent is not None:
            return self.parent.can_afford(
                estimated_tokens,
                estimated_cost=estimated_cost,
                iterations=iterations,
            )
        return True

    def to_snapshot(self) -> BudgetSnapshot:
        """Create a snapshot of current budget state."""
        return BudgetSnapshot(
            max_tokens=self.max_tokens,
            max_cost_usd=self.max_cost_usd,
            max_time_ms=self.max_time_ms,
            max_iterations=self.max_iterations,
            tokens_used=self.tokens_used,
            cost_usd=self.cost_usd,
            time_ms=self.elapsed_ms,
            iterations_used=self.iterations_used,
        )

    def reset(self) -> None:
        """Reset usage counters."""
        with self._lock:
            self.tokens_used = 0
            self.cost_usd = 0.0
            self.start_time_ms = int(time.time() * 1000)
            self.iterations_used = 0
            self.has_estimated_fallback_cost = False
