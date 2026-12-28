"""RegressionGate — pass/fail and 3D differential gating for eval reports."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from arcana.contracts.eval import EvalReport, GateConfig, RegressionResult
from arcana.eval._gate_checks import (
    _BROAD_EXCEPTIONS as _BROAD_EXCEPTIONS,
)
from arcana.eval._gate_checks import (
    _ERROR_MARKER_TOKENS as _ERROR_MARKER_TOKENS,
)
from arcana.eval._gate_checks import (
    _FIDELITY_RANK as _FIDELITY_RANK,
)
from arcana.eval._gate_checks import (
    _SUCCESS_FLAG_NAMES as _SUCCESS_FLAG_NAMES,
)
from arcana.eval._gate_checks import (
    _TOKEN_RE as _TOKEN_RE,
)
from arcana.eval._gate_checks import (
    PostConditionCheck as PostConditionCheck,
)
from arcana.eval._gate_checks import (
    _compute_ratio as _compute_ratio,
)
from arcana.eval._gate_checks import (
    _extract_avg_cost as _extract_avg_cost,
)
from arcana.eval._gate_checks import (
    _extract_avg_steps as _extract_avg_steps,
)
from arcana.eval._gate_checks import (
    _extract_avg_tokens as _extract_avg_tokens,
)
from arcana.eval._gate_checks import (
    _extract_trace_policy_violations as _extract_trace_policy_violations,
)
from arcana.eval._gate_checks import (
    _fidelity_worse as _fidelity_worse,
)
from arcana.eval._gate_checks import (
    _has_error_token as _has_error_token,
)
from arcana.eval._gate_checks import (
    _identifier_tokens as _identifier_tokens,
)
from arcana.eval._gate_checks import (
    _is_broad_exception_type as _is_broad_exception_type,
)
from arcana.eval._gate_checks import (
    _is_empty_or_false_constant as _is_empty_or_false_constant,
)
from arcana.eval._gate_checks import (
    _is_error_marker_expr as _is_error_marker_expr,
)
from arcana.eval._gate_checks import (
    _is_print_call as _is_print_call,
)
from arcana.eval._gate_checks import (
    _is_silent_handler_stmt as _is_silent_handler_stmt,
)
from arcana.eval._gate_checks import (
    _references_name as _references_name,
)
from arcana.eval._gate_checks import (
    _validate_non_negative as _validate_non_negative,
)
from arcana.eval._gate_checks import (
    _validate_positive as _validate_positive,
)
from arcana.eval._gate_checks import (
    check_golden_replay,
    check_trace_signals,
    evaluate_efficiency_dimension,
    evaluate_outcome_dimension,
    evaluate_policy_dimension,
)
from arcana.eval._gate_checks import (
    detect_silent_exception_swallowing as detect_silent_exception_swallowing,
)

if TYPE_CHECKING:
    from arcana.eval.metrics import EvalMetrics

logger = logging.getLogger(__name__)

__all__ = [
    "DifferentialGateConfig",
    "DifferentialGateResult",
    "DifferentialMetrics",
    "PostConditionCheck",
    "RegressionGate",
    "detect_silent_exception_swallowing",
]


class DifferentialGateConfig(GateConfig, frozen=True):
    """3D differential gate configuration extending :class:`GateConfig` (v1.4.1).

    Gates candidate eval reports along three orthogonal dimensions so that
    improving headline pass rate cannot mask broken post-conditions, silent
    policy violations, or SkillBloat-style token/step amplification:

    - **Dimension 1 — Outcome & Post-Condition Fidelity**: pass-rate /
      regression checks plus ``max_post_condition_failures``.
    - **Dimension 2 — Zero Silent Policy/Permission Violations**:
      ``max_policy_violations`` (default ``0``) across explicit policy metrics
      and (optionally) trace boundary signals.
    - **Dimension 3 — Cost / Token / Step Amplification Ratio**:
      candidate-vs-baseline ratio ceilings (``max_token_amplification``,
      ``max_step_amplification``, ``max_cost_amplification``).
    """

    # Dimension 1 — Outcome & Post-Condition Fidelity
    max_post_condition_failures: int | None = Field(default=0, ge=0)

    # Dimension 2 — Zero Silent Policy/Permission Violations
    max_policy_violations: int | None = Field(default=0, ge=0)
    include_trace_policy_signals: bool = True

    # Dimension 3 — Cost / Token / Step Amplification Ratio (candidate / baseline)
    max_token_amplification: float | None = Field(default=None, gt=0.0)
    max_step_amplification: float | None = Field(default=None, gt=0.0)
    max_cost_amplification: float | None = Field(default=None, gt=0.0)


class DifferentialMetrics(BaseModel):
    """Optional sidecar 3D metrics supplied alongside an :class:`EvalReport`."""

    post_condition_failures: int = Field(default=0, ge=0)
    policy_violations: int = Field(default=0, ge=0)
    silent_policy_violations: int = Field(default=0, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    total_steps: int | None = Field(default=None, ge=0)
    total_cost_usd: float | None = Field(default=None, ge=0.0)


class DifferentialGateResult(RegressionResult):
    """3D differential gate verdict extending :class:`RegressionResult`.

    Preserves 100% compatibility with :class:`RegressionResult` (all hard
    failures across all three dimensions are mirrored into ``gate_violations``
    so ``passed == (len(gate_violations) == 0)`` always holds).
    """

    # Dimension 1 — Outcome & Post-Condition Fidelity
    outcome_passed: bool = True
    post_condition_failures: int = 0
    outcome_violations: list[str] = Field(default_factory=list)

    # Dimension 2 — Zero Silent Policy/Permission Violations
    policy_passed: bool = True
    policy_violations: int = 0
    policy_violation_details: list[str] = Field(default_factory=list)

    # Dimension 3 — Cost / Token / Step Amplification Ratio
    efficiency_passed: bool = True
    token_amplification_ratio: float | None = None
    step_amplification_ratio: float | None = None
    cost_amplification_ratio: float | None = None
    amplification_violations: list[str] = Field(default_factory=list)


class RegressionGate:
    """
    Gate that checks eval reports against thresholds.

    Supports:
    - Absolute checks: pass rate, avg cost, avg tokens
    - Relative checks: regression percentage vs baseline
    - 3D differential checks (v1.4.1, opt-in via :class:`DifferentialGateConfig`
      or explicit 3D arguments / ``check_3d`` / ``compare_3d``):
      1. Outcome & Post-Condition Fidelity
      2. Zero Silent Policy/Permission Violations
      3. Cost / Token / Step Amplification Ratio
    """

    def __init__(
        self,
        config: GateConfig,
        *,
        post_condition_checks: Sequence[PostConditionCheck] | None = None,
    ) -> None:
        self._config = config
        self._post_condition_checks: tuple[PostConditionCheck, ...] = tuple(
            post_condition_checks or ()
        )

    def _is_differential_enabled(
        self,
        *,
        post_condition_failures: int | None = None,
        post_condition_checks: Sequence[PostConditionCheck] | None = None,
        policy_violations: int | None = None,
        silent_policy_violations: int | None = None,
        candidate_metrics: DifferentialMetrics | EvalMetrics | None = None,
        baseline_metrics: DifferentialMetrics | EvalMetrics | None = None,
        max_post_condition_failures: int | None = None,
        max_policy_violations: int | None = None,
        max_token_amplification: float | None = None,
        max_step_amplification: float | None = None,
        max_cost_amplification: float | None = None,
    ) -> bool:
        return (
            isinstance(self._config, DifferentialGateConfig)
            or bool(self._post_condition_checks)
            or bool(post_condition_checks)
            or post_condition_failures is not None
            or policy_violations is not None
            or silent_policy_violations is not None
            or candidate_metrics is not None
            or baseline_metrics is not None
            or max_post_condition_failures is not None
            or max_policy_violations is not None
            or max_token_amplification is not None
            or max_step_amplification is not None
            or max_cost_amplification is not None
        )

    def check(
        self,
        report: EvalReport,
        *,
        post_condition_failures: int | None = None,
        post_condition_checks: Sequence[PostConditionCheck] | None = None,
        policy_violations: int | None = None,
        silent_policy_violations: int | None = None,
        candidate_metrics: DifferentialMetrics | EvalMetrics | None = None,
        max_post_condition_failures: int | None = None,
        max_policy_violations: int | None = None,
    ) -> RegressionResult:
        """
        Check a report against absolute thresholds (and 3D checks if opted in).

        Args:
            report: The evaluation report to check.
            post_condition_failures: Optional count of post-condition assertion failures.
            post_condition_checks: Optional post-condition verification hooks.
            policy_violations: Optional count of policy/permission violations.
            silent_policy_violations: Optional alias/additive count of silent policy violations.
            candidate_metrics: Optional sidecar metrics carrying 3D fields.
            max_post_condition_failures: Optional override for Dimension 1 failure ceiling.
            max_policy_violations: Optional override for Dimension 2 violation ceiling.

        Returns:
            RegressionResult (or DifferentialGateResult when 3D checks are active).
        """
        if self._is_differential_enabled(
            post_condition_failures=post_condition_failures,
            post_condition_checks=post_condition_checks,
            policy_violations=policy_violations,
            silent_policy_violations=silent_policy_violations,
            candidate_metrics=candidate_metrics,
            max_post_condition_failures=max_post_condition_failures,
            max_policy_violations=max_policy_violations,
        ):
            return self.check_3d(
                report,
                post_condition_failures=post_condition_failures,
                post_condition_checks=post_condition_checks,
                policy_violations=policy_violations,
                silent_policy_violations=silent_policy_violations,
                candidate_metrics=candidate_metrics,
                max_post_condition_failures=max_post_condition_failures,
                max_policy_violations=max_policy_violations,
            )

        violations: list[str] = []

        if report.pass_rate < self._config.min_pass_rate:
            violations.append(
                f"pass_rate {report.pass_rate:.2%} < {self._config.min_pass_rate:.2%}"
            )

        if self._config.max_avg_cost_usd is not None and report.total > 0:
            avg_cost = report.aggregate_cost_usd / report.total
            if avg_cost > self._config.max_avg_cost_usd:
                violations.append(
                    f"avg_cost ${avg_cost:.4f} > ${self._config.max_avg_cost_usd:.4f}"
                )

        if self._config.max_avg_tokens is not None and report.total > 0:
            avg_tokens = report.aggregate_tokens / report.total
            if avg_tokens > self._config.max_avg_tokens:
                violations.append(
                    f"avg_tokens {avg_tokens:.0f} > {self._config.max_avg_tokens}"
                )

        signal_violations, warnings = self._signal_checks(report)
        golden_violations, golden_warnings = self._golden_checks(report)
        hard = violations + signal_violations + golden_violations
        return RegressionResult(
            passed=len(hard) == 0,
            current_pass_rate=report.pass_rate,
            # Hard signal/golden fails are mirrored into gate_violations so
            # callers reading only that field still see passed=False.
            gate_violations=hard,
            signal_violations=signal_violations,
            golden_violations=golden_violations,
            warnings=warnings + golden_warnings,
        )

    def compare(
        self,
        current: EvalReport,
        baseline: EvalReport,
        *,
        post_condition_failures: int | None = None,
        post_condition_checks: Sequence[PostConditionCheck] | None = None,
        policy_violations: int | None = None,
        silent_policy_violations: int | None = None,
        candidate_metrics: DifferentialMetrics | EvalMetrics | None = None,
        baseline_metrics: DifferentialMetrics | EvalMetrics | None = None,
        max_post_condition_failures: int | None = None,
        max_policy_violations: int | None = None,
        max_token_amplification: float | None = None,
        max_step_amplification: float | None = None,
        max_cost_amplification: float | None = None,
    ) -> RegressionResult:
        """
        Compare current report against a baseline for regression (and 3D checks if opted in).

        Args:
            current: Current evaluation report.
            baseline: Baseline evaluation report.
            post_condition_failures: Optional count of post-condition assertion failures.
            post_condition_checks: Optional post-condition verification hooks.
            policy_violations: Optional count of policy/permission violations.
            silent_policy_violations: Optional alias/additive count of silent policy violations.
            candidate_metrics: Optional sidecar metrics for the candidate run.
            baseline_metrics: Optional sidecar metrics for the baseline run.
            max_post_condition_failures: Optional override for Dimension 1 failure ceiling.
            max_policy_violations: Optional override for Dimension 2 violation ceiling.
            max_token_amplification: Optional max candidate/baseline token ratio.
            max_step_amplification: Optional max candidate/baseline step ratio.
            max_cost_amplification: Optional max candidate/baseline cost ratio.

        Returns:
            RegressionResult (or DifferentialGateResult when 3D checks are active).
        """
        if self._is_differential_enabled(
            post_condition_failures=post_condition_failures,
            post_condition_checks=post_condition_checks,
            policy_violations=policy_violations,
            silent_policy_violations=silent_policy_violations,
            candidate_metrics=candidate_metrics,
            baseline_metrics=baseline_metrics,
            max_post_condition_failures=max_post_condition_failures,
            max_policy_violations=max_policy_violations,
            max_token_amplification=max_token_amplification,
            max_step_amplification=max_step_amplification,
            max_cost_amplification=max_cost_amplification,
        ):
            return self.compare_3d(
                current,
                baseline,
                post_condition_failures=post_condition_failures,
                post_condition_checks=post_condition_checks,
                policy_violations=policy_violations,
                silent_policy_violations=silent_policy_violations,
                candidate_metrics=candidate_metrics,
                baseline_metrics=baseline_metrics,
                max_post_condition_failures=max_post_condition_failures,
                max_policy_violations=max_policy_violations,
                max_token_amplification=max_token_amplification,
                max_step_amplification=max_step_amplification,
                max_cost_amplification=max_cost_amplification,
            )

        violations: list[str] = []
        regression_pct: float | None = None

        if baseline.pass_rate > 0:
            regression_pct = (
                (baseline.pass_rate - current.pass_rate) / baseline.pass_rate
            )
            if regression_pct > self._config.max_regression_pct:
                violations.append(
                    f"regression {regression_pct:.2%} > {self._config.max_regression_pct:.2%}"
                )

        # Also apply absolute checks
        if current.pass_rate < self._config.min_pass_rate:
            violations.append(
                f"pass_rate {current.pass_rate:.2%} < {self._config.min_pass_rate:.2%}"
            )

        signal_violations, warnings = self._signal_checks(current, baseline)
        golden_violations, golden_warnings = self._golden_checks(current)
        hard = violations + signal_violations + golden_violations
        return RegressionResult(
            passed=len(hard) == 0,
            current_pass_rate=current.pass_rate,
            baseline_pass_rate=baseline.pass_rate,
            regression_pct=regression_pct,
            gate_violations=hard,
            signal_violations=signal_violations,
            golden_violations=golden_violations,
            warnings=warnings + golden_warnings,
        )

    def check_3d(
        self,
        report: EvalReport,
        *,
        post_condition_failures: int | None = None,
        post_condition_checks: Sequence[PostConditionCheck] | None = None,
        policy_violations: int | None = None,
        silent_policy_violations: int | None = None,
        candidate_metrics: DifferentialMetrics | EvalMetrics | None = None,
        max_post_condition_failures: int | None = None,
        max_policy_violations: int | None = None,
    ) -> DifferentialGateResult:
        """Run a single-report 3D differential gate evaluation."""
        return self._evaluate_3d(
            current=report,
            baseline=None,
            post_condition_failures=post_condition_failures,
            post_condition_checks=post_condition_checks,
            policy_violations=policy_violations,
            silent_policy_violations=silent_policy_violations,
            candidate_metrics=candidate_metrics,
            baseline_metrics=None,
            max_post_condition_failures=max_post_condition_failures,
            max_policy_violations=max_policy_violations,
            max_token_amplification=None,
            max_step_amplification=None,
            max_cost_amplification=None,
        )

    def compare_3d(
        self,
        current: EvalReport,
        baseline: EvalReport,
        *,
        post_condition_failures: int | None = None,
        post_condition_checks: Sequence[PostConditionCheck] | None = None,
        policy_violations: int | None = None,
        silent_policy_violations: int | None = None,
        candidate_metrics: DifferentialMetrics | EvalMetrics | None = None,
        baseline_metrics: DifferentialMetrics | EvalMetrics | None = None,
        max_post_condition_failures: int | None = None,
        max_policy_violations: int | None = None,
        max_token_amplification: float | None = None,
        max_step_amplification: float | None = None,
        max_cost_amplification: float | None = None,
    ) -> DifferentialGateResult:
        """Run a baseline-relative 3D differential gate evaluation."""
        return self._evaluate_3d(
            current=current,
            baseline=baseline,
            post_condition_failures=post_condition_failures,
            post_condition_checks=post_condition_checks,
            policy_violations=policy_violations,
            silent_policy_violations=silent_policy_violations,
            candidate_metrics=candidate_metrics,
            baseline_metrics=baseline_metrics,
            max_post_condition_failures=max_post_condition_failures,
            max_policy_violations=max_policy_violations,
            max_token_amplification=max_token_amplification,
            max_step_amplification=max_step_amplification,
            max_cost_amplification=max_cost_amplification,
        )

    def _evaluate_3d(
        self,
        *,
        current: EvalReport,
        baseline: EvalReport | None,
        post_condition_failures: int | None,
        post_condition_checks: Sequence[PostConditionCheck] | None,
        policy_violations: int | None,
        silent_policy_violations: int | None,
        candidate_metrics: DifferentialMetrics | EvalMetrics | None,
        baseline_metrics: DifferentialMetrics | EvalMetrics | None,
        max_post_condition_failures: int | None,
        max_policy_violations: int | None,
        max_token_amplification: float | None,
        max_step_amplification: float | None,
        max_cost_amplification: float | None,
    ) -> DifferentialGateResult:
        _validate_non_negative("post_condition_failures", post_condition_failures)
        _validate_non_negative("policy_violations", policy_violations)
        _validate_non_negative("silent_policy_violations", silent_policy_violations)
        _validate_non_negative("max_post_condition_failures", max_post_condition_failures)
        _validate_non_negative("max_policy_violations", max_policy_violations)
        _validate_positive("max_token_amplification", max_token_amplification)
        _validate_positive("max_step_amplification", max_step_amplification)
        _validate_positive("max_cost_amplification", max_cost_amplification)

        diff_cfg = (
            self._config
            if isinstance(self._config, DifferentialGateConfig)
            else None
        )

        # Dimension 1 — Outcome & Post-Condition Fidelity
        all_hooks: list[PostConditionCheck] = list(self._post_condition_checks)
        if post_condition_checks:
            all_hooks.extend(post_condition_checks)
        outcome = evaluate_outcome_dimension(
            config=self._config,
            current=current,
            baseline=baseline,
            hooks=all_hooks,
            post_condition_failures=post_condition_failures,
            candidate_metrics=candidate_metrics,
            max_post_condition_failures=max_post_condition_failures,
            config_max_post_condition_failures=(
                diff_cfg.max_post_condition_failures if diff_cfg is not None else None
            ),
            is_differential_config=diff_cfg is not None,
        )
        golden_violations, golden_warnings = self._golden_checks(current)

        # Dimension 2 — Zero Silent Policy/Permission Violations
        policy = evaluate_policy_dimension(
            current=current,
            policy_violations=policy_violations,
            silent_policy_violations=silent_policy_violations,
            candidate_metrics=candidate_metrics,
            max_policy_violations=max_policy_violations,
            config_max_policy_violations=(
                diff_cfg.max_policy_violations if diff_cfg is not None else None
            ),
            include_trace_policy_signals=(
                diff_cfg.include_trace_policy_signals if diff_cfg is not None else False
            ),
            is_differential_config=diff_cfg is not None,
        )
        signal_violations, signal_warnings = self._signal_checks(current, baseline)

        # Dimension 3 — Cost / Token / Step Amplification Ratio & Efficiency
        efficiency = evaluate_efficiency_dimension(
            config=self._config,
            current=current,
            baseline=baseline,
            candidate_metrics=candidate_metrics,
            baseline_metrics=baseline_metrics,
            max_token_amplification=(
                max_token_amplification
                if max_token_amplification is not None
                else (diff_cfg.max_token_amplification if diff_cfg is not None else None)
            ),
            max_step_amplification=(
                max_step_amplification
                if max_step_amplification is not None
                else (diff_cfg.max_step_amplification if diff_cfg is not None else None)
            ),
            max_cost_amplification=(
                max_cost_amplification
                if max_cost_amplification is not None
                else (diff_cfg.max_cost_amplification if diff_cfg is not None else None)
            ),
        )

        warnings = (
            outcome.warnings + golden_warnings + signal_warnings + efficiency.warnings
        )
        outcome_passed = len(outcome.violations) == 0 and len(golden_violations) == 0
        policy_passed = (
            len(policy.violation_details) == 0 and len(signal_violations) == 0
        )
        efficiency_passed = len(efficiency.violations) == 0

        hard = (
            outcome.violations
            + policy.violation_details
            + efficiency.violations
            + signal_violations
            + golden_violations
        )
        return DifferentialGateResult(
            passed=len(hard) == 0,
            current_pass_rate=current.pass_rate,
            baseline_pass_rate=baseline.pass_rate if baseline is not None else None,
            regression_pct=outcome.regression_pct,
            gate_violations=hard,
            signal_violations=signal_violations,
            golden_violations=golden_violations,
            warnings=warnings,
            outcome_passed=outcome_passed,
            post_condition_failures=outcome.total_post_condition_failures,
            outcome_violations=outcome.violations,
            policy_passed=policy_passed,
            policy_violations=policy.total_policy_violations,
            policy_violation_details=policy.violation_details,
            efficiency_passed=efficiency_passed,
            token_amplification_ratio=efficiency.token_ratio,
            step_amplification_ratio=efficiency.step_ratio,
            cost_amplification_ratio=efficiency.cost_ratio,
            amplification_violations=efficiency.violations,
        )

    def _golden_checks(self, report: EvalReport) -> tuple[list[str], list[str]]:
        """Golden-replay gate (finding F5). ``strict`` hard-fails on any golden
        regression; ``warn`` only warns; ``off`` (default) ignores."""
        return check_golden_replay(self._config, report)

    def _signal_checks(
        self,
        report: EvalReport,
        baseline: EvalReport | None = None,
    ) -> tuple[list[str], list[str]]:
        """Trace-signal gates (finding F5).

        Returns ``(hard_violations, warnings)``. Hard fails happen only on
        explicit opt-in config (so a default GateConfig never gates on
        signals); everything else is a warning. This keeps the gate evidence,
        not a hidden supervisor (Principle 7 Corollary).
        """
        return check_trace_signals(self._config, report, baseline)
