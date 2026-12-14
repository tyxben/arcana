"""RegressionGate — pass/fail and 3D differential gating for eval reports."""

from __future__ import annotations

import ast
import logging
import re
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, TypeAlias

from pydantic import BaseModel, Field

from arcana.contracts.eval import EvalReport, GateConfig, RegressionResult

if TYPE_CHECKING:
    from arcana.eval.metrics import EvalMetrics

logger = logging.getLogger(__name__)

# None (no context decision) and L0 (kept verbatim) both mean "no loss".
_FIDELITY_RANK = {"L0": 0, "L1": 1, "L2": 2, "L3": 3}

# Post-condition verification hook signature:
# - True / None / ""  -> passed
# - False             -> failed (1 failure, named after the hook)
# - str (non-empty)   -> failed with the returned message
# - (bool, str)       -> passed if bool is True, else failed with detail str
# - raises Exception  -> failed with the exception type and message
PostConditionCheck: TypeAlias = Callable[
    [EvalReport],
    bool | tuple[bool, str] | str | None,
]

_BROAD_EXCEPTIONS = frozenset({"Exception", "BaseException"})
_ERROR_MARKER_TOKENS = frozenset(
    {
        "error",
        "errors",
        "err",
        "fail",
        "failed",
        "failure",
        "exception",
        "invalid",
        "rejected",
        "denied",
        "fault",
    }
)
_SUCCESS_FLAG_NAMES = frozenset({"passed", "success", "ok", "valid"})
_TOKEN_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+")


def _fidelity_worse(current: str | None, threshold: str) -> bool:
    """True if ``current`` fidelity is worse than the allowed ``threshold``."""
    cur = _FIDELITY_RANK.get(current or "L0", 0)
    thr = _FIDELITY_RANK.get(threshold, 0)
    return cur > thr


def _identifier_tokens(name: str) -> set[str]:
    """Split snake_case / CamelCase identifier into lowercase word tokens."""
    return {tok.lower() for tok in _TOKEN_RE.findall(name)}


def _has_error_token(name: str) -> bool:
    """Return True if identifier contains a recognized error/failure token."""
    return bool(_identifier_tokens(name) & _ERROR_MARKER_TOKENS)


def _is_broad_exception_type(node: ast.expr | None) -> bool:
    """Return True for bare ``except:`` or catches containing Exception/BaseException."""
    if node is None:
        return True
    if isinstance(node, ast.Name):
        return node.id in _BROAD_EXCEPTIONS
    if isinstance(node, ast.Attribute):
        return node.attr in _BROAD_EXCEPTIONS
    if isinstance(node, ast.Tuple):
        return any(_is_broad_exception_type(elt) for elt in node.elts)
    return False


def _is_print_call(node: ast.expr) -> bool:
    """Return True if ``node`` is a ``print(...)`` / ``builtins.print(...)`` call."""
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Name) and func.id == "print":
        return True
    if (
        isinstance(func, ast.Attribute)
        and func.attr == "print"
        and isinstance(func.value, ast.Name)
        and func.value.id == "builtins"
    ):
        return True
    return False


def _references_name(node: ast.AST, target: str | None) -> bool:
    """Return True if ``node`` references local variable ``target``."""
    if target is None:
        return False
    return any(isinstance(n, ast.Name) and n.id == target for n in ast.walk(node))


def _is_empty_or_false_constant(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value in (None, False, "")


def _is_error_marker_expr(expr: ast.expr, exc_name: str | None) -> bool:
    """Return True if a ``return`` expression clearly signals an error/failure."""
    if _references_name(expr, exc_name):
        return True

    if isinstance(expr, ast.Call):
        func = expr.func
        callee_name = (
            func.id
            if isinstance(func, ast.Name)
            else func.attr
            if isinstance(func, ast.Attribute)
            else ""
        )
        if callee_name and _has_error_token(callee_name):
            return True

        for kw in expr.keywords:
            if kw.arg is None:
                continue
            if (
                kw.arg in _SUCCESS_FLAG_NAMES
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is False
            ):
                return True
            if _has_error_token(kw.arg) and not _is_empty_or_false_constant(kw.value):
                return True
            if (
                kw.arg == "status"
                and isinstance(kw.value, ast.Constant)
                and isinstance(kw.value.value, str)
                and _has_error_token(kw.value.value)
            ):
                return True
        return False

    if isinstance(expr, ast.Dict):
        for key, val in zip(expr.keys, expr.values, strict=True):
            if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
                continue
            k = key.value
            if (
                k in _SUCCESS_FLAG_NAMES
                and isinstance(val, ast.Constant)
                and val.value is False
            ):
                return True
            if _has_error_token(k) and not _is_empty_or_false_constant(val):
                return True
            if (
                k == "status"
                and isinstance(val, ast.Constant)
                and isinstance(val.value, str)
                and _has_error_token(val.value)
            ):
                return True
        return False

    if isinstance(expr, ast.Name):
        return _has_error_token(expr.id)

    if isinstance(expr, ast.Attribute):
        return _has_error_token(expr.attr)

    if isinstance(expr, ast.Tuple):
        return any(_is_error_marker_expr(elt, exc_name) for elt in expr.elts)

    return False


def _is_silent_handler_stmt(stmt: ast.stmt, exc_name: str | None) -> bool:
    """Return True if ``stmt`` swallows an exception without logging, raising, or marking error."""
    if isinstance(stmt, (ast.Pass, ast.Continue)):
        return True
    if isinstance(stmt, ast.Expr):
        if isinstance(stmt.value, ast.Constant):
            return True
        if _is_print_call(stmt.value):
            return True
        return False
    if isinstance(stmt, ast.Return):
        if stmt.value is None:
            return True
        return not _is_error_marker_expr(stmt.value, exc_name)
    return False


def detect_silent_exception_swallowing(source: str) -> list[int]:
    """Return sorted 1-based line numbers of silent broad ``except`` handlers.

    Flags bare ``except:`` or broad ``except Exception:`` / ``except BaseException:``
    blocks whose body contains ONLY ``pass`` / ``continue`` / ``print(...)`` /
    non-error ``return`` statements without re-raising, logging, or returning an
    error marker.

    Prevents SkillWeaver-style reward hacking in eval and verification harnesses
    where an exception is swallowed so a failing check appears green.

    Args:
        source: Python source code to analyze statically via ``ast``.

    Returns:
        Sorted list of 1-based line numbers for each offending ``except`` clause.
    """
    tree = ast.parse(source)
    flagged: list[int] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        if not _is_broad_exception_type(node.type):
            continue
        if not node.body:
            continue
        if all(_is_silent_handler_stmt(stmt, node.name) for stmt in node.body):
            flagged.append(node.lineno)

    flagged.sort()
    return flagged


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


def _extract_avg_tokens(
    report: EvalReport,
    metrics: DifferentialMetrics | EvalMetrics | None = None,
) -> float | None:
    """Return effective per-case average tokens, or None if unavailable."""
    if metrics is not None:
        if isinstance(metrics, DifferentialMetrics):
            if metrics.total_tokens is not None:
                denom = report.total if report.total > 0 else 1
                return metrics.total_tokens / denom
        else:
            if metrics.tokens_used > 0:
                denom = report.total if report.total > 0 else 1
                return metrics.tokens_used / denom

    if report.aggregate_tokens > 0:
        denom = report.total if report.total > 0 else 1
        return report.aggregate_tokens / denom
    if report.results:
        total = sum(r.tokens_used for r in report.results)
        return total / len(report.results)
    if report.total > 0:
        return 0.0
    return None


def _extract_avg_steps(
    report: EvalReport,
    metrics: DifferentialMetrics | EvalMetrics | None = None,
) -> float | None:
    """Return effective per-case average steps, or None if unavailable."""
    if metrics is not None:
        if isinstance(metrics, DifferentialMetrics):
            if metrics.total_steps is not None:
                denom = report.total if report.total > 0 else 1
                return metrics.total_steps / denom
        else:
            if metrics.steps_to_completion > 0:
                denom = report.total if report.total > 0 else 1
                return metrics.steps_to_completion / denom

    if report.results:
        total = sum(r.steps for r in report.results)
        return total / len(report.results)
    return None


def _extract_avg_cost(
    report: EvalReport,
    metrics: DifferentialMetrics | EvalMetrics | None = None,
) -> float | None:
    """Return effective per-case average USD cost, or None if unavailable."""
    if metrics is not None:
        if isinstance(metrics, DifferentialMetrics):
            if metrics.total_cost_usd is not None:
                denom = report.total if report.total > 0 else 1
                return metrics.total_cost_usd / denom
        else:
            if metrics.cost_usd > 0.0:
                denom = report.total if report.total > 0 else 1
                return metrics.cost_usd / denom

    if report.aggregate_cost_usd > 0.0:
        denom = report.total if report.total > 0 else 1
        return report.aggregate_cost_usd / denom
    if report.results:
        total = sum(r.cost_usd for r in report.results)
        return total / len(report.results)
    if report.total > 0:
        return 0.0
    return None


def _compute_ratio(
    candidate: float | None,
    baseline: float | None,
) -> float | None:
    """Compute candidate / baseline ratio safely (returns None if baseline is 0/missing)."""
    if candidate is None or baseline is None:
        return None
    if baseline > 0.0:
        return candidate / baseline
    if candidate == 0.0:
        return 1.0
    return None


def _extract_trace_policy_violations(report: EvalReport) -> int:
    """Count silent policy/permission violations present in trace signals."""
    sig = report.aggregate_signals
    if sig is not None:
        return sig.permission_denials + sig.guardrail_blocks
    total = 0
    for r in report.results:
        if r.signals is not None:
            total += r.signals.permission_denials + r.signals.guardrail_blocks
    return total


def _validate_non_negative(name: str, value: int | None) -> None:
    if value is not None and value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")


def _validate_positive(name: str, value: float | None) -> None:
    if value is not None and value <= 0.0:
        raise ValueError(f"{name} must be > 0.0, got {value}")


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

        # ------------------------------------------------------------------
        # Dimension 1 — Outcome & Post-Condition Fidelity
        # ------------------------------------------------------------------
        outcome_violations: list[str] = []
        warnings: list[str] = []
        regression_pct: float | None = None

        if baseline is not None and baseline.pass_rate > 0:
            regression_pct = (
                (baseline.pass_rate - current.pass_rate) / baseline.pass_rate
            )
            if regression_pct > self._config.max_regression_pct:
                outcome_violations.append(
                    f"regression {regression_pct:.2%} > {self._config.max_regression_pct:.2%}"
                )

        if current.pass_rate < self._config.min_pass_rate:
            outcome_violations.append(
                f"pass_rate {current.pass_rate:.2%} < {self._config.min_pass_rate:.2%}"
            )

        all_hooks: list[PostConditionCheck] = list(self._post_condition_checks)
        if post_condition_checks:
            all_hooks.extend(post_condition_checks)

        hook_failures: list[str] = []
        for idx, hook in enumerate(all_hooks):
            hook_name = getattr(hook, "__name__", f"post_condition_{idx}")
            try:
                verdict = hook(current)
            except Exception as exc:
                logger.warning("Post-condition check %s raised %s", hook_name, exc)
                hook_failures.append(
                    f"post_condition[{hook_name}] raised {type(exc).__name__}: {exc}"
                )
                continue

            if verdict is True or verdict is None or verdict == "":
                continue
            if verdict is False:
                hook_failures.append(f"post_condition[{hook_name}] failed")
            elif isinstance(verdict, str):
                hook_failures.append(f"post_condition[{hook_name}]: {verdict}")
            else:
                ok, detail = verdict
                if not ok:
                    hook_failures.append(
                        f"post_condition[{hook_name}]: {detail or 'failed'}"
                    )

        metrics_pc_failures = (
            candidate_metrics.post_condition_failures
            if candidate_metrics is not None
            else 0
        )
        explicit_pc_failures = (post_condition_failures or 0) + metrics_pc_failures
        total_pc_failures = explicit_pc_failures + len(hook_failures)

        pc_supplied = (
            post_condition_failures is not None
            or bool(all_hooks)
            or candidate_metrics is not None
            or max_post_condition_failures is not None
            or diff_cfg is not None
        )
        effective_max_pc: int | None
        if max_post_condition_failures is not None:
            effective_max_pc = max_post_condition_failures
        elif diff_cfg is not None:
            effective_max_pc = diff_cfg.max_post_condition_failures
        elif pc_supplied:
            effective_max_pc = 0
        else:
            effective_max_pc = None

        if effective_max_pc is not None and total_pc_failures > effective_max_pc:
            outcome_violations.append(
                f"post_condition_failures {total_pc_failures} > {effective_max_pc}"
            )
            outcome_violations.extend(hook_failures)
        elif hook_failures:
            warnings.extend(hook_failures)

        golden_violations, golden_warnings = self._golden_checks(current)
        warnings.extend(golden_warnings)

        # ------------------------------------------------------------------
        # Dimension 2 — Zero Silent Policy/Permission Violations
        # ------------------------------------------------------------------
        policy_violation_details: list[str] = []

        metrics_policy_violations = 0
        if candidate_metrics is not None:
            metrics_policy_violations += candidate_metrics.policy_violations
            if isinstance(candidate_metrics, DifferentialMetrics):
                metrics_policy_violations += candidate_metrics.silent_policy_violations

        explicit_policy_violations = (
            (policy_violations or 0)
            + (silent_policy_violations or 0)
            + metrics_policy_violations
        )

        include_trace_policy = (
            diff_cfg.include_trace_policy_signals if diff_cfg is not None else False
        )
        trace_policy_violations = (
            _extract_trace_policy_violations(current) if include_trace_policy else 0
        )
        total_policy_violations = explicit_policy_violations + trace_policy_violations

        policy_supplied = (
            policy_violations is not None
            or silent_policy_violations is not None
            or candidate_metrics is not None
            or max_policy_violations is not None
            or diff_cfg is not None
        )
        effective_max_policy: int | None
        if max_policy_violations is not None:
            effective_max_policy = max_policy_violations
        elif diff_cfg is not None:
            effective_max_policy = diff_cfg.max_policy_violations
        elif policy_supplied:
            effective_max_policy = 0
        else:
            effective_max_policy = None

        if (
            effective_max_policy is not None
            and total_policy_violations > effective_max_policy
        ):
            policy_violation_details.append(
                f"policy_violations {total_policy_violations} > {effective_max_policy}"
            )

        signal_violations, signal_warnings = self._signal_checks(current, baseline)
        warnings.extend(signal_warnings)

        # ------------------------------------------------------------------
        # Dimension 3 — Cost / Token / Step Amplification Ratio & Efficiency
        # ------------------------------------------------------------------
        amplification_violations: list[str] = []

        if self._config.max_avg_cost_usd is not None and current.total > 0:
            avg_cost = current.aggregate_cost_usd / current.total
            if avg_cost > self._config.max_avg_cost_usd:
                amplification_violations.append(
                    f"avg_cost ${avg_cost:.4f} > ${self._config.max_avg_cost_usd:.4f}"
                )

        if self._config.max_avg_tokens is not None and current.total > 0:
            avg_tokens = current.aggregate_tokens / current.total
            if avg_tokens > self._config.max_avg_tokens:
                amplification_violations.append(
                    f"avg_tokens {avg_tokens:.0f} > {self._config.max_avg_tokens}"
                )

        effective_max_tok_amp = (
            max_token_amplification
            if max_token_amplification is not None
            else (diff_cfg.max_token_amplification if diff_cfg is not None else None)
        )
        effective_max_step_amp = (
            max_step_amplification
            if max_step_amplification is not None
            else (diff_cfg.max_step_amplification if diff_cfg is not None else None)
        )
        effective_max_cost_amp = (
            max_cost_amplification
            if max_cost_amplification is not None
            else (diff_cfg.max_cost_amplification if diff_cfg is not None else None)
        )

        token_ratio: float | None = None
        step_ratio: float | None = None
        cost_ratio: float | None = None

        if baseline is not None:
            cand_tok = _extract_avg_tokens(current, candidate_metrics)
            base_tok = _extract_avg_tokens(baseline, baseline_metrics)
            token_ratio = _compute_ratio(cand_tok, base_tok)

            cand_steps = _extract_avg_steps(current, candidate_metrics)
            base_steps = _extract_avg_steps(baseline, baseline_metrics)
            step_ratio = _compute_ratio(cand_steps, base_steps)

            cand_cost = _extract_avg_cost(current, candidate_metrics)
            base_cost = _extract_avg_cost(baseline, baseline_metrics)
            cost_ratio = _compute_ratio(cand_cost, base_cost)

            if effective_max_tok_amp is not None:
                if token_ratio is not None and token_ratio > effective_max_tok_amp:
                    amplification_violations.append(
                        f"token_amplification_ratio {token_ratio:.2f}x > "
                        f"{effective_max_tok_amp:.2f}x"
                    )
                elif token_ratio is None and cand_tok is not None and cand_tok > 0:
                    warnings.append(
                        "token_amplification_ratio unavailable (baseline tokens = 0)"
                    )

            if effective_max_step_amp is not None:
                if step_ratio is not None and step_ratio > effective_max_step_amp:
                    amplification_violations.append(
                        f"step_amplification_ratio {step_ratio:.2f}x > "
                        f"{effective_max_step_amp:.2f}x"
                    )
                elif step_ratio is None and cand_steps is not None and cand_steps > 0:
                    warnings.append(
                        "step_amplification_ratio unavailable (baseline steps = 0)"
                    )

            if effective_max_cost_amp is not None:
                if cost_ratio is not None and cost_ratio > effective_max_cost_amp:
                    amplification_violations.append(
                        f"cost_amplification_ratio {cost_ratio:.2f}x > "
                        f"{effective_max_cost_amp:.2f}x"
                    )
                elif cost_ratio is None and cand_cost is not None and cand_cost > 0:
                    warnings.append(
                        "cost_amplification_ratio unavailable (baseline cost = 0)"
                    )
        else:
            if effective_max_tok_amp is not None:
                warnings.append("token_amplification_ratio skipped (no baseline)")
            if effective_max_step_amp is not None:
                warnings.append("step_amplification_ratio skipped (no baseline)")
            if effective_max_cost_amp is not None:
                warnings.append("cost_amplification_ratio skipped (no baseline)")

        outcome_passed = len(outcome_violations) == 0 and len(golden_violations) == 0
        policy_passed = len(policy_violation_details) == 0 and len(signal_violations) == 0
        efficiency_passed = len(amplification_violations) == 0

        hard = (
            outcome_violations
            + policy_violation_details
            + amplification_violations
            + signal_violations
            + golden_violations
        )
        return DifferentialGateResult(
            passed=len(hard) == 0,
            current_pass_rate=current.pass_rate,
            baseline_pass_rate=baseline.pass_rate if baseline is not None else None,
            regression_pct=regression_pct,
            gate_violations=hard,
            signal_violations=signal_violations,
            golden_violations=golden_violations,
            warnings=warnings,
            outcome_passed=outcome_passed,
            post_condition_failures=total_pc_failures,
            outcome_violations=outcome_violations,
            policy_passed=policy_passed,
            policy_violations=total_policy_violations,
            policy_violation_details=policy_violation_details,
            efficiency_passed=efficiency_passed,
            token_amplification_ratio=token_ratio,
            step_amplification_ratio=step_ratio,
            cost_amplification_ratio=cost_ratio,
            amplification_violations=amplification_violations,
        )

    def _golden_checks(self, report: EvalReport) -> tuple[list[str], list[str]]:
        """Golden-replay gate (finding F5). ``strict`` hard-fails on any golden
        regression; ``warn`` only warns; ``off`` (default) ignores."""
        cfg = self._config
        if cfg.golden_replay == "off" or not report.golden_regressions:
            return [], []
        regressions = list(report.golden_regressions)
        if cfg.golden_replay == "strict":
            return regressions, []
        return [], regressions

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
        cfg = self._config
        hard: list[str] = []
        warnings: list[str] = []

        # require_trace is per-case (not the suite-level merge): an errored or
        # untraced case has signals=None and would otherwise be invisible.
        if cfg.require_trace:
            untraced = [
                r.case_id
                for r in report.results
                if r.signals is None or not r.signals.trace_available
            ]
            if untraced:
                hard.append(f"require_trace: untraced/errored cases {untraced}")
            elif not report.results:
                hard.append("require_trace: no cases were run")

        sig = report.aggregate_signals
        if sig is None:
            return hard, warnings

        _ceilings = [
            (cfg.max_permission_denials, sig.permission_denials, "permission_denials"),
            (cfg.max_guardrail_blocks, sig.guardrail_blocks, "guardrail_blocks"),
            (cfg.max_write_tool_calls, sig.write_tool_calls, "write_tool_calls"),
            (cfg.max_imported_capability_calls, sig.imported_capability_calls,
             "imported_capability_calls"),
            (cfg.max_capability_downgrades, sig.capability_downgrades,
             "capability_downgrades"),
        ]
        for ceiling, value, name in _ceilings:
            if ceiling is not None and value > ceiling:
                hard.append(f"{name} {value} > {ceiling}")

        if (
            cfg.max_context_loss_ratio is not None
            and sig.context_loss_ratio > cfg.max_context_loss_ratio
        ):
            hard.append(
                f"context_loss_ratio {sig.context_loss_ratio:.3f} > "
                f"{cfg.max_context_loss_ratio:.3f}"
            )
        if cfg.max_context_fidelity is not None and _fidelity_worse(
            sig.context_fidelity_min, cfg.max_context_fidelity
        ):
            hard.append(
                f"context_fidelity_min {sig.context_fidelity_min} worse than "
                f"{cfg.max_context_fidelity}"
            )
        if cfg.forbid_provider_degradation and sig.provider_degraded:
            hard.append(
                f"provider degraded: {sorted(sig.degraded_capabilities)}"
            )
        elif sig.provider_degraded:
            warnings.append(
                f"provider degraded ({sorted(sig.degraded_capabilities)}) — not gated"
            )

        if cfg.forbid_new_tool_error_categories:
            if baseline is not None and baseline.aggregate_signals is not None:
                base_categories = set(baseline.aggregate_signals.tool_error_categories)
                new_categories = set(sig.tool_error_categories) - base_categories
                if new_categories:
                    hard.append(
                        f"new tool_error_categories vs baseline: "
                        f"{sorted(new_categories)}"
                    )
            elif sig.tool_error_categories:
                # No baseline to diff against (single-report check) — surface
                # the categories present so the knob is not a silent no-op.
                warnings.append(
                    f"tool_error_categories present (no baseline): "
                    f"{sorted(sig.tool_error_categories)}"
                )

        return hard, warnings
