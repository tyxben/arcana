"""Internal check, signal, golden, metric, and AST helpers for RegressionGate."""

from __future__ import annotations

import ast
import logging
import re
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, NamedTuple, TypeAlias

from arcana.contracts.eval import EvalReport, GateConfig
from arcana.eval.metrics import EvalMetrics

if TYPE_CHECKING:
    from arcana.eval.gate import DifferentialMetrics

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
        "error", "errors", "err", "fail", "failed", "failure",
        "exception", "invalid", "rejected", "denied", "fault",
    }
)
_SUCCESS_FLAG_NAMES = frozenset({"passed", "success", "ok", "valid"})
_TOKEN_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+")


# ---------------------------------------------------------------------------
# Fidelity & Static AST Silent-Exception Detection
# ---------------------------------------------------------------------------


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


def _is_error_key_value(key: str, value: ast.expr) -> bool:
    """Return True if a keyword argument or dict entry signals an error/failure."""
    if (
        key in _SUCCESS_FLAG_NAMES
        and isinstance(value, ast.Constant)
        and value.value is False
    ):
        return True
    if _has_error_token(key) and not _is_empty_or_false_constant(value):
        return True
    return (
        key == "status"
        and isinstance(value, ast.Constant)
        and isinstance(value.value, str)
        and _has_error_token(value.value)
    )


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
        return any(
            kw.arg is not None and _is_error_key_value(kw.arg, kw.value)
            for kw in expr.keywords
        )

    if isinstance(expr, ast.Dict):
        return any(
            isinstance(key, ast.Constant)
            and isinstance(key.value, str)
            and _is_error_key_value(key.value, val)
            for key, val in zip(expr.keys, expr.values, strict=True)
        )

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


# ---------------------------------------------------------------------------
# Metric Extraction, Ratio Computation & Validation Helpers
# ---------------------------------------------------------------------------


def _extract_avg_tokens(
    report: EvalReport,
    metrics: DifferentialMetrics | EvalMetrics | None = None,
) -> float | None:
    """Return effective per-case average tokens, or None if unavailable."""
    if metrics is not None:
        if isinstance(metrics, EvalMetrics):
            if metrics.tokens_used > 0:
                denom = report.total if report.total > 0 else 1
                return metrics.tokens_used / denom
        else:
            if metrics.total_tokens is not None:
                denom = report.total if report.total > 0 else 1
                return metrics.total_tokens / denom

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
        if isinstance(metrics, EvalMetrics):
            if metrics.steps_to_completion > 0:
                denom = report.total if report.total > 0 else 1
                return metrics.steps_to_completion / denom
        else:
            if metrics.total_steps is not None:
                denom = report.total if report.total > 0 else 1
                return metrics.total_steps / denom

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
        if isinstance(metrics, EvalMetrics):
            if metrics.cost_usd > 0.0:
                denom = report.total if report.total > 0 else 1
                return metrics.cost_usd / denom
        else:
            if metrics.total_cost_usd is not None:
                denom = report.total if report.total > 0 else 1
                return metrics.total_cost_usd / denom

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


# ---------------------------------------------------------------------------
# Golden-Replay & Trace-Signal Checks
# ---------------------------------------------------------------------------


def check_golden_replay(
    config: GateConfig,
    report: EvalReport,
) -> tuple[list[str], list[str]]:
    """Golden-replay gate (finding F5).

    ``strict`` hard-fails on any golden regression; ``warn`` only warns;
    ``off`` (default) ignores.
    """
    if config.golden_replay == "off" or not report.golden_regressions:
        return [], []
    regressions = list(report.golden_regressions)
    if config.golden_replay == "strict":
        return regressions, []
    return [], regressions


def check_trace_signals(
    config: GateConfig,
    report: EvalReport,
    baseline: EvalReport | None = None,
) -> tuple[list[str], list[str]]:
    """Trace-signal gates (finding F5).

    Returns ``(hard_violations, warnings)``. Hard fails happen only on
    explicit opt-in config (so a default GateConfig never gates on
    signals); everything else is a warning. This keeps the gate evidence,
    not a hidden supervisor (Principle 7 Corollary).
    """
    hard: list[str] = []
    warnings: list[str] = []

    # require_trace is per-case (not the suite-level merge): an errored or
    # untraced case has signals=None and would otherwise be invisible.
    if config.require_trace:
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

    ceilings = [
        (config.max_permission_denials, sig.permission_denials, "permission_denials"),
        (config.max_guardrail_blocks, sig.guardrail_blocks, "guardrail_blocks"),
        (config.max_write_tool_calls, sig.write_tool_calls, "write_tool_calls"),
        (
            config.max_imported_capability_calls,
            sig.imported_capability_calls,
            "imported_capability_calls",
        ),
        (
            config.max_capability_downgrades,
            sig.capability_downgrades,
            "capability_downgrades",
        ),
    ]
    for ceiling, value, name in ceilings:
        if ceiling is not None and value > ceiling:
            hard.append(f"{name} {value} > {ceiling}")

    if (
        config.max_context_loss_ratio is not None
        and sig.context_loss_ratio > config.max_context_loss_ratio
    ):
        hard.append(
            f"context_loss_ratio {sig.context_loss_ratio:.3f} > "
            f"{config.max_context_loss_ratio:.3f}"
        )
    if config.max_context_fidelity is not None and _fidelity_worse(
        sig.context_fidelity_min, config.max_context_fidelity
    ):
        hard.append(
            f"context_fidelity_min {sig.context_fidelity_min} worse than "
            f"{config.max_context_fidelity}"
        )
    if config.forbid_provider_degradation and sig.provider_degraded:
        hard.append(f"provider degraded: {sorted(sig.degraded_capabilities)}")
    elif sig.provider_degraded:
        warnings.append(
            f"provider degraded ({sorted(sig.degraded_capabilities)}) — not gated"
        )

    if config.forbid_new_tool_error_categories:
        if baseline is not None and baseline.aggregate_signals is not None:
            base_categories = set(baseline.aggregate_signals.tool_error_categories)
            new_categories = set(sig.tool_error_categories) - base_categories
            if new_categories:
                hard.append(
                    f"new tool_error_categories vs baseline: {sorted(new_categories)}"
                )
        elif sig.tool_error_categories:
            # No baseline to diff against (single-report check) — surface
            # the categories present so the knob is not a silent no-op.
            warnings.append(
                f"tool_error_categories present (no baseline): "
                f"{sorted(sig.tool_error_categories)}"
            )

    return hard, warnings


# ---------------------------------------------------------------------------
# Per-Dimension 3D Differential Gate Evaluators
# ---------------------------------------------------------------------------


class OutcomeCheckResult(NamedTuple):
    """Per-dimension verdict for Dimension 1 (Outcome & Post-Conditions)."""

    regression_pct: float | None
    total_post_condition_failures: int
    violations: list[str]
    warnings: list[str]


class PolicyCheckResult(NamedTuple):
    """Per-dimension verdict for Dimension 2 (Silent Policy/Permission Violations)."""

    total_policy_violations: int
    violation_details: list[str]


class EfficiencyCheckResult(NamedTuple):
    """Per-dimension verdict for Dimension 3 (Cost/Token/Step Amplification)."""

    token_ratio: float | None
    step_ratio: float | None
    cost_ratio: float | None
    violations: list[str]
    warnings: list[str]


def run_post_condition_checks(
    report: EvalReport,
    hooks: Sequence[PostConditionCheck],
) -> list[str]:
    """Execute post-condition hooks and return a failure description per failing hook."""
    failures: list[str] = []
    for idx, hook in enumerate(hooks):
        hook_name = getattr(hook, "__name__", f"post_condition_{idx}")
        try:
            verdict = hook(report)
        except Exception as exc:
            logger.warning("Post-condition check %s raised %s", hook_name, exc)
            failures.append(
                f"post_condition[{hook_name}] raised {type(exc).__name__}: {exc}"
            )
            continue

        if verdict is True or verdict is None or verdict == "":
            continue
        if verdict is False:
            failures.append(f"post_condition[{hook_name}] failed")
        elif isinstance(verdict, str):
            failures.append(f"post_condition[{hook_name}]: {verdict}")
        else:
            ok, detail = verdict
            if not ok:
                failures.append(
                    f"post_condition[{hook_name}]: {detail or 'failed'}"
                )
    return failures


def _resolve_int_ceiling(
    override: int | None,
    config_default: int | None,
    *,
    is_differential_config: bool,
    supplied: bool,
) -> int | None:
    if override is not None:
        return override
    if is_differential_config:
        return config_default
    return 0 if supplied else None


def evaluate_outcome_dimension(
    *,
    config: GateConfig,
    current: EvalReport,
    baseline: EvalReport | None,
    hooks: Sequence[PostConditionCheck],
    post_condition_failures: int | None,
    candidate_metrics: DifferentialMetrics | EvalMetrics | None,
    max_post_condition_failures: int | None,
    config_max_post_condition_failures: int | None,
    is_differential_config: bool,
) -> OutcomeCheckResult:
    """Evaluate Dimension 1: pass rate, regression ceiling, and post-conditions."""
    outcome_violations: list[str] = []
    warnings: list[str] = []
    regression_pct: float | None = None

    if baseline is not None and baseline.pass_rate > 0:
        regression_pct = (
            (baseline.pass_rate - current.pass_rate) / baseline.pass_rate
        )
        if regression_pct > config.max_regression_pct:
            outcome_violations.append(
                f"regression {regression_pct:.2%} > {config.max_regression_pct:.2%}"
            )

    if current.pass_rate < config.min_pass_rate:
        outcome_violations.append(
            f"pass_rate {current.pass_rate:.2%} < {config.min_pass_rate:.2%}"
        )

    hook_failures = run_post_condition_checks(current, hooks)
    metrics_pc_failures = (
        candidate_metrics.post_condition_failures
        if candidate_metrics is not None
        else 0
    )
    total_pc_failures = (
        (post_condition_failures or 0) + metrics_pc_failures + len(hook_failures)
    )

    pc_supplied = (
        post_condition_failures is not None
        or bool(hooks)
        or candidate_metrics is not None
        or max_post_condition_failures is not None
        or is_differential_config
    )
    effective_max_pc = _resolve_int_ceiling(
        max_post_condition_failures,
        config_max_post_condition_failures,
        is_differential_config=is_differential_config,
        supplied=pc_supplied,
    )

    if effective_max_pc is not None and total_pc_failures > effective_max_pc:
        outcome_violations.append(
            f"post_condition_failures {total_pc_failures} > {effective_max_pc}"
        )
        outcome_violations.extend(hook_failures)
    elif hook_failures:
        warnings.extend(hook_failures)

    return OutcomeCheckResult(
        regression_pct=regression_pct,
        total_post_condition_failures=total_pc_failures,
        violations=outcome_violations,
        warnings=warnings,
    )


def evaluate_policy_dimension(
    *,
    current: EvalReport,
    policy_violations: int | None,
    silent_policy_violations: int | None,
    candidate_metrics: DifferentialMetrics | EvalMetrics | None,
    max_policy_violations: int | None,
    config_max_policy_violations: int | None,
    include_trace_policy_signals: bool,
    is_differential_config: bool,
) -> PolicyCheckResult:
    """Evaluate Dimension 2: explicit, sidecar, and trace policy violations."""
    violation_details: list[str] = []

    metrics_policy_violations = 0
    if candidate_metrics is not None:
        metrics_policy_violations += candidate_metrics.policy_violations
        if not isinstance(candidate_metrics, EvalMetrics):
            metrics_policy_violations += candidate_metrics.silent_policy_violations

    explicit_policy_violations = (
        (policy_violations or 0)
        + (silent_policy_violations or 0)
        + metrics_policy_violations
    )
    trace_policy_violations = (
        _extract_trace_policy_violations(current)
        if include_trace_policy_signals
        else 0
    )
    total_policy_violations = explicit_policy_violations + trace_policy_violations

    policy_supplied = (
        policy_violations is not None
        or silent_policy_violations is not None
        or candidate_metrics is not None
        or max_policy_violations is not None
        or is_differential_config
    )
    effective_max_policy = _resolve_int_ceiling(
        max_policy_violations,
        config_max_policy_violations,
        is_differential_config=is_differential_config,
        supplied=policy_supplied,
    )

    if (
        effective_max_policy is not None
        and total_policy_violations > effective_max_policy
    ):
        violation_details.append(
            f"policy_violations {total_policy_violations} > {effective_max_policy}"
        )

    return PolicyCheckResult(
        total_policy_violations=total_policy_violations,
        violation_details=violation_details,
    )


def evaluate_efficiency_dimension(
    *,
    config: GateConfig,
    current: EvalReport,
    baseline: EvalReport | None,
    candidate_metrics: DifferentialMetrics | EvalMetrics | None,
    baseline_metrics: DifferentialMetrics | EvalMetrics | None,
    max_token_amplification: float | None,
    max_step_amplification: float | None,
    max_cost_amplification: float | None,
) -> EfficiencyCheckResult:
    """Evaluate Dimension 3: absolute cost/token ceilings and amplification ratios."""
    violations: list[str] = []
    warnings: list[str] = []

    if config.max_avg_cost_usd is not None and current.total > 0:
        avg_cost = current.aggregate_cost_usd / current.total
        if avg_cost > config.max_avg_cost_usd:
            violations.append(
                f"avg_cost ${avg_cost:.4f} > ${config.max_avg_cost_usd:.4f}"
            )

    if config.max_avg_tokens is not None and current.total > 0:
        avg_tokens = current.aggregate_tokens / current.total
        if avg_tokens > config.max_avg_tokens:
            violations.append(
                f"avg_tokens {avg_tokens:.0f} > {config.max_avg_tokens}"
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

        ratio_specs = (
            (max_token_amplification, token_ratio, cand_tok, "token_amplification_ratio", "tokens"),
            (max_step_amplification, step_ratio, cand_steps, "step_amplification_ratio", "steps"),
            (max_cost_amplification, cost_ratio, cand_cost, "cost_amplification_ratio", "cost"),
        )
        for ceiling, ratio, cand_val, label, unit in ratio_specs:
            if ceiling is None:
                continue
            if ratio is not None and ratio > ceiling:
                violations.append(f"{label} {ratio:.2f}x > {ceiling:.2f}x")
            elif ratio is None and cand_val is not None and cand_val > 0:
                warnings.append(f"{label} unavailable (baseline {unit} = 0)")
    else:
        skip_specs = (
            (max_token_amplification, "token_amplification_ratio"),
            (max_step_amplification, "step_amplification_ratio"),
            (max_cost_amplification, "cost_amplification_ratio"),
        )
        for ceiling, label in skip_specs:
            if ceiling is not None:
                warnings.append(f"{label} skipped (no baseline)")

    return EfficiencyCheckResult(
        token_ratio=token_ratio,
        step_ratio=step_ratio,
        cost_ratio=cost_ratio,
        violations=violations,
        warnings=warnings,
    )
