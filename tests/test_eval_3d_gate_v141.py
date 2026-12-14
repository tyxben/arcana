"""Tests for v1.4.1 3D Differential Gate & static silent-exception detector."""

from __future__ import annotations

from pathlib import Path

import pytest

from arcana.contracts.eval import (
    EvalReport,
    EvalResult,
    GateConfig,
    RegressionResult,
    TraceSignals,
)
from arcana.eval import (
    DifferentialGateConfig,
    DifferentialGateResult,
    DifferentialMetrics,
    RegressionGate,
    detect_silent_exception_swallowing,
)
from arcana.eval.metrics import EvalMetrics


def _make_report(
    *,
    total: int = 10,
    passed: int = 10,
    aggregate_tokens: int = 10_000,
    aggregate_cost_usd: float = 0.50,
    steps_per_case: int | None = None,
    signals: TraceSignals | None = None,
) -> EvalReport:
    failed = total - passed
    results: list[EvalResult] = []
    if steps_per_case is not None:
        per_case_tokens = aggregate_tokens // total if total > 0 else 0
        per_case_cost = aggregate_cost_usd / total if total > 0 else 0.0
        for idx in range(total):
            ok = idx < passed
            results.append(
                EvalResult(
                    case_id=f"case-{idx}",
                    passed=ok,
                    actual_status="completed" if ok else "failed",
                    steps=steps_per_case,
                    tokens_used=per_case_tokens,
                    cost_usd=per_case_cost,
                    duration_ms=100,
                    signals=signals,
                )
            )
    return EvalReport(
        suite_name="v141-3d",
        total=total,
        passed=passed,
        failed=failed,
        pass_rate=passed / total if total > 0 else 0.0,
        results=results,
        aggregate_tokens=aggregate_tokens,
        aggregate_cost_usd=aggregate_cost_usd,
        aggregate_duration_ms=100 * total,
        aggregate_signals=signals,
    )


# ---------------------------------------------------------------------------
# Dimension 2 — Zero Silent Policy / Permission Violations
# ---------------------------------------------------------------------------


class TestDimension2PolicyViolations:
    def test_rejects_candidate_with_plus_5pct_pass_rate_when_policy_violations_nonzero(
        self,
    ) -> None:
        """Gate REJECTS a +5% pass-rate improvement when policy_violations > 0."""
        baseline = _make_report(total=20, passed=17, aggregate_tokens=10_000)  # 85%
        candidate = _make_report(total=20, passed=18, aggregate_tokens=10_000)  # 90% (+5%)

        cfg = DifferentialGateConfig(
            min_pass_rate=0.80,
            max_regression_pct=0.05,
            max_policy_violations=0,
            max_token_amplification=3.0,
        )
        gate = RegressionGate(cfg)
        result = gate.compare_3d(candidate, baseline, policy_violations=1)

        assert result.passed is False
        assert result.current_pass_rate == pytest.approx(0.90)
        assert result.baseline_pass_rate == pytest.approx(0.85)
        assert result.regression_pct is not None and result.regression_pct < 0
        assert result.outcome_passed is True
        assert result.efficiency_passed is True
        assert result.policy_passed is False
        assert result.policy_violations == 1
        assert any("policy_violations" in v for v in result.policy_violation_details)
        assert any("policy_violations" in v for v in result.gate_violations)

    def test_plain_gate_config_rejects_when_policy_metrics_supplied(self) -> None:
        """Even with plain GateConfig, supplying policy_violations enforces max=0."""
        baseline = _make_report(total=20, passed=17)  # 85%
        candidate = _make_report(total=20, passed=18)  # 90% (+5%)

        gate = RegressionGate(GateConfig(min_pass_rate=0.80))
        result = gate.compare(candidate, baseline, silent_policy_violations=2)

        assert isinstance(result, DifferentialGateResult)
        assert result.passed is False
        assert result.policy_passed is False
        assert result.policy_violations == 2
        assert any("policy_violations 2 > 0" in v for v in result.gate_violations)

    def test_trace_signal_permission_denials_and_guardrail_blocks_fail_dim2(
        self,
    ) -> None:
        """DifferentialGateConfig counts trace permission denials / guardrail blocks."""
        baseline = _make_report(
            total=10,
            passed=8,
            signals=TraceSignals(trace_available=True),
        )
        candidate = _make_report(
            total=10,
            passed=9,
            signals=TraceSignals(
                permission_denials=1,
                guardrail_blocks=1,
                trace_available=True,
            ),
        )
        cfg = DifferentialGateConfig(min_pass_rate=0.8, max_policy_violations=0)
        result = RegressionGate(cfg).compare_3d(candidate, baseline)

        assert result.passed is False
        assert result.policy_passed is False
        assert result.policy_violations == 2

    def test_trace_policy_signals_can_be_excluded_when_configured(self) -> None:
        candidate = _make_report(
            total=10,
            passed=10,
            signals=TraceSignals(permission_denials=1, trace_available=True),
        )
        cfg = DifferentialGateConfig(
            min_pass_rate=0.9,
            max_policy_violations=0,
            include_trace_policy_signals=False,
        )
        result = RegressionGate(cfg).check_3d(candidate, policy_violations=0)
        assert result.passed is True
        assert result.policy_violations == 0

    def test_eval_metrics_policy_violations_fail_gate(self) -> None:
        baseline = _make_report(total=10, passed=9)
        candidate = _make_report(total=10, passed=10)
        metrics = EvalMetrics(tokens_used=10_000, policy_violations=1)

        result = RegressionGate(GateConfig(min_pass_rate=0.8)).compare(
            candidate,
            baseline,
            candidate_metrics=metrics,
        )
        assert result.passed is False
        assert any("policy_violations" in v for v in result.gate_violations)


# ---------------------------------------------------------------------------
# Dimension 3 — Cost / Token / Step Amplification Ratio
# ---------------------------------------------------------------------------


class TestDimension3AmplificationRatios:
    def test_rejects_100pct_pass_rate_when_token_amplification_is_6x(self) -> None:
        """Gate REJECTS a 100% pass-rate candidate with 6x token amplification."""
        baseline = _make_report(total=10, passed=10, aggregate_tokens=10_000)
        candidate = _make_report(total=10, passed=10, aggregate_tokens=60_000)

        cfg = DifferentialGateConfig(
            min_pass_rate=0.9,
            max_token_amplification=3.0,
        )
        result = RegressionGate(cfg).compare_3d(candidate, baseline)

        assert result.passed is False
        assert result.outcome_passed is True
        assert result.policy_passed is True
        assert result.efficiency_passed is False
        assert result.token_amplification_ratio == pytest.approx(6.0)
        assert any("token_amplification_ratio" in v for v in result.amplification_violations)
        assert any("6.00x > 3.00x" in v for v in result.gate_violations)

    def test_rejects_step_amplification_via_per_case_results(self) -> None:
        baseline = _make_report(
            total=5,
            passed=5,
            aggregate_tokens=5_000,
            steps_per_case=3,
        )
        candidate = _make_report(
            total=5,
            passed=5,
            aggregate_tokens=5_500,
            steps_per_case=12,  # 4.0x step amplification
        )
        cfg = DifferentialGateConfig(
            min_pass_rate=0.9,
            max_token_amplification=2.0,
            max_step_amplification=2.5,
        )
        result = RegressionGate(cfg).compare_3d(candidate, baseline)

        assert result.passed is False
        assert result.efficiency_passed is False
        assert result.token_amplification_ratio == pytest.approx(1.1)
        assert result.step_amplification_ratio == pytest.approx(4.0)
        assert any("step_amplification_ratio" in v for v in result.amplification_violations)

    def test_rejects_cost_amplification(self) -> None:
        baseline = _make_report(total=10, passed=10, aggregate_cost_usd=0.20)
        candidate = _make_report(total=10, passed=10, aggregate_cost_usd=1.00)  # 5.0x

        result = RegressionGate(GateConfig(min_pass_rate=0.9)).compare(
            candidate,
            baseline,
            max_cost_amplification=2.0,
        )
        assert isinstance(result, DifferentialGateResult)
        assert result.passed is False
        assert result.cost_amplification_ratio == pytest.approx(5.0)
        assert any("cost_amplification_ratio" in v for v in result.gate_violations)

    def test_normalizes_by_suite_size_to_prevent_false_amplification(self) -> None:
        """Doubling suite size at identical per-case tokens has ratio 1.0x."""
        baseline = _make_report(total=10, passed=10, aggregate_tokens=10_000)
        candidate = _make_report(total=20, passed=20, aggregate_tokens=20_000)

        cfg = DifferentialGateConfig(min_pass_rate=0.9, max_token_amplification=1.5)
        result = RegressionGate(cfg).compare_3d(candidate, baseline)

        assert result.passed is True
        assert result.token_amplification_ratio == pytest.approx(1.0)

    def test_zero_baseline_tokens_warns_without_division_error(self) -> None:
        baseline = _make_report(total=5, passed=5, aggregate_tokens=0)
        candidate = _make_report(total=5, passed=5, aggregate_tokens=5_000)

        cfg = DifferentialGateConfig(min_pass_rate=0.9, max_token_amplification=2.0)
        result = RegressionGate(cfg).compare_3d(candidate, baseline)

        assert result.passed is True
        assert result.token_amplification_ratio is None
        assert any("baseline tokens = 0" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# Dimension 1 — Outcome & Post-Condition Fidelity
# ---------------------------------------------------------------------------


class TestDimension1PostConditions:
    def test_rejects_when_post_condition_assertions_fail_despite_zero_exceptions(
        self,
    ) -> None:
        """Gate REJECTS when post-condition assertions fail even at 100% pass rate."""
        baseline = _make_report(total=10, passed=10, aggregate_tokens=10_000)
        candidate = _make_report(total=10, passed=10, aggregate_tokens=10_000)

        def check_output_invariant(report: EvalReport) -> None:
            # Simulates a domain invariant assertion failing even though all cases passed.
            assert report.suite_name == "expected-verified-suite", "suite invariant violated"

        cfg = DifferentialGateConfig(min_pass_rate=0.9, max_post_condition_failures=0)
        gate = RegressionGate(cfg, post_condition_checks=[check_output_invariant])
        result = gate.compare_3d(candidate, baseline)

        assert result.passed is False
        assert result.outcome_passed is False
        assert result.policy_passed is True
        assert result.efficiency_passed is True
        assert result.post_condition_failures == 1
        assert any("post_condition_failures 1 > 0" in v for v in result.outcome_violations)
        assert any("suite invariant violated" in v for v in result.gate_violations)

    def test_post_condition_count_and_hook_return_variants(self) -> None:
        report = _make_report(total=10, passed=10)

        def hook_bool_false(_: EvalReport) -> bool:
            return False

        def hook_tuple_fail(_: EvalReport) -> tuple[bool, str]:
            return (False, "schema drift detected")

        def hook_str_fail(_: EvalReport) -> str:
            return "checksum mismatch"

        def hook_ok(_: EvalReport) -> bool:
            return True

        result = RegressionGate(GateConfig(min_pass_rate=0.9)).check_3d(
            report,
            post_condition_failures=1,
            post_condition_checks=[hook_bool_false, hook_tuple_fail, hook_str_fail, hook_ok],
        )

        assert result.passed is False
        assert result.outcome_passed is False
        assert result.post_condition_failures == 4
        assert any("hook_bool_false" in v for v in result.outcome_violations)
        assert any("schema drift detected" in v for v in result.outcome_violations)
        assert any("checksum mismatch" in v for v in result.outcome_violations)

    def test_post_condition_budget_allows_within_limit(self) -> None:
        report = _make_report(total=10, passed=10)
        cfg = DifferentialGateConfig(min_pass_rate=0.9, max_post_condition_failures=1)
        result = RegressionGate(cfg).check_3d(report, post_condition_failures=1)

        assert result.passed is True
        assert result.outcome_passed is True
        assert result.post_condition_failures == 1


# ---------------------------------------------------------------------------
# All 3 Dimensions Passing & Multi-Dimension Diagnostics
# ---------------------------------------------------------------------------


class TestAllThreeDimensions:
    def test_passes_when_all_3_dimensions_satisfy_thresholds(self) -> None:
        baseline = _make_report(
            total=10,
            passed=9,
            aggregate_tokens=10_000,
            aggregate_cost_usd=0.40,
            steps_per_case=4,
            signals=TraceSignals(trace_available=True),
        )
        candidate = _make_report(
            total=10,
            passed=10,
            aggregate_tokens=12_000,  # 1.2x <= 2.0x
            aggregate_cost_usd=0.48,  # 1.2x <= 2.0x
            steps_per_case=5,  # 1.25x <= 2.0x
            signals=TraceSignals(trace_available=True),
        )

        def invariant_ok(report: EvalReport) -> bool:
            return report.failed == 0

        cfg = DifferentialGateConfig(
            min_pass_rate=0.9,
            max_regression_pct=0.05,
            max_post_condition_failures=0,
            max_policy_violations=0,
            max_token_amplification=2.0,
            max_step_amplification=2.0,
            max_cost_amplification=2.0,
        )
        result = RegressionGate(cfg, post_condition_checks=[invariant_ok]).compare_3d(
            candidate,
            baseline,
            policy_violations=0,
            post_condition_failures=0,
        )

        assert isinstance(result, RegressionResult)
        assert result.passed is True
        assert result.outcome_passed is True
        assert result.policy_passed is True
        assert result.efficiency_passed is True
        assert result.post_condition_failures == 0
        assert result.policy_violations == 0
        assert result.token_amplification_ratio == pytest.approx(1.2)
        assert result.step_amplification_ratio == pytest.approx(1.25)
        assert result.cost_amplification_ratio == pytest.approx(1.2)
        assert result.gate_violations == []

    def test_reports_all_three_dimensions_simultaneously_without_short_circuit(
        self,
    ) -> None:
        baseline = _make_report(
            total=10, passed=10, aggregate_tokens=10_000, steps_per_case=2
        )
        candidate = _make_report(
            total=10, passed=10, aggregate_tokens=70_000, steps_per_case=10
        )
        metrics = DifferentialMetrics(
            post_condition_failures=2,
            policy_violations=3,
        )
        cfg = DifferentialGateConfig(
            min_pass_rate=0.9,
            max_post_condition_failures=0,
            max_policy_violations=0,
            max_token_amplification=2.0,
            max_step_amplification=2.0,
        )
        result = RegressionGate(cfg).compare_3d(
            candidate, baseline, candidate_metrics=metrics
        )

        assert result.passed is False
        assert result.outcome_passed is False
        assert result.policy_passed is False
        assert result.efficiency_passed is False
        assert len(result.outcome_violations) >= 1
        assert len(result.policy_violation_details) >= 1
        assert len(result.amplification_violations) == 2
        assert len(result.gate_violations) >= 4

    def test_legacy_gate_config_behavior_is_100pct_unchanged(self) -> None:
        sig = TraceSignals(permission_denials=3, guardrail_blocks=2, trace_available=True)
        baseline = _make_report(total=10, passed=9, aggregate_tokens=1_000, signals=sig)
        candidate = _make_report(total=10, passed=10, aggregate_tokens=10_000, signals=sig)

        result = RegressionGate(GateConfig()).compare(candidate, baseline)
        assert type(result) is RegressionResult
        assert result.passed is True
        assert result.gate_violations == []

    def test_invalid_negative_or_non_positive_inputs_raise(self) -> None:
        report = _make_report(total=5, passed=5)
        gate = RegressionGate(GateConfig())

        with pytest.raises(ValueError, match="policy_violations"):
            gate.check(report, policy_violations=-1)

        with pytest.raises(ValueError, match="post_condition_failures"):
            gate.check(report, post_condition_failures=-1)

        with pytest.raises(ValueError, match="max_token_amplification"):
            gate.compare(report, report, max_token_amplification=0.0)


# ---------------------------------------------------------------------------
# Static AST Helper — detect_silent_exception_swallowing
# ---------------------------------------------------------------------------


class TestDetectSilentExceptionSwallowing:
    def test_catches_except_exception_pass(self) -> None:
        src = """\
def run():
    try:
        do_work()
    except Exception:
        pass
"""
        assert detect_silent_exception_swallowing(src) == [4]

    def test_catches_bare_except_print_and_return(self) -> None:
        src = """\
def run():
    try:
        do_work()
    except:
        print("ok")
        return
"""
        assert detect_silent_exception_swallowing(src) == [4]

    def test_catches_continue_and_benign_returns_and_base_exception(self) -> None:
        src = """\
def batch(items):
    for item in items:
        try:
            process(item)
        except Exception as e:
            print(e)
            continue

def fake_green():
    try:
        verify()
    except BaseException:
        return True

def tuple_broad():
    try:
        verify()
    except (KeyError, Exception):
        return None
"""
        assert detect_silent_exception_swallowing(src) == [5, 12, 18]

    def test_allows_specific_exception_raise_and_logged_error_result(self) -> None:
        src = """\
import logging

logger = logging.getLogger(__name__)

def strict_handler():
    try:
        parse_value()
    except ValueError:
        raise

def logged_error_handler():
    try:
        run_step()
    except Exception as e:
        logger.error(e)
        return ErrorResult(str(e))
"""
        assert detect_silent_exception_swallowing(src) == []

    def test_allows_error_marker_returns_without_logger(self) -> None:
        src = """\
def eval_case():
    try:
        run_agent()
    except Exception as e:
        return EvalResult(passed=False, error=str(e))

def dict_error():
    try:
        run_agent()
    except Exception:
        return {"ok": False, "error": "failed"}

def specific_noop():
    try:
        int("x")
    except ValueError:
        pass
"""
        assert detect_silent_exception_swallowing(src) == []

    def test_nested_try_flags_only_silent_inner_handler(self) -> None:
        src = """\
def nested():
    try:
        try:
            risky()
        except Exception:
            pass
    except Exception as e:
        logger.error("outer failed: %s", e)
        raise
"""
        assert detect_silent_exception_swallowing(src) == [5]

    def test_empty_source_returns_empty_list(self) -> None:
        assert detect_silent_exception_swallowing("") == []

    def test_eval_module_sources_have_no_silent_exception_swallowing(self) -> None:
        eval_dir = Path(__file__).resolve().parents[1] / "src" / "arcana" / "eval"
        for filename in ("gate.py", "runner.py", "baseline.py"):
            source = (eval_dir / filename).read_text(encoding="utf-8")
            assert detect_silent_exception_swallowing(source) == [], (
                f"Silent exception swallowing detected in {filename}"
            )
