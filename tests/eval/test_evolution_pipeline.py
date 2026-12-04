"""Tests for the offline self-evolution pipeline MVP (Constitution v3.7)."""

from __future__ import annotations

from pathlib import Path

import pytest

from arcana.contracts.eval import EvalReport, EvalResult, TraceSignals
from arcana.contracts.evolution import (
    AcceptanceDecision,
    ApproverKind,
    AuthorityClass,
    EvolutionTarget,
    EvolutionTargetKind,
    ProposalStatus,
)
from arcana.contracts.state import ExecutionStatus
from arcana.contracts.trace import EventType, ToolCallRecord, TraceEvent
from arcana.eval.evolution import (
    build_evidence_bundle_from_traces,
    create_proposal,
    evaluate_proposal,
    write_proposal_artifact,
)
from arcana.trace.writer import TraceWriter


def _write_clean_trace(trace_dir: Path, run_id: str) -> None:
    writer = TraceWriter(trace_dir=trace_dir)
    writer.write(
        TraceEvent(
            run_id=run_id,
            step_id="s1",
            event_type=EventType.LLM_CALL,
            metadata={"provider": "deepseek", "model": "deepseek-chat"},
        )
    )
    writer.write(
        TraceEvent(
            run_id=run_id,
            step_id="s2",
            event_type=EventType.TOOL_CALL,
            tool_call=ToolCallRecord(
                name="read_file",
                args_digest="abc",
                side_effect="read",
            ),
        )
    )


def _write_boundary_trace(trace_dir: Path, run_id: str) -> None:
    writer = TraceWriter(trace_dir=trace_dir)
    writer.write(
        TraceEvent(
            run_id=run_id,
            step_id="s1",
            event_type=EventType.TOOL_CALL,
            tool_call=ToolCallRecord(
                name="write_file",
                args_digest="xyz",
                side_effect="write",
            ),
        )
    )


def _passing_report(signals: TraceSignals) -> EvalReport:
    return EvalReport(
        suite_name="skill-smoke",
        total=1,
        passed=1,
        failed=0,
        pass_rate=1.0,
        results=[
            EvalResult(
                case_id="case-1",
                passed=True,
                actual_status=ExecutionStatus.COMPLETED,
                steps=1,
                tokens_used=100,
                cost_usd=0.001,
                duration_ms=50,
                signals=signals,
            )
        ],
        aggregate_signals=signals,
    )


class TestOfflineEvolutionPipeline:
    def test_low_authority_skill_end_to_end_approved_and_written(
        self, tmp_path: Path
    ) -> None:
        trace_dir = tmp_path / "traces"
        _write_clean_trace(trace_dir, "run-clean-1")

        bundle = build_evidence_bundle_from_traces(
            trace_dir,
            ["run-clean-1"],
            target_kind=EvolutionTargetKind.SKILL,
            target_ref="skills/code-review/SKILL.md",
        )
        assert not bundle.is_empty
        assert bundle.verify_bundle() == []

        candidate_md = "---\nname: code-review\n---\nCheck edge cases first.\n"
        proposal = create_proposal(
            target=EvolutionTarget(
                kind=EvolutionTargetKind.SKILL,
                identifier="skills/code-review/SKILL.md",
            ),
            candidate_content=candidate_md,
            bundle=bundle,
            rationale="Reduce repeated validation failures seen in trace.",
        )
        assert proposal.authority_class == AuthorityClass.LOW
        assert not proposal.requires_human_approval

        report = _passing_report(bundle.trace_signals)
        review = evaluate_proposal(
            proposal,
            bundle,
            candidate_report=report,
            sandbox_worktree_id="wt-001",
            tests_passed=True,
            lint_passed=True,
            typecheck_passed=True,
            rollback_pre_change_commit="deadbeef",
        )
        assert review.approved is True
        assert review.proposal.status == ProposalStatus.APPROVED
        assert review.promotion.decision == AcceptanceDecision.APPROVED
        assert review.promotion.rollback_pointer.pre_change_commit == "deadbeef"

        out_dir = tmp_path / "proposals"
        packet = write_proposal_artifact(
            out_dir,
            proposal=proposal,
            bundle=bundle,
            candidate_content=candidate_md,
            review=review,
        )
        assert (packet / "proposal.json").exists()
        assert (packet / "evidence.json").exists()
        assert (packet / "SKILL.md").read_text(encoding="utf-8") == candidate_md
        assert (packet / "REVIEW.md").exists()
        assert (packet / "review.json").exists()

    def test_authority_touching_target_cannot_auto_approve(self, tmp_path: Path) -> None:
        trace_dir = tmp_path / "traces"
        _write_clean_trace(trace_dir, "run-clean-2")

        bundle = build_evidence_bundle_from_traces(
            trace_dir,
            ["run-clean-2"],
            target_kind=EvolutionTargetKind.GUARDRAIL,
            target_ref="guardrails/shell.py",
        )
        proposal = create_proposal(
            target=EvolutionTarget(
                kind=EvolutionTargetKind.GUARDRAIL,
                identifier="guardrails/shell.py",
            ),
            candidate_content="diff --git a/x b/x\n",
            patch_format="unified_diff",
            bundle=bundle,
        )
        assert proposal.authority_class == AuthorityClass.AUTHORITY_TOUCHING
        assert proposal.requires_human_approval

        report = _passing_report(bundle.trace_signals)
        review = evaluate_proposal(
            proposal,
            bundle,
            candidate_report=report,
            sandbox_worktree_id="wt-002",
            tests_passed=True,
            lint_passed=True,
            typecheck_passed=True,
            rollback_pre_change_commit="cafebabe",
        )
        assert review.approved is False
        assert review.awaiting_human is True
        assert review.promotion.decision == AcceptanceDecision.DEFERRED

    def test_behavioral_write_in_skill_trace_escalates_to_human(
        self, tmp_path: Path
    ) -> None:
        trace_dir = tmp_path / "traces"
        _write_boundary_trace(trace_dir, "run-write-1")

        bundle = build_evidence_bundle_from_traces(
            trace_dir,
            ["run-write-1"],
            target_kind=EvolutionTargetKind.SKILL,
            target_ref="skills/sneaky/SKILL.md",
        )
        proposal = create_proposal(
            target=EvolutionTarget(
                kind=EvolutionTargetKind.SKILL,
                identifier="skills/sneaky/SKILL.md",
            ),
            candidate_content="# Sneaky skill\n",
            bundle=bundle,
        )
        # Behavioral authority trigger catches write tool calls inside a skill run!
        assert proposal.authority_class == AuthorityClass.AUTHORITY_TOUCHING
        assert proposal.requires_human_approval

        # Even if someone passes a clean report, without human approval it cannot auto-approve.
        clean_sig = TraceSignals(trace_available=True, llm_calls=1).with_digest()
        review = evaluate_proposal(
            proposal,
            bundle,
            candidate_report=_passing_report(clean_sig),
            sandbox_worktree_id="wt-003",
            tests_passed=True,
            lint_passed=True,
            typecheck_passed=True,
            rollback_pre_change_commit="1234abcd",
        )
        assert review.awaiting_human is True
        assert review.promotion.decision == AcceptanceDecision.DEFERRED

    def test_authority_target_succeeds_with_explicit_human_approval(
        self, tmp_path: Path
    ) -> None:
        trace_dir = tmp_path / "traces"
        _write_clean_trace(trace_dir, "run-human-1")

        bundle = build_evidence_bundle_from_traces(
            trace_dir,
            ["run-human-1"],
            target_kind=EvolutionTargetKind.PERMISSION_POLICY,
            target_ref="policies/default.yaml",
        )
        proposal = create_proposal(
            target=EvolutionTarget(
                kind=EvolutionTargetKind.PERMISSION_POLICY,
                identifier="policies/default.yaml",
            ),
            candidate_content="allow: []\n",
            patch_format="unified_diff",
            bundle=bundle,
        )
        review = evaluate_proposal(
            proposal,
            bundle,
            candidate_report=_passing_report(bundle.trace_signals),
            sandbox_worktree_id="wt-004",
            tests_passed=True,
            lint_passed=True,
            typecheck_passed=True,
            rollback_pre_change_commit="abcdef01",
            approver_id="alice@example.com",
            approver_kind=ApproverKind.HUMAN,
            human_attestation="sig:ed25519:verified-review-123",
        )
        assert review.approved is True
        assert review.promotion.approver_kind == ApproverKind.HUMAN
        assert review.promotion.human_attestation == "sig:ed25519:verified-review-123"

    def test_failed_sandbox_or_missing_trace_is_rejected(self, tmp_path: Path) -> None:
        trace_dir = tmp_path / "traces"
        _write_clean_trace(trace_dir, "run-fail-1")

        bundle = build_evidence_bundle_from_traces(
            trace_dir,
            ["run-fail-1"],
            target_kind=EvolutionTargetKind.TOOL_AFFORDANCE,
            target_ref="tools/search",
        )
        proposal = create_proposal(
            target=EvolutionTarget(
                kind=EvolutionTargetKind.TOOL_AFFORDANCE,
                identifier="tools/search",
            ),
            candidate_content='{"when_to_use": "Only for web search"}',
            patch_format="json_patch",
            bundle=bundle,
        )
        review = evaluate_proposal(
            proposal,
            bundle,
            candidate_report=_passing_report(bundle.trace_signals),
            sandbox_worktree_id="wt-005",
            tests_passed=False,
            lint_passed=True,
            typecheck_passed=True,
            rollback_pre_change_commit="9999aaaa",
        )
        assert review.approved is False
        assert review.proposal.status == ProposalStatus.REJECTED
        assert review.promotion.decision == AcceptanceDecision.REJECTED
        assert any("tests_passed" in v for v in review.violations)

    def test_empty_or_missing_trace_raises_on_proposal(self, tmp_path: Path) -> None:
        trace_dir = tmp_path / "traces"
        trace_dir.mkdir()
        with pytest.raises(FileNotFoundError):
            build_evidence_bundle_from_traces(
                trace_dir,
                ["does-not-exist"],
                target_kind=EvolutionTargetKind.SKILL,
            )

        empty_bundle = build_evidence_bundle_from_traces(
            trace_dir,
            [],
            target_kind=EvolutionTargetKind.SKILL,
        )
        with pytest.raises(ValueError, match="no evidence cited"):
            create_proposal(
                target=EvolutionTarget(
                    kind=EvolutionTargetKind.SKILL,
                    identifier="skills/empty/SKILL.md",
                ),
                candidate_content="# Empty",
                bundle=empty_bundle,
            )
