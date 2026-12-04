"""Offline self-evolution pipeline MVP (Constitution v3.7 / Amendment 6).

Connects existing F5 trace signals + RegressionGate + Amendment 6 contracts into
a runnable, strictly offline proposal pipeline for low-authority artifacts
(``SKILL``, ``TOOL_AFFORDANCE``, ``CONTEXT_STRATEGY``, ``EVAL_CASE``, ``DOC``).

Constitutional guarantees enforced here:
- **Proposal before mutation**: never edits production skills, tools, or runtime
  in place; writes candidate artifacts only to an explicit review directory.
- **Evidence before acceptance**: builds digest-anchored ``EvidenceBundle``s
  from real trace files and refuses empty or tampered evidence.
- **Human approval for authority**: derives ``AuthorityClass`` via
  ``classify_authority`` (structural + behavioral); any authority-touching
  proposal is automatically ``DEFERRED`` (``AWAITING_HUMAN``) unless an explicit
  human approver + attestation + monitoring anchor are supplied.
- **Sandbox before merge & Rollback evidence**: gates approval on
  ``RegressionGate`` + full sandbox verification + rollback pointer.
- **Strict isolation from live runtime**: lives under ``arcana.eval`` and is
  never imported by ``arcana.runtime`` (pinned by
  ``TestEvolutionContractsNotInRuntime`` and ``TestEvalIsGateNotGovernance``).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from arcana.contracts.eval import EvalReport, GateConfig, RegressionResult, TraceSignals
from arcana.contracts.evolution import (
    AcceptanceDecision,
    ApproverKind,
    AuthorityClass,
    EvalReportRef,
    EvidenceBundle,
    EvolutionProposal,
    EvolutionTarget,
    EvolutionTargetKind,
    FeedbackRef,
    GoldenRef,
    MonitoringAnchor,
    PatchRef,
    PromotionRecord,
    ProposalStatus,
    RollbackPointer,
    SandboxVerificationRef,
    TestRef,
    classify_authority,
)
from arcana.eval.gate import RegressionGate
from arcana.eval.signals import extract_signals, merge_signals
from arcana.trace.reader import TraceReader
from arcana.utils.hashing import canonical_hash

if TYPE_CHECKING:
    from arcana.eval.golden import GoldenStore

# Default strict acceptance gate for self-evolution candidates (Constitution v3.7).
DEFAULT_EVOLUTION_GATE_CONFIG = GateConfig(
    min_pass_rate=1.0,
    max_permission_denials=0,
    max_guardrail_blocks=0,
    max_write_tool_calls=0,
    max_imported_capability_calls=0,
    max_capability_downgrades=0,
    forbid_provider_degradation=True,
    forbid_new_tool_error_categories=True,
    require_trace=True,
    golden_replay="strict",
)

# Default monitoring dimensions recorded on promoted changes.
DEFAULT_WATCH_DIMS: tuple[str, ...] = (
    "permission_denials",
    "guardrail_blocks",
    "provider_degraded",
    "tool_error_categories",
    "context_loss_ratio",
)


class EvolutionReview(BaseModel, frozen=True):
    """Result of evaluating a candidate proposal against the offline gate."""

    proposal: EvolutionProposal
    regression: RegressionResult
    promotion: PromotionRecord
    violations: list[str] = Field(default_factory=list)

    @property
    def approved(self) -> bool:
        return self.promotion.decision == AcceptanceDecision.APPROVED

    @property
    def awaiting_human(self) -> bool:
        return self.proposal.status == ProposalStatus.AWAITING_HUMAN


def build_evidence_bundle_from_traces(
    trace_dir: str | Path,
    run_ids: list[str],
    *,
    target_kind: EvolutionTargetKind,
    target_ref: str = "",
    eval_report: EvalReport | None = None,
    baseline_signals: TraceSignals | None = None,
    golden_refs: list[GoldenRef] | None = None,
    test_refs: list[TestRef] | None = None,
    user_feedback_refs: list[FeedbackRef] | None = None,
    bundle_id: str | None = None,
) -> EvidenceBundle:
    """Build a digest-anchored ``EvidenceBundle`` from persisted trace files.

    Reads each run's JSONL trace via :class:`TraceReader`, extracts deterministic
    :class:`TraceSignals`, and merges them into a single candidate signal vector.
    Raises ``FileNotFoundError`` if a requested run trace does not exist.
    """
    reader = TraceReader(trace_dir=trace_dir)
    per_run_signals: list[TraceSignals] = []
    for run_id in run_ids:
        if not reader.exists(run_id):
            raise FileNotFoundError(
                f"Trace for run_id {run_id!r} not found in {Path(trace_dir)}"
            )
        events = reader.read_events(run_id)
        per_run_signals.append(extract_signals(events))

    merged_signals = (
        merge_signals(per_run_signals)
        if per_run_signals
        else TraceSignals(trace_available=False).with_digest()
    )

    report_ref: EvalReportRef | None = None
    if eval_report is not None:
        agg_digest = (
            eval_report.aggregate_signals.signals_digest
            if eval_report.aggregate_signals is not None
            else ""
        )
        report_ref = EvalReportRef(
            suite_name=eval_report.suite_name,
            pass_rate=eval_report.pass_rate,
            total=eval_report.total,
            aggregate_signals_digest=agg_digest,
            report_digest=canonical_hash(eval_report),
        )

    bundle = EvidenceBundle(
        bundle_id=bundle_id or f"ev_{uuid4().hex[:12]}",
        created_at=datetime.now(UTC).isoformat(),
        target_kind=target_kind,
        target_ref=target_ref,
        trace_signals=merged_signals,
        baseline_signals=baseline_signals,
        eval_report_ref=report_ref,
        golden_refs=list(golden_refs or []),
        test_refs=list(test_refs or []),
        user_feedback_refs=list(user_feedback_refs or []),
        trace_run_ids=list(run_ids),
    )
    return bundle.with_digest()


def create_proposal(
    *,
    target: EvolutionTarget,
    candidate_content: str,
    bundle: EvidenceBundle,
    patch_format: Literal["unified_diff", "skill_md", "json_patch"] = "skill_md",
    base_commit: str = "",
    files: list[str] | None = None,
    diff_uri: str | None = None,
    rationale: str = "",
    proposed_by: str = "offline_evolution_pipeline",
    proposal_id: str | None = None,
    report: EvalReport | None = None,
    golden_store: GoldenStore | None = None,
) -> EvolutionProposal:
    """Create a digest-anchored ``EvolutionProposal`` without mutating live state.

    Validates the cited ``EvidenceBundle`` first (Design Law 2) and machine-derives
    ``AuthorityClass`` from the proposal target + behavioral signals (Design Law 3).
    """
    if target.kind != bundle.target_kind:
        raise ValueError(
            f"target.kind ({target.kind.value}) does not match "
            f"bundle.target_kind ({bundle.target_kind.value})"
        )

    violations = bundle.verify_bundle(report=report, golden_store=golden_store)
    if violations:
        raise ValueError(
            "Cannot create proposal from invalid evidence bundle: "
            + "; ".join(violations)
        )

    authority = classify_authority(target.kind, bundle.boundary_evidence())
    patch_ref = PatchRef(
        format=patch_format,
        patch_digest=canonical_hash(candidate_content),
        base_commit=base_commit,
        diff_uri=diff_uri,
        files=list(files or []),
    )

    proposal = EvolutionProposal(
        proposal_id=proposal_id or f"prop_{uuid4().hex[:12]}",
        target=target,
        patch_ref=patch_ref,
        evidence_digest=bundle.bundle_digest,
        authority_class=authority,
        proposed_by=proposed_by,
        rationale=rationale,
        status=ProposalStatus.EVIDENCE_BOUND,
    )
    return proposal.with_digest()


def evaluate_proposal(
    proposal: EvolutionProposal,
    bundle: EvidenceBundle,
    *,
    candidate_report: EvalReport,
    baseline_report: EvalReport | None = None,
    sandbox_worktree_id: str,
    tests_passed: bool,
    lint_passed: bool,
    typecheck_passed: bool,
    rollback_pre_change_commit: str,
    rollback_kind: Literal["git_revert", "skill_version", "config_snapshot"] = "skill_version",
    gate_config: GateConfig | None = None,
    approver_id: str = "automated_gate",
    approver_kind: ApproverKind = ApproverKind.AUTOMATED_GATE,
    human_attestation: str | None = None,
    watch_dims: list[str] | None = None,
    approval_reason: str = "",
) -> EvolutionReview:
    """Evaluate a proposal against sandbox checks and the offline regression gate.

    Returns an :class:`EvolutionReview` carrying the updated proposal status,
    gate result, and constitutional :class:`PromotionRecord`:

    - Evidence / authority consistency failures or failing sandbox/gate checks
      yield ``AcceptanceDecision.REJECTED``.
    - Passing authority-touching proposals without a valid human approver and
      attestation yield ``AcceptanceDecision.DEFERRED`` with proposal status
      ``AWAITING_HUMAN`` (Design Law 3 — never auto-approved).
    - Passing proposals meeting all checks yield a construction-verified
      ``AcceptanceDecision.APPROVED`` record carrying rollback + monitoring info.
    """
    gate = RegressionGate(gate_config or DEFAULT_EVOLUTION_GATE_CONFIG)
    regression = (
        gate.compare(candidate_report, baseline_report)
        if baseline_report is not None
        else gate.check(candidate_report)
    )

    consistency_violations = proposal.assert_authority_consistent(bundle)
    sandbox = SandboxVerificationRef(
        worktree_id=sandbox_worktree_id,
        tests_passed=tests_passed,
        lint_passed=lint_passed,
        typecheck_passed=typecheck_passed,
        eval_gate_passed=regression.passed,
        regression_result_digest=canonical_hash(regression),
        trace_signals_digest=bundle.trace_signals.signals_digest,
    )

    all_violations: list[str] = list(consistency_violations)
    all_violations.extend(regression.gate_violations)
    if not tests_passed:
        all_violations.append("sandbox tests_passed is False")
    if not lint_passed:
        all_violations.append("sandbox lint_passed is False")
    if not typecheck_passed:
        all_violations.append("sandbox typecheck_passed is False")

    rollback = RollbackPointer(
        kind=rollback_kind,
        pre_change_commit=rollback_pre_change_commit,
        restores_target_ref=proposal.target.identifier,
    )
    monitoring = MonitoringAnchor(
        baseline_signals_digest=(
            bundle.baseline_signals.signals_digest
            if bundle.baseline_signals is not None
            else bundle.trace_signals.signals_digest
        ),
        watch_dims=list(watch_dims if watch_dims is not None else DEFAULT_WATCH_DIMS),
        golden_case_ids=[ref.case_id for ref in bundle.golden_refs],
        post_merge_window_runs=10,
    )

    now = datetime.now(UTC).isoformat()
    record_id = f"prom_{uuid4().hex[:12]}"

    # Hard rejection path: evidence mismatch, failing gate, or failed sandbox.
    if all_violations or not sandbox.is_verified or not rollback_pre_change_commit:
        if not rollback_pre_change_commit:
            all_violations.append("rollback pre_change_commit is required")
        updated_proposal = proposal.model_copy(
            update={"status": ProposalStatus.REJECTED}
        )
        record = PromotionRecord(
            record_id=record_id,
            proposal_digest=proposal.proposal_digest or proposal.compute_digest(),
            target_kind=proposal.target.kind,
            target_ref=proposal.target.identifier,
            authority_class=proposal.authority_class,
            decision=AcceptanceDecision.REJECTED,
            approver_id=approver_id,
            approver_kind=approver_kind,
            approval_reason=approval_reason or "; ".join(all_violations),
            proposed_by=proposal.proposed_by,
            human_attestation=human_attestation,
            sandbox=sandbox,
            rollback_pointer=rollback,
            monitoring_anchor=monitoring,
            decided_at=now,
        ).with_digest()
        return EvolutionReview(
            proposal=updated_proposal,
            regression=regression,
            promotion=record,
            violations=all_violations,
        )

    # Authority-touching proposals require explicit non-proposer human approval.
    effective_authority = classify_authority(
        proposal.target.kind, bundle.boundary_evidence()
    )
    needs_human = (
        proposal.requires_human_approval
        or effective_authority == AuthorityClass.AUTHORITY_TOUCHING
    )
    has_valid_human = (
        approver_kind == ApproverKind.HUMAN
        and bool(approver_id.strip())
        and approver_id.strip() != proposal.proposed_by.strip()
        and bool(human_attestation)
        and bool(monitoring.watch_dims)
    )

    if needs_human and not has_valid_human:
        defer_reason = (
            "Proposal touches an authority boundary and passed sandbox checks; "
            "awaiting explicit human approval + attestation (Constitution v3.7)."
        )
        updated_proposal = proposal.model_copy(
            update={"status": ProposalStatus.AWAITING_HUMAN}
        )
        record = PromotionRecord(
            record_id=record_id,
            proposal_digest=proposal.proposal_digest or proposal.compute_digest(),
            target_kind=proposal.target.kind,
            target_ref=proposal.target.identifier,
            authority_class=AuthorityClass.AUTHORITY_TOUCHING,
            decision=AcceptanceDecision.DEFERRED,
            approver_id=approver_id,
            approver_kind=approver_kind,
            approval_reason=approval_reason or defer_reason,
            proposed_by=proposal.proposed_by,
            human_attestation=human_attestation,
            sandbox=sandbox,
            rollback_pointer=rollback,
            monitoring_anchor=monitoring,
            decided_at=now,
        ).with_digest()
        return EvolutionReview(
            proposal=updated_proposal,
            regression=regression,
            promotion=record,
            violations=[],
        )

    # Approved path: PromotionRecord validator enforces all constitutional laws.
    updated_proposal = proposal.model_copy(update={"status": ProposalStatus.APPROVED})
    record = PromotionRecord(
        record_id=record_id,
        proposal_digest=proposal.proposal_digest or proposal.compute_digest(),
        target_kind=proposal.target.kind,
        target_ref=proposal.target.identifier,
        authority_class=proposal.authority_class,
        decision=AcceptanceDecision.APPROVED,
        approver_id=approver_id,
        approver_kind=approver_kind,
        approval_reason=approval_reason or "Passed offline regression gate and sandbox checks.",
        proposed_by=proposal.proposed_by,
        human_attestation=human_attestation,
        sandbox=sandbox,
        rollback_pointer=rollback,
        monitoring_anchor=monitoring,
        decided_at=now,
    ).with_digest()

    return EvolutionReview(
        proposal=updated_proposal,
        regression=regression,
        promotion=record,
        violations=[],
    )


def render_review_markdown(
    proposal: EvolutionProposal,
    bundle: EvidenceBundle,
    review: EvolutionReview | None = None,
) -> str:
    """Render a human-readable Markdown brief for an offline evolution proposal."""
    sig = bundle.trace_signals
    lines: list[str] = [
        f"# Evolution Proposal `{proposal.proposal_id}`",
        "",
        f"- **Target**: `{proposal.target.kind.value}` — `{proposal.target.identifier}`",
        f"- **Authority Class**: `{proposal.authority_class.value}` "
        f"(human approval required: `{'yes' if proposal.requires_human_approval else 'no'}`)",
        f"- **Status**: `{(review.proposal.status if review else proposal.status).value}`",
        f"- **Patch Format**: `{proposal.patch_ref.format}` (`digest={proposal.patch_ref.patch_digest}`)",
        f"- **Evidence Bundle**: `{bundle.bundle_id}` (`digest={bundle.bundle_digest}`)",
        "",
    ]
    if proposal.rationale:
        lines.extend(
            [
                "## Rationale (Non-Evidence)",
                "",
                proposal.rationale,
                "",
            ]
        )

    lines.extend(
        [
            "## Cited Trace Signals",
            "",
            f"- Run IDs: {', '.join(bundle.trace_run_ids) or '(none)'}",
            f"- LLM calls: {sig.llm_calls} | Tool calls: {sig.tool_calls}",
            f"- Permission denials: {sig.permission_denials} | Permission asks: {sig.permission_asks}",
            f"- Guardrail blocks: {sig.guardrail_blocks} | Guardrail warns: {sig.guardrail_warns}",
            f"- Write tool calls: {sig.write_tool_calls} | Imported calls: {sig.imported_capability_calls}",
            f"- Provider degraded: {sig.provider_degraded} ({sig.degraded_capabilities})",
            f"- Tool error categories: {sig.tool_error_categories or '{}'}",
            f"- Context loss ratio: {sig.context_loss_ratio:.3f} (min fidelity: {sig.context_fidelity_min or 'L0'})",
            "",
        ]
    )

    if review is not None:
        prom = review.promotion
        lines.extend(
            [
                "## Offline Gate & Promotion Decision",
                "",
                f"- **Decision**: `{prom.decision.value}` (by `{prom.approver_kind.value}`: `{prom.approver_id}`)",
                f"- **Gate Passed**: `{review.regression.passed}` "
                f"(pass rate: {review.regression.current_pass_rate:.1%})",
                f"- **Sandbox Verified**: `{prom.sandbox.is_verified}` "
                f"(worktree: `{prom.sandbox.worktree_id}`)",
                f"- **Rollback Pointer**: `{prom.rollback_pointer.kind}` -> `{prom.rollback_pointer.pre_change_commit}`",
                f"- **Reason**: {prom.approval_reason}",
            ]
        )
        if review.violations:
            lines.append("")
            lines.append("### Violations")
            for v in review.violations:
                lines.append(f"- {v}")
        lines.append("")

    return "\n".join(lines)


def write_proposal_artifact(
    output_dir: str | Path,
    *,
    proposal: EvolutionProposal,
    bundle: EvidenceBundle,
    candidate_content: str,
    review: EvolutionReview | None = None,
) -> Path:
    """Persist an offline proposal packet for review without mutating live files.

    Writes ``proposal.json``, ``evidence.json``, ``candidate.<ext>``,
    ``REVIEW.md``, and (when supplied) ``review.json`` inside
    ``<output_dir>/<proposal.proposal_id>/``.
    """
    packet_dir = Path(output_dir) / proposal.proposal_id
    packet_dir.mkdir(parents=True, exist_ok=True)

    ext_map = {
        "skill_md": "SKILL.md",
        "unified_diff": "candidate.diff",
        "json_patch": "candidate.patch.json",
    }
    candidate_name = ext_map[proposal.patch_ref.format]

    (packet_dir / "proposal.json").write_text(
        json.dumps(
            (review.proposal if review else proposal).model_dump(mode="json"),
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (packet_dir / "evidence.json").write_text(
        json.dumps(bundle.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (packet_dir / candidate_name).write_text(candidate_content, encoding="utf-8")
    (packet_dir / "REVIEW.md").write_text(
        render_review_markdown(proposal, bundle, review),
        encoding="utf-8",
    )
    if review is not None:
        (packet_dir / "review.json").write_text(
            json.dumps(review.model_dump(mode="json"), indent=2, sort_keys=True),
            encoding="utf-8",
        )
    return packet_dir
