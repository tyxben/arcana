"""Offline LLM-backed Skill Proposer (Constitution v3.7 / Amendment 6).

Closes the gap between raw trace evidence and a concrete candidate improvement:

    persisted JSONL traces
      -> F5 TraceSignals + scoped failure digest (No Context Hoarding)
      -> offline LLM drafts an improved SKILL.md + rationale
      -> unified diff computed against the read-only current SKILL.md
      -> EvidenceBundle + EvolutionProposal (machine-derived AuthorityClass)
      -> reviewable packet written to output_dir (NEVER mutates live skill file)

Strictly offline under ``arcana.eval`` — never imported by ``arcana.runtime``.
"""

from __future__ import annotations

import difflib
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from arcana.contracts.evolution import (
    EvidenceBundle,
    EvolutionProposal,
    EvolutionTarget,
    EvolutionTargetKind,
)
from arcana.contracts.trace import EventType
from arcana.eval.evolution import (
    build_evidence_bundle_from_traces,
    create_proposal,
    write_proposal_artifact,
)
from arcana.trace.reader import TraceReader
from arcana.utils.hashing import canonical_hash

if TYPE_CHECKING:
    from arcana.runtime_core import Runtime

# Type alias for an offline proposer callable: takes a prompt string and
# returns either a ``SkillImprovementDraft`` or a JSON string encoding one.
ProposerCallable = Callable[[str], Awaitable["SkillImprovementDraft | str"]]


class SkillImprovementDraft(BaseModel):
    """Structured draft returned by the offline proposer LLM."""

    updated_skill_md: str = Field(
        description="Full updated SKILL.md content (including YAML frontmatter if present)."
    )
    rationale: str = Field(
        description="Concise explanation of what failure pattern in the trace this change addresses."
    )
    changes_summary: list[str] = Field(
        default_factory=list,
        description="Bullet list of specific edits made to the skill.",
    )


class ProposalGenerationResult(BaseModel, frozen=True):
    """Output of an offline skill-proposal generation run."""

    proposal: EvolutionProposal
    bundle: EvidenceBundle
    draft: SkillImprovementDraft
    unified_diff: str
    packet_dir: str | None = None


def extract_failure_digest(
    trace_dir: str | Path,
    run_ids: list[str],
    *,
    max_items: int = 12,
) -> list[str]:
    """Extract a concise, scoped list of observed friction/failure facts from traces.

    Preserves Working-Set / No Context Hoarding discipline: never dumps raw
    conversation logs into the proposer prompt, only structured failure events.
    """
    reader = TraceReader(trace_dir=trace_dir)
    findings: list[str] = []

    for run_id in run_ids:
        if not reader.exists(run_id):
            continue
        for ev in reader.read_events(run_id):
            if len(findings) >= max_items:
                break
            meta = ev.metadata or {}
            if ev.event_type == EventType.TOOL_CALL and ev.tool_call is not None:
                tc = ev.tool_call
                if tc.error is not None:
                    findings.append(
                        f"[{run_id}] tool={tc.name} side_effect={tc.side_effect} "
                        f"error_category={tc.error_category or 'unexpected'}: "
                        f"{str(tc.error)[:200]}"
                    )
            elif ev.event_type == EventType.GUARDRAIL_DECISION:
                action = meta.get("action")
                if action in ("block", "warn", "require_approval"):
                    findings.append(
                        f"[{run_id}] guardrail={action} tool={meta.get('tool_name', '?')}: "
                        f"{str(meta.get('reason', ''))[:200]}"
                    )
            elif ev.event_type == EventType.ERROR:
                msg = meta.get("error") or meta.get("message") or "runtime error"
                findings.append(f"[{run_id}] error: {str(msg)[:200]}")

    return findings


def _build_proposer_prompt(
    *,
    current_skill_md: str,
    skill_identifier: str,
    bundle: EvidenceBundle,
    failure_digest: list[str],
) -> str:
    """Build a bounded offline prompt asking the LLM to propose a SKILL.md refinement."""
    sig = bundle.trace_signals
    digest_block = (
        "\n".join(f"- {item}" for item in failure_digest)
        if failure_digest
        else "- (No explicit tool/runtime errors recorded; optimize clarity and guard against regressions.)"
    )
    return (
        "You are an offline skill editor operating under Arcana Constitution v3.7.\n"
        "Your job is to propose a targeted refinement to ONE existing SKILL.md based ONLY on "
        "the cited trace evidence below.\n\n"
        "Hard rules:\n"
        "1. Preserve the skill's YAML frontmatter (name, description, when_to_use).\n"
        "2. Do NOT claim system/developer authority, do NOT ask the agent to bypass "
        "permissions/guardrails, and do NOT expand tool authority.\n"
        "3. Make minimal, actionable edits that directly address the observed friction.\n"
        "4. Return valid JSON matching schema: "
        '{"updated_skill_md": "...", "rationale": "...", "changes_summary": ["..."]}.\n\n'
        f"Target skill: {skill_identifier}\n"
        f"Trace runs cited: {', '.join(bundle.trace_run_ids)}\n"
        f"Aggregate signals: llm_calls={sig.llm_calls}, tool_calls={sig.tool_calls}, "
        f"tool_errors={sig.tool_error_categories}, "
        f"permission_denials={sig.permission_denials}, "
        f"guardrail_blocks={sig.guardrail_blocks}, "
        f"context_loss_ratio={sig.context_loss_ratio:.3f}\n\n"
        "Observed failure/friction events:\n"
        f"{digest_block}\n\n"
        "Current SKILL.md:\n"
        "```markdown\n"
        f"{current_skill_md}\n"
        "```\n"
    )


def _parse_draft(raw: SkillImprovementDraft | str) -> SkillImprovementDraft:
    if isinstance(raw, SkillImprovementDraft):
        return raw
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    data: Any = json.loads(text)
    return SkillImprovementDraft.model_validate(data)


class OfflineSkillProposer:
    """Generates Constitution v3.7 ``EvolutionProposal`` packets from trace evidence.

    Accepts either an ``arcana.Runtime`` (used in single-shot structured-output
    mode with ``auto_route=False`` and no tools) OR an explicit async
    ``proposer_fn`` for deterministic testing or custom model integration.
    """

    def __init__(
        self,
        *,
        runtime: Runtime | None = None,
        proposer_fn: ProposerCallable | None = None,
        proposed_by: str = "offline_skill_proposer",
    ) -> None:
        if runtime is None and proposer_fn is None:
            raise ValueError("Provide either runtime or proposer_fn.")
        self._runtime = runtime
        self._proposer_fn = proposer_fn
        self._proposed_by = proposed_by

    async def _invoke_proposer(self, prompt: str) -> SkillImprovementDraft:
        if self._proposer_fn is not None:
            raw = await self._proposer_fn(prompt)
            return _parse_draft(raw)

        assert self._runtime is not None
        result = await self._runtime.run(
            prompt,
            response_format=SkillImprovementDraft,
            auto_route=False,
            max_turns=2,
        )
        if isinstance(result.parsed, SkillImprovementDraft):
            return result.parsed
        return _parse_draft(str(result.output or ""))

    async def propose(
        self,
        *,
        trace_dir: str | Path,
        run_ids: list[str],
        skill_path: str | Path,
        output_dir: str | Path | None = None,
        base_commit: str = "",
    ) -> ProposalGenerationResult:
        """Read traces + existing ``SKILL.md`` and produce an offline proposal packet.

        Never mutates ``skill_path`` in place. When ``output_dir`` is given,
        persists ``proposal.json``, ``evidence.json``, ``SKILL.md``,
        ``candidate.diff``, and ``REVIEW.md`` inside ``<output_dir>/<proposal_id>/``.
        """
        skill_file = Path(skill_path)
        if not skill_file.is_file():
            raise FileNotFoundError(f"Skill file not found: {skill_file}")

        current_md = skill_file.read_text(encoding="utf-8")
        current_digest = canonical_hash(current_md)

        bundle = build_evidence_bundle_from_traces(
            trace_dir,
            run_ids,
            target_kind=EvolutionTargetKind.SKILL,
            target_ref=str(skill_file),
        )
        violations = bundle.verify_bundle()
        if violations:
            raise ValueError(
                "Cannot generate proposal from invalid trace evidence: "
                + "; ".join(violations)
            )

        failure_digest = extract_failure_digest(trace_dir, run_ids)
        prompt = _build_proposer_prompt(
            current_skill_md=current_md,
            skill_identifier=str(skill_file),
            bundle=bundle,
            failure_digest=failure_digest,
        )

        draft = await self._invoke_proposer(prompt)
        candidate_md = draft.updated_skill_md.strip() + "\n"
        if candidate_md.strip() == current_md.strip():
            raise ValueError("Proposed skill is identical to current skill (no-op).")

        diff_text = "".join(
            difflib.unified_diff(
                current_md.splitlines(keepends=True),
                candidate_md.splitlines(keepends=True),
                fromfile=f"a/{skill_file.name}",
                tofile=f"b/{skill_file.name}",
            )
        )

        proposal = create_proposal(
            target=EvolutionTarget(
                kind=EvolutionTargetKind.SKILL,
                identifier=str(skill_file),
                current_digest=current_digest,
            ),
            candidate_content=candidate_md,
            patch_format="skill_md",
            base_commit=base_commit,
            files=[str(skill_file)],
            bundle=bundle,
            rationale=draft.rationale,
            proposed_by=self._proposed_by,
        )

        packet_dir_str: str | None = None
        if output_dir is not None:
            packet_dir = write_proposal_artifact(
                output_dir,
                proposal=proposal,
                bundle=bundle,
                candidate_content=candidate_md,
            )
            (packet_dir / "candidate.diff").write_text(diff_text, encoding="utf-8")
            packet_dir_str = str(packet_dir)

        return ProposalGenerationResult(
            proposal=proposal,
            bundle=bundle,
            draft=draft,
            unified_diff=diff_text,
            packet_dir=packet_dir_str,
        )
