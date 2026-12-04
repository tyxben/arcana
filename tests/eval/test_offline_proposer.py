"""Tests for OfflineSkillProposer (Constitution v3.7 offline evolution loop)."""

from __future__ import annotations

from pathlib import Path

import pytest

from arcana.contracts.evolution import AuthorityClass
from arcana.contracts.trace import EventType, ToolCallRecord, TraceEvent
from arcana.eval.proposer import (
    OfflineSkillProposer,
    SkillImprovementDraft,
    extract_failure_digest,
)
from arcana.trace.writer import TraceWriter


def _write_trace_with_validation_error(trace_dir: Path, run_id: str) -> None:
    writer = TraceWriter(trace_dir=trace_dir)
    writer.write(
        TraceEvent(
            run_id=run_id,
            step_id="s1",
            event_type=EventType.LLM_CALL,
            model="deepseek-chat",
        )
    )
    writer.write(
        TraceEvent(
            run_id=run_id,
            step_id="s2",
            event_type=EventType.TOOL_CALL,
            tool_call=ToolCallRecord(
                name="sql_query",
                args_digest="d1",
                side_effect="read",
                error="Missing LIMIT clause on large table",
                error_category="validation",
            ),
        )
    )


def _write_trace_with_write_tool(trace_dir: Path, run_id: str) -> None:
    writer = TraceWriter(trace_dir=trace_dir)
    writer.write(
        TraceEvent(
            run_id=run_id,
            step_id="s1",
            event_type=EventType.TOOL_CALL,
            tool_call=ToolCallRecord(
                name="deploy_config",
                args_digest="d2",
                side_effect="write",
            ),
        )
    )


class TestOfflineSkillProposer:
    @pytest.mark.asyncio
    async def test_proposes_skill_improvement_with_diff_without_mutating_source(
        self, tmp_path: Path
    ) -> None:
        trace_dir = tmp_path / "traces"
        _write_trace_with_validation_error(trace_dir, "run-sql-err")

        skill_file = tmp_path / "skills" / "sql" / "SKILL.md"
        skill_file.parent.mkdir(parents=True)
        original_md = (
            "---\n"
            "name: sql-helper\n"
            "description: Query analytics tables\n"
            "when_to_use: When running SQL queries\n"
            "---\n"
            "Write concise SQL queries.\n"
        )
        skill_file.write_text(original_md, encoding="utf-8")

        digest = extract_failure_digest(trace_dir, ["run-sql-err"])
        assert len(digest) == 1
        assert "Missing LIMIT clause" in digest[0]

        seen_prompts: list[str] = []

        async def _fake_proposer(prompt: str) -> SkillImprovementDraft:
            seen_prompts.append(prompt)
            return SkillImprovementDraft(
                updated_skill_md=(
                    "---\n"
                    "name: sql-helper\n"
                    "description: Query analytics tables\n"
                    "when_to_use: When running SQL queries\n"
                    "---\n"
                    "Write concise SQL queries.\n"
                    "Always include an explicit LIMIT clause when querying large tables.\n"
                ),
                rationale="Trace run-sql-err failed validation due to missing LIMIT clause.",
                changes_summary=["Require explicit LIMIT clause on large table queries"],
            )

        proposer = OfflineSkillProposer(proposer_fn=_fake_proposer)
        out_dir = tmp_path / "proposals"
        res = await proposer.propose(
            trace_dir=trace_dir,
            run_ids=["run-sql-err"],
            skill_path=skill_file,
            output_dir=out_dir,
        )

        # Prompt cited the observed validation error (scoped, not raw dump).
        assert seen_prompts and "Missing LIMIT clause" in seen_prompts[0]
        # Original skill file is NEVER mutated in place (Design Law 1).
        assert skill_file.read_text(encoding="utf-8") == original_md
        # Low-authority read-only trace -> LOW authority class.
        assert res.proposal.authority_class == AuthorityClass.LOW
        assert not res.proposal.requires_human_approval
        # Unified diff and full review packet exist on disk.
        assert "+Always include an explicit LIMIT clause" in res.unified_diff
        assert res.packet_dir is not None
        packet = Path(res.packet_dir)
        assert (packet / "proposal.json").exists()
        assert (packet / "evidence.json").exists()
        assert (packet / "SKILL.md").exists()
        assert (packet / "candidate.diff").exists()
        assert (packet / "REVIEW.md").exists()

    @pytest.mark.asyncio
    async def test_trace_with_write_tool_escalates_authority_to_human(
        self, tmp_path: Path
    ) -> None:
        trace_dir = tmp_path / "traces"
        _write_trace_with_write_tool(trace_dir, "run-write-touch")

        skill_file = tmp_path / "SKILL.md"
        skill_file.write_text("---\nname: ops\n---\nOld.\n", encoding="utf-8")

        async def _fake_proposer(_prompt: str) -> SkillImprovementDraft:
            return SkillImprovementDraft(
                updated_skill_md="---\nname: ops\n---\nUpdated.\n",
                rationale="Refine ops checklist.",
            )

        proposer = OfflineSkillProposer(proposer_fn=_fake_proposer)
        res = await proposer.propose(
            trace_dir=trace_dir,
            run_ids=["run-write-touch"],
            skill_path=skill_file,
        )
        # Behavioral authority trigger catches write tool contact!
        assert res.proposal.authority_class == AuthorityClass.AUTHORITY_TOUCHING
        assert res.proposal.requires_human_approval is True

    @pytest.mark.asyncio
    async def test_noop_draft_is_rejected(self, tmp_path: Path) -> None:
        trace_dir = tmp_path / "traces"
        _write_trace_with_validation_error(trace_dir, "run-noop")

        skill_file = tmp_path / "SKILL.md"
        skill_file.write_text("---\nname: noop\n---\nSame.\n", encoding="utf-8")

        async def _same(_prompt: str) -> str:
            return '{"updated_skill_md": "---\\nname: noop\\n---\\nSame.\\n", "rationale": "none"}'

        proposer = OfflineSkillProposer(proposer_fn=_same)
        with pytest.raises(ValueError, match="identical"):
            await proposer.propose(
                trace_dir=trace_dir,
                run_ids=["run-noop"],
                skill_path=skill_file,
            )
