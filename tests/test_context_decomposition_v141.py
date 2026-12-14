"""Unit & architecture boundary tests for v1.4.1 WorkingSetBuilder decomposition."""

from __future__ import annotations

import ast
import logging
from pathlib import Path

from arcana.context import builder, compression, skill_injection
from arcana.context.builder import (
    _LLM_COMPRESSION_THRESHOLD,
    CompactionOp,
    WorkingSetBuilder,
    _content_text,
    _extract_keywords,
    _validate_summary_turn_refs,
    estimate_tokens,
)
from arcana.contracts.context import ContextStrategy, TokenBudget
from arcana.contracts.llm import Message, MessageRole, ToolCallRequest
from arcana.contracts.skill import SkillRegistry, SkillSpec
from arcana.utils import tokens


def _make_skill(
    name: str,
    *,
    body: str = "Follow the checklist.",
    when_to_use: str = "code review patch",
    invocation_mode: str = "auto",
    scope: str = "project",
    source_path: str | None = None,
) -> SkillSpec:
    return SkillSpec(
        name=name,
        description=f"Skill {name}",
        body=body,
        when_to_use=when_to_use,
        source_path=source_path or f"/skills/{name}/SKILL.md",
        scope=scope,  # type: ignore[arg-type]
        invocation_mode=invocation_mode,  # type: ignore[arg-type]
        token_estimate=20,
        digest="0123456789abcdef",
    )


class TestBackwardCompatibleExportsAndAttributes:
    def test_module_reexports_preserve_exact_identity(self) -> None:
        assert estimate_tokens is tokens.estimate_tokens
        assert _content_text is tokens._content_text
        assert CompactionOp is compression.CompactionOp
        assert _validate_summary_turn_refs is compression._validate_summary_turn_refs
        assert _extract_keywords is compression._extract_keywords
        assert _LLM_COMPRESSION_THRESHOLD == compression._LLM_COMPRESSION_THRESHOLD

    def test_working_set_builder_preserves_internal_methods_and_attrs(self) -> None:
        wsb = WorkingSetBuilder(identity="System prompt", goal="analyze logs")

        expected_methods = (
            "export_compactions",
            "restore_compactions",
            "_apply_committed_compactions",
            "_prune_stale_tool_results",
            "_make_decisions",
            "_resolve_strategy_name",
            "_build_context_report",
            "_aggressive_truncate",
            "_aggressive_truncate_per_index",
            "_msg_role",
            "_align_tail_start",
            "_group_atomic_units",
            "_apply_fidelity",
            "_relevance_score",
            "_compress_with_relevance",
            "_acompress_with_relevance",
            "_compress_with_llm",
            "set_explicit_skills",
            "_skill_messages",
            "_skill_token_total",
            "_apply_skills",
            "_record_skill_accounting",
            "_apply_context_injections",
        )
        for name in expected_methods:
            assert callable(getattr(wsb, name)), f"Missing method: {name}"

        expected_attrs = (
            "_compactions",
            "_committed_prune_boundary",
            "_last_invalid_summary_refs",
            "_last_skill_selections",
            "_last_compression_usage",
            "_memory_injected",
            "last_decision",
            "last_report",
        )
        for attr in expected_attrs:
            assert hasattr(wsb, attr), f"Missing attribute: {attr}"


class TestCompressionModuleHelpers:
    def test_compaction_serialization_and_invalidation(self) -> None:
        op = CompactionOp(
            start_index=1,
            end_index=4,
            summary_content="Summary of turns 1-2",
            turns_covered=[1, 2],
            created_at_turn=3,
        )
        raw = compression.serialize_compactions([op], committed_prune_boundary=6)
        ops, boundary = compression.deserialize_compactions(raw)
        assert ops == [op]
        assert boundary == 6

        # Malformed/bool boundary is ignored safely
        ops2, boundary2 = compression.deserialize_compactions(
            {"ops": [{"bad": 1}], "committed_prune_boundary": True}
        )
        assert ops2 == []
        assert boundary2 is None

        # Applying compaction whose end_index exceeds message length signals invalidation
        short_msgs = [
            Message(role=MessageRole.SYSTEM, content="sys"),
            Message(role=MessageRole.USER, content="hi"),
        ]
        projected, offset, shadowed, invalidated = compression.apply_committed_compactions(
            [op], short_msgs
        )
        assert invalidated is True
        assert projected is short_msgs
        assert offset == 0
        assert shadowed == 0

    def test_align_tail_start_and_group_atomic_units(self) -> None:
        msgs = [
            Message(role=MessageRole.SYSTEM, content="sys"),
            Message(role=MessageRole.USER, content="q1"),
            Message(
                role=MessageRole.ASSISTANT,
                content=None,
                tool_calls=[ToolCallRequest(id="c1", name="read", arguments="{}")],
            ),
            Message(role=MessageRole.TOOL, content="result1", tool_call_id="c1"),
            Message(role=MessageRole.ASSISTANT, content="done"),
        ]
        # Splitting right on the tool result pulls its owning assistant call into tail
        assert compression.align_tail_start(msgs, keep_head=1, tail_start_idx=3) == 2
        assert WorkingSetBuilder._align_tail_start(msgs, 1, 3) == 2
        assert compression.group_atomic_units(msgs[1:]) == [[0], [1, 2], [3]]

    def test_build_llm_compression_request_switches_on_tool_blocks(self) -> None:
        strategy = ContextStrategy(prefix_cache_compaction=True)
        plain_prefix = [
            Message(role=MessageRole.SYSTEM, content="sys"),
            Message(role=MessageRole.USER, content="hello"),
            Message(role=MessageRole.ASSISTANT, content="world"),
        ]
        req_prefix, _ = compression.build_llm_compression_request(
            plain_prefix[1:],
            budget_tokens=400,
            goal="finish task",
            strategy=strategy,
            valid_turns={1, 2},
            prefix_messages=plain_prefix,
        )
        # Same-prefix mode replays prefix messages plus trailing user compaction prompt
        assert len(req_prefix.messages) == 4
        assert req_prefix.messages[:3] == plain_prefix

        tool_prefix = [
            *plain_prefix,
            Message(
                role=MessageRole.ASSISTANT,
                content=None,
                tool_calls=[ToolCallRequest(id="c1", name="ls", arguments="{}")],
            ),
            Message(role=MessageRole.TOOL, content="file.py", tool_call_id="c1"),
        ]
        req_standalone, _ = compression.build_llm_compression_request(
            tool_prefix[1:],
            budget_tokens=400,
            goal="finish task",
            strategy=strategy,
            valid_turns={1, 2},
            prefix_messages=tool_prefix,
        )
        # Tool blocks force standalone 2-message summarizer
        assert len(req_standalone.messages) == 2
        assert req_standalone.messages[0].role == MessageRole.SYSTEM

    def test_format_llm_summary_validates_citations_and_truncates(self) -> None:
        formatted, invalid = compression.format_llm_summary(
            "- Kept fact (t2)\n- Hallucinated fact (t99)",
            budget_tokens=500,
            valid_turns={1, 2},
            recall_enabled=True,
        )
        assert invalid == ["t99"]
        assert "(t2)" in formatted
        assert "(t99)" not in formatted
        assert "recall(turn=N)" in formatted
        assert "turns=1-2" in formatted


class TestSkillInjectionAndConflictDetection:
    def test_detect_skill_name_conflicts_warns_without_mutating(self, caplog) -> None:
        s1 = _make_skill("review", scope="user", source_path="/user/review/SKILL.md")
        s2 = _make_skill("Review", scope="project", source_path="/proj/Review/SKILL.md")
        s3 = _make_skill("lint", scope="project", source_path="/proj/lint/SKILL.md")

        with caplog.at_level(logging.WARNING, logger="arcana.context.skill_injection"):
            conflicts = skill_injection.detect_skill_name_conflicts([s1, s2, s3])

        assert conflicts == ["review"]
        assert any("collision" in r.message.lower() and "review" in r.message.lower() for r in caplog.records)

    def test_no_warning_when_active_skills_are_unique(self, caplog) -> None:
        s1 = _make_skill("review")
        s2 = _make_skill("lint")

        with caplog.at_level(logging.WARNING, logger="arcana.context.skill_injection"):
            conflicts = skill_injection.detect_skill_name_conflicts([s1, s2])

        assert conflicts == []
        assert not caplog.records

    def test_builder_warns_on_case_colliding_skills_without_changing_return_value(
        self, caplog
    ) -> None:
        s1 = _make_skill("review", body="User review guide.", scope="user")
        s2 = _make_skill("Review", body="Project review guide.", scope="project")
        registry = SkillRegistry([s1, s2])
        wsb = WorkingSetBuilder(
            identity="You are helpful.",
            token_budget=TokenBudget(total_window=4000),
            goal="code review patch",
            skill_registry=registry,
            max_skills=3,
        )
        msgs = [
            Message(role=MessageRole.SYSTEM, content="You are helpful."),
            Message(role=MessageRole.USER, content="code review patch"),
        ]

        with caplog.at_level(logging.WARNING, logger="arcana.context.skill_injection"):
            curated = wsb.build_conversation_context(msgs)

        # Both skills remain injected (zero return value change), while warning is logged
        assert len(curated) == 4
        assert wsb.last_decision is not None
        assert sorted(s.name for s in wsb.last_decision.skill_selections) == [
            "Review",
            "review",
        ]
        assert any("collision" in r.message.lower() for r in caplog.records)

    def test_select_skill_messages_respects_optional_token_budget(self) -> None:
        small = _make_skill("alpha", body="short", when_to_use="alpha beta")
        huge = _make_skill("beta", body="x" * 2000, when_to_use="alpha beta")
        registry = SkillRegistry([small, huge])

        # First compute small's exact token cost, then cap budget just above small
        all_msgs, _ = skill_injection.select_skill_messages(
            registry,
            goal="alpha beta",
            explicit_skills=[],
            max_skills=2,
        )
        assert len(all_msgs) == 2
        small_tokens = all_msgs[0].token_count

        capped_msgs, capped_recs = skill_injection.select_skill_messages(
            registry,
            goal="alpha beta",
            explicit_skills=[],
            max_skills=2,
            token_budget=small_tokens + 5,
        )
        assert len(capped_msgs) == 1
        assert [r.name for r in capped_recs] == ["alpha"]


class TestContextPackageArchitectureBoundaries:
    def test_context_package_never_imports_forbidden_layers(self) -> None:
        context_dir = Path(builder.__file__).resolve().parent
        forbidden = {"runtime_core", "_session", "_chat_session", "sdk", "eval", "runtime"}
        violations: list[str] = []

        for py_file in sorted(context_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    if node.module == "arcana":
                        for alias in node.names:
                            if alias.name in forbidden:
                                violations.append(
                                    f"{py_file.name}:{node.lineno} imports arcana.{alias.name}"
                                )
                    elif node.module.startswith("arcana."):
                        top = node.module.split(".")[1]
                        if top in forbidden:
                            violations.append(
                                f"{py_file.name}:{node.lineno} imports {node.module}"
                            )
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("arcana."):
                            top = alias.name.split(".")[1]
                            if top in forbidden:
                                violations.append(
                                    f"{py_file.name}:{node.lineno} imports {alias.name}"
                                )

        assert not violations, "Context package boundary violations:\n" + "\n".join(violations)
