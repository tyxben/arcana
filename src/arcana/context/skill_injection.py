"""Skill selection, conflict detection, and budget-capped context injection.

Internal module extracted from :mod:`arcana.context.builder` (v1.4.1).
Handles:
- Goal-driven & explicit skill matching via :class:`SkillRegistry`
- Active-skill duplicate / colliding name detection (advisory ``logger.warning``
  without altering return values)
- Optional token-budget capping when rendering selected skills into context
- Deterministic post-system injection and decision/report accounting
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

from arcana.contracts.context import ContextDecision, ContextReport, TokenBudget
from arcana.contracts.llm import Message, MessageRole
from arcana.contracts.skill import SkillRegistry, SkillSelectionRecord, SkillSpec

logger = logging.getLogger(__name__)


def detect_skill_name_conflicts(
    skills: Sequence[SkillSpec],
) -> list[str]:
    """Detect duplicate or case-colliding names among active selected skills.

    Emits a ``logger.warning`` for each colliding normalized skill name without
    mutating or dropping any skills. Returns the sorted list of normalized names
    that collided (empty when all active skill names are distinct).
    """
    grouped: dict[str, list[SkillSpec]] = {}
    for skill in skills:
        key = skill.name.strip().lower()
        grouped.setdefault(key, []).append(skill)

    conflicts: list[str] = []
    for norm_name, entries in sorted(grouped.items()):
        if len(entries) > 1:
            conflicts.append(norm_name)
            details = ", ".join(
                f"{s.name!r} (scope={s.scope}, source={s.source_path})"
                for s in entries
            )
            logger.warning(
                "Active skill name collision detected for %r: %s",
                norm_name,
                details,
            )
    return conflicts


def select_skill_messages(
    skill_registry: SkillRegistry | None,
    *,
    goal: str | None,
    explicit_skills: Sequence[str],
    max_skills: int,
    token_budget: int | None = None,
) -> tuple[list[Message], list[SkillSelectionRecord]]:
    """Select and render skill context messages for the current goal.

    When ``token_budget`` is provided, stops injecting additional skills once
    the next rendered skill message would exceed ``token_budget``. When
    ``token_budget`` is ``None``, all selected skills (up to ``max_skills``)
    are rendered.

    Returns ``(messages, selection_records)``.
    """
    if skill_registry is None or max_skills <= 0:
        return [], []

    selected = skill_registry.select(
        goal=goal or "",
        explicit_names=list(explicit_skills),
        limit=max_skills,
    )
    if not selected:
        return [], []

    # Advisory check: log warning if duplicate/case-colliding active skill names
    # were selected, without altering return values.
    detect_skill_name_conflicts([skill for skill, _ in selected])

    messages: list[Message] = []
    selections: list[SkillSelectionRecord] = []
    tokens_used = 0

    for skill, reason in selected:
        msg = Message(
            role=MessageRole.SYSTEM,
            content=skill.render_for_context(),
        )
        if token_budget is not None and tokens_used + msg.token_count > token_budget:
            logger.debug(
                "Skipping skill %r (%d tokens): exceeds remaining skill budget (%d/%d)",
                skill.name,
                msg.token_count,
                tokens_used,
                token_budget,
            )
            continue
        tokens_used += msg.token_count
        selections.append(skill.selection_record(reason))
        messages.append(msg)

    return messages, selections


def skill_token_total(skill_messages: Sequence[Message]) -> int:
    """Return total token count across rendered skill messages."""
    return sum(m.token_count for m in skill_messages)


def inject_skill_messages(
    curated: list[Message],
    skill_messages: list[Message],
) -> list[Message]:
    """Insert rendered skill messages immediately after the system message."""
    if not skill_messages:
        return curated
    if curated:
        return [curated[0], *skill_messages, *curated[1:]]
    return list(skill_messages)


def record_skill_accounting(
    *,
    last_decision: ContextDecision | None,
    last_report: ContextReport | None,
    skill_selections: Sequence[SkillSelectionRecord],
    available_count: int,
    total_window: int,
    loaded: int,
    tokens: int,
    messages_out: int | None = None,
) -> None:
    """Update ``last_decision`` and ``last_report`` with skill injection accounting."""
    if last_decision is not None:
        last_decision.skill_selections = list(skill_selections)
        last_decision.budget_used += tokens
        if messages_out is not None:
            last_decision.messages_out = messages_out
    if last_report is not None:
        last_report.skills_loaded = loaded
        last_report.skills_available = available_count
        last_report.skills_tokens = tokens
        last_report.total_tokens += tokens
        last_report.window_size = total_window
        last_report.utilization = last_report.total_tokens / max(total_window, 1)


class _SkillInjectionMixin:
    """Internal mixin wiring skill selection, injection, and accounting onto WorkingSetBuilder."""

    if TYPE_CHECKING:
        _budget: TokenBudget
        _goal: str | None
        _skill_registry: SkillRegistry | None
        _explicit_skills: list[str]
        _max_skills: int
        _last_skill_selections: list[SkillSelectionRecord]
        last_decision: ContextDecision | None
        last_report: ContextReport | None

    def set_explicit_skills(self, skill_names: list[str] | None) -> None:
        """Set per-run skill names that should be injected when available."""
        self._explicit_skills = list(skill_names or [])

    def _skill_messages(self) -> list[Message]:
        """Select and render skill context messages for the current goal."""
        messages, selections = select_skill_messages(
            self._skill_registry,
            goal=self._goal,
            explicit_skills=self._explicit_skills,
            max_skills=self._max_skills,
        )
        self._last_skill_selections = selections
        return messages

    def _skill_token_total(self, skill_messages: list[Message]) -> int:
        return skill_token_total(skill_messages)

    def _apply_skills(
        self,
        curated: list[Message],
        skill_messages: list[Message],
    ) -> list[Message]:
        """Insert selected skill messages after the system message."""
        if not skill_messages:
            self._record_skill_accounting(loaded=0, tokens=0)
            return curated

        out = inject_skill_messages(curated, skill_messages)
        skill_tokens = self._skill_token_total(skill_messages)
        self._record_skill_accounting(
            loaded=len(skill_messages),
            tokens=skill_tokens,
            messages_out=len(out),
        )
        return out

    def _record_skill_accounting(
        self,
        *,
        loaded: int,
        tokens: int,
        messages_out: int | None = None,
    ) -> None:
        available = self._skill_registry.total_count if self._skill_registry else 0
        record_skill_accounting(
            last_decision=self.last_decision,
            last_report=self.last_report,
            skill_selections=self._last_skill_selections,
            available_count=available,
            total_window=self._budget.total_window,
            loaded=loaded,
            tokens=tokens,
            messages_out=messages_out,
        )
