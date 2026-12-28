"""V1 policy-mode WorkingSet assembly helpers for WorkingSetBuilder.

Internal module extracted from :mod:`arcana.context.builder`.
Provides the priority-packed block assembly used by ``Agent`` + ``AdaptivePolicy``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from arcana.contracts.context import (
    ContextBlock,
    ContextLayer,
    StepContext,
    TokenBudget,
    WorkingSet,
)
from arcana.contracts.llm import Message, MessageRole
from arcana.contracts.state import AgentState
from arcana.utils.tokens import estimate_tokens


class _PolicyModeMixin:
    """Internal mixin providing V1 policy-mode WorkingSet construction."""

    if TYPE_CHECKING:
        _identity_block: ContextBlock
        _budget: TokenBudget

    def build(
        self,
        state: AgentState,
        step_context: StepContext,
        *,
        tool_descriptions: str | None = None,
        memory_results: str | None = None,
        recent_history: list[dict] | None = None,  # type: ignore[type-arg]
    ) -> WorkingSet:
        """Build the working set for a single LLM call (V1 policy mode)."""
        # Layer 0: Identity (always)
        identity = self._identity_block

        # Layer 1: Task
        task_content = f"Goal: {state.goal or 'No goal specified'}"
        if step_context.focus_instruction:
            task_content += f"\nFocus: {step_context.focus_instruction}"
        task = ContextBlock(
            layer=ContextLayer.TASK,
            key="task",
            content=task_content,
            token_count=estimate_tokens(task_content),
            priority=1.0,
            compressible=False,
        )

        # Layer 2: Working (dynamic)
        working_blocks: list[ContextBlock] = []
        remaining = self._budget.working_budget

        # Error context (highest priority)
        if step_context.previous_error:
            error_content = step_context.previous_error.get(
                "recovery_prompt", str(step_context.previous_error)
            )
            working_blocks.append(
                ContextBlock(
                    layer=ContextLayer.WORKING,
                    key="error_context",
                    content=error_content,
                    token_count=estimate_tokens(error_content),
                    priority=0.95,
                )
            )

        # Tool descriptions
        if step_context.needs_tools and tool_descriptions:
            working_blocks.append(
                ContextBlock(
                    layer=ContextLayer.WORKING,
                    key="tools",
                    content=tool_descriptions,
                    token_count=estimate_tokens(tool_descriptions),
                    priority=0.8,
                )
            )

        # Recent history (compressed)
        if recent_history:
            history_content = self._format_history(recent_history, max_entries=5)
            working_blocks.append(
                ContextBlock(
                    layer=ContextLayer.WORKING,
                    key="history",
                    content=history_content,
                    token_count=estimate_tokens(history_content),
                    priority=0.6,
                    compressible=True,
                )
            )

        # Memory results
        if step_context.needs_memory and memory_results:
            working_blocks.append(
                ContextBlock(
                    layer=ContextLayer.WORKING,
                    key="memory",
                    content=memory_results,
                    token_count=estimate_tokens(memory_results),
                    priority=0.5,
                    compressible=True,
                )
            )

        # Pack by priority (highest first), drop what doesn't fit
        working_blocks.sort(key=lambda b: b.priority, reverse=True)
        final_blocks = []
        dropped = []

        for block in working_blocks:
            if remaining >= block.token_count:
                final_blocks.append(block)
                remaining -= block.token_count
            else:
                dropped.append(block.key)

        total_tokens = (
            identity.token_count
            + task.token_count
            + sum(b.token_count for b in final_blocks)
        )

        return WorkingSet(
            identity=identity,
            task=task,
            working_blocks=final_blocks,
            total_tokens=total_tokens,
            dropped_keys=dropped,
        )

    def to_messages(self, working_set: WorkingSet) -> list[Message]:
        """Convert WorkingSet to LLM messages (V1 policy mode)."""
        messages = []

        # System message: identity + task
        system_content = working_set.identity.content
        if working_set.task.content:
            system_content += "\n\n" + working_set.task.content

        messages.append(
            Message(
                role=MessageRole.SYSTEM,
                content=system_content,
            )
        )

        # Working blocks as user context
        for block in working_set.working_blocks:
            if block.key == "history":
                messages.append(
                    Message(
                        role=MessageRole.USER,
                        content=f"[Context: {block.key}]\n{block.content}",
                    )
                )
            else:
                messages.append(
                    Message(
                        role=MessageRole.USER,
                        content=f"[{block.key}]\n{block.content}",
                    )
                )

        return messages

    def _format_history(
        self,
        history: list[dict],  # type: ignore[type-arg]
        max_entries: int = 5,
    ) -> str:
        """Format recent history into a compact string."""
        recent = history[-max_entries:] if len(history) > max_entries else history
        lines = []
        for entry in recent:
            role = entry.get("role", "unknown")
            content = entry.get("content", "")
            if len(content) > 200:
                content = content[:200] + "..."
            lines.append(f"{role}: {content}")
        return "\n".join(lines)
