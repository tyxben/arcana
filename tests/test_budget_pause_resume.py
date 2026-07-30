"""Tests for budget pause/resume (I3).

With ``on_budget_exceeded="pause"`` a budget stop becomes a graceful,
resumable pause instead of an exception: the run exits at a turn boundary
with ``RunResult(status="paused")``, forces a ``"budget_paused"`` checkpoint,
and ``Runtime.resume`` continues the same run with additional budget.
The default ``"raise"`` path is byte-for-byte unchanged.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

import arcana
from arcana.contracts.llm import LLMResponse, TokenUsage, ToolCallRequest
from arcana.gateway.base import BudgetExceededError
from arcana.runtime.exceptions import HashVerificationError
from arcana.runtime_core import Budget, Runtime, RuntimeConfig

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _text(t: str, pt: int = 10, ct: int = 20) -> LLMResponse:
    return LLMResponse(
        content=t,
        tool_calls=None,
        usage=TokenUsage(prompt_tokens=pt, completion_tokens=ct, total_tokens=pt + ct),
        model="m",
        finish_reason="stop",
    )


def _call_with_text(text: str, name: str, arguments: str, cid: str = "tc-1") -> LLMResponse:
    """Assistant text + tool call in one turn (keeps a partial answer)."""
    return LLMResponse(
        content=text,
        tool_calls=[ToolCallRequest(id=cid, name=name, arguments=arguments)],
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        model="m",
        finish_reason="tool_calls",
    )


def _runtime(
    tmp_path,
    *,
    tools=None,
    on_budget_exceeded: str = "raise",
    max_tokens: int = 500_000,
) -> Runtime:
    return Runtime(
        providers={"ollama": ""},
        tools=tools,
        budget=Budget(max_tokens=max_tokens),
        config=RuntimeConfig(
            default_provider="ollama",
            checkpoint_dir=str(tmp_path),
        ),
        on_budget_exceeded=on_budget_exceeded,  # type: ignore[arg-type]
    )


def _mock_gateway(rt: Runtime, responses: list[LLMResponse]) -> None:
    rt._gateway.generate = AsyncMock(side_effect=responses)
    rt._gateway.stream = MagicMock(side_effect=NotImplementedError)


def _checkpoint_lines(tmp_path, run_id: str) -> list[dict]:
    f = tmp_path / f"{run_id}.checkpoints.jsonl"
    assert f.exists(), "expected a checkpoint file for the paused run"
    return [json.loads(line) for line in f.read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Pause
# ---------------------------------------------------------------------------


class TestBudgetPause:
    @pytest.mark.asyncio
    async def test_pause_returns_resumable_result(self, tmp_path):
        @arcana.tool(side_effect="read")
        async def look(x: str) -> str:
            return "data"

        rt = _runtime(tmp_path, tools=[look], on_budget_exceeded="pause", max_tokens=10)
        _mock_gateway(rt, [_call_with_text("Working on it…", "look", '{"x": "a"}')])

        run_end: list[dict] = []
        rt.on("run_end", lambda **k: run_end.append(k))

        result = await rt.run("use the tool then continue")

        # Pause is a result, not an error.
        assert result.status == "paused"
        assert result.success is False
        assert result.output == "Working on it…"  # best partial answer kept
        assert result.tokens_used == 15
        # Observers still see run_end as usual.
        assert len(run_end) == 1
        assert run_end[0]["stats"].total_tokens == 15

    @pytest.mark.asyncio
    async def test_pause_emits_paired_turn_events(self, tmp_path):
        """The paused turn's turn_start gets a matching turn_end
        (paused=True), so observers never see an unpaired turn."""
        from arcana.contracts.lifecycle import TurnEndEvent

        @arcana.tool(side_effect="read")
        async def look(x: str) -> str:
            return "data"

        rt = _runtime(tmp_path, tools=[look], on_budget_exceeded="pause", max_tokens=10)
        _mock_gateway(rt, [_call_with_text("Working on it…", "look", '{"x": "a"}')])

        seen: list[tuple] = []

        def mk(name: str):
            def handler(**k):
                seen.append((name, k.get("event")))
            return handler

        rt.on("turn_start", mk("turn_start"))
        rt.on("turn_end", mk("turn_end"))

        result = await rt.run("use the tool then continue")
        assert result.status == "paused"

        names = [s[0] for s in seen]
        # Turn 1 (tool call) completes; turn 2 starts and pauses — every
        # turn_start is paired with a turn_end.
        assert names == ["turn_start", "turn_end", "turn_start", "turn_end"]
        last_end = seen[-1][1]
        assert isinstance(last_end, TurnEndEvent)
        assert last_end.paused is True
        assert last_end.completed is False
        assert last_end.failed is False
        assert last_end.turn == 2
        first_end = seen[1][1]
        assert first_end.paused is False

    @pytest.mark.asyncio
    async def test_pause_forces_budget_paused_checkpoint(self, tmp_path):
        @arcana.tool(side_effect="read")
        async def look(x: str) -> str:
            return "data"

        rt = _runtime(tmp_path, tools=[look], on_budget_exceeded="pause", max_tokens=10)
        _mock_gateway(rt, [_call_with_text("Working on it…", "look", '{"x": "a"}')])

        result = await rt.run("use the tool then continue")

        snapshots = _checkpoint_lines(tmp_path, result.run_id)
        paused = [s for s in snapshots if s["checkpoint_reason"] == "budget_paused"]
        assert len(paused) == 1
        assert paused[0]["is_resumable"] is True
        assert paused[0]["state"]["status"] == "paused"
        # Conversation synced for resume: tool result message is present.
        roles = [m["role"] for m in paused[0]["state"]["messages"]]
        assert "tool" in roles


# ---------------------------------------------------------------------------
# Resume
# ---------------------------------------------------------------------------


class TestBudgetResume:
    @pytest.mark.asyncio
    async def test_resume_completes_with_additional_budget(self, tmp_path):
        @arcana.tool(side_effect="read")
        async def look(x: str) -> str:
            return "data"

        rt = _runtime(tmp_path, tools=[look], on_budget_exceeded="pause", max_tokens=10)
        _mock_gateway(rt, [
            _call_with_text("Working on it…", "look", '{"x": "a"}'),
            _text("final answer"),
        ])

        paused = await rt.run("use the tool then continue")
        assert paused.status == "paused"

        result = await rt.resume(paused.run_id, additional_budget=Budget(max_tokens=1000))

        assert result.run_id == paused.run_id  # same run continues
        assert result.status == "completed"
        assert result.success is True
        assert result.output == "final answer"
        # Usage accumulates across pause + resume.
        assert result.tokens_used == 15 + 30
        assert result.tokens_used > paused.tokens_used

    @pytest.mark.asyncio
    async def test_resume_can_pause_again(self, tmp_path):
        """A resumed run that exhausts its budget pauses again (cycle)."""
        @arcana.tool(side_effect="read")
        async def look(x: str) -> str:
            return "data"

        rt = _runtime(tmp_path, tools=[look], on_budget_exceeded="pause", max_tokens=10)
        _mock_gateway(rt, [
            _call_with_text("step one", "look", '{"x": "a"}'),
            _call_with_text("step two", "look", '{"x": "b"}'),
        ])

        paused = await rt.run("keep going")
        # Barely any extra budget: one more turn runs, then pauses again.
        again = await rt.resume(paused.run_id, additional_budget=Budget(max_tokens=10))

        assert again.status == "paused"
        assert again.run_id == paused.run_id
        assert again.tokens_used == 15 + 15


# ---------------------------------------------------------------------------
# Default path unchanged
# ---------------------------------------------------------------------------


class TestDefaultRaisePath:
    @pytest.mark.asyncio
    async def test_default_still_raises_and_writes_no_checkpoints(self, tmp_path):
        @arcana.tool(side_effect="read")
        async def look(x: str) -> str:
            return "data"

        rt = _runtime(tmp_path, tools=[look], max_tokens=10)  # on_budget_exceeded unset
        _mock_gateway(rt, [_call_with_text("Working on it…", "look", '{"x": "a"}')])

        with pytest.raises(BudgetExceededError):
            await rt.run("use the tool then continue")

        # No StateManager was wired: zero checkpoint files.
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.asyncio
    async def test_per_run_override_pauses_without_runtime_flag(self, tmp_path):
        @arcana.tool(side_effect="read")
        async def look(x: str) -> str:
            return "data"

        rt = _runtime(tmp_path, tools=[look], max_tokens=10)  # runtime default "raise"
        _mock_gateway(rt, [_call_with_text("Working on it…", "look", '{"x": "a"}')])

        result = await rt.run("use the tool then continue", on_budget_exceeded="pause")
        assert result.status == "paused"

    def test_invalid_mode_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="on_budget_exceeded"):
            _runtime(tmp_path, on_budget_exceeded="explode")


# ---------------------------------------------------------------------------
# Resume guardrails
# ---------------------------------------------------------------------------


class TestResumeGuardrails:
    @pytest.mark.asyncio
    async def test_resume_unknown_run_id(self, tmp_path):
        rt = _runtime(tmp_path)
        with pytest.raises(ValueError, match="No checkpoint found"):
            await rt.resume("nonexistent-run", additional_budget=Budget())

    @pytest.mark.asyncio
    async def test_resume_completed_run_rejected(self, tmp_path):
        @arcana.tool(side_effect="read")
        async def look(x: str) -> str:
            return "data"

        rt = _runtime(tmp_path, tools=[look], on_budget_exceeded="pause", max_tokens=10)
        _mock_gateway(rt, [
            _call_with_text("Working on it…", "look", '{"x": "a"}'),
            _text("final answer"),
        ])

        paused = await rt.run("use the tool then continue")
        done = await rt.resume(paused.run_id, additional_budget=Budget(max_tokens=1000))
        assert done.status == "completed"

        with pytest.raises(ValueError, match="not paused"):
            await rt.resume(paused.run_id, additional_budget=Budget(max_tokens=1000))

    @pytest.mark.asyncio
    async def test_resume_tampered_snapshot_rejected(self, tmp_path):
        @arcana.tool(side_effect="read")
        async def look(x: str) -> str:
            return "data"

        rt = _runtime(tmp_path, tools=[look], on_budget_exceeded="pause", max_tokens=10)
        _mock_gateway(rt, [_call_with_text("Working on it…", "look", '{"x": "a"}')])

        paused = await rt.run("use the tool then continue")

        # Tamper: rewrite the checkpoint file with mutated state but the
        # original hash.
        f = tmp_path / f"{paused.run_id}.checkpoints.jsonl"
        lines = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        lines[-1]["state"]["tokens_used"] = 999999
        f.write_text("".join(json.dumps(line) + "\n" for line in lines))

        with pytest.raises(HashVerificationError):
            await rt.resume(paused.run_id, additional_budget=Budget(max_tokens=1000))


# ---------------------------------------------------------------------------
# Chain pause propagation
# ---------------------------------------------------------------------------


class TestChainPause:
    @pytest.mark.asyncio
    async def test_sequential_step_pause_stops_chain_with_handle(self, tmp_path):
        """A budget-paused step stops the chain; ChainResult carries the
        paused step name and run_id, and prior step outputs survive."""
        from arcana.runtime_core import ChainStep

        @arcana.tool(side_effect="read")
        async def look(x: str) -> str:
            return "data"

        rt = _runtime(tmp_path, tools=[look], on_budget_exceeded="pause")
        _mock_gateway(rt, [
            _text("filtered"),  # step 1: 30 tokens, completes
            _call_with_text("Working on it…", "look", '{"x": "a"}'),  # step 2 turn 1
            _text("done"),  # consumed by the manual resume
        ])

        result = await rt.chain(
            [
                ChainStep(name="filter", goal="summarize this"),
                ChainStep(name="lookup", goal="use the tool then continue", tools=[look]),
            ],
            budget=Budget(max_tokens=40),  # step 2 gets 40 - 30 = 10 tokens
        )

        assert result.status == "paused"
        assert result.success is False
        assert result.paused_step == "lookup"
        assert result.paused_run_id
        # Prior step outputs are preserved (steps still stores output values).
        assert result.steps["filter"] == "filtered"
        assert result.steps["lookup"] == "Working on it…"

        # Manual relay: resume the paused run with more budget.
        resumed = await rt.resume(
            result.paused_run_id, additional_budget=Budget(max_tokens=1000)
        )
        assert resumed.status == "completed"
        assert resumed.output == "done"

    @pytest.mark.asyncio
    async def test_parallel_branch_pause_same_contract(self, tmp_path):
        """A paused parallel branch stops the chain with the branch name;
        the first paused branch (in branch order) carries the contract."""
        from arcana.runtime_core import ChainStep

        @arcana.tool(side_effect="read")
        async def look(x: str) -> str:
            return "data"

        rt = _runtime(tmp_path, tools=[look], on_budget_exceeded="pause")
        _mock_gateway(rt, [
            _call_with_text("branch a", "look", '{"x": "a"}'),
            _call_with_text("branch b", "look", '{"x": "b"}'),
        ])

        result = await rt.chain(
            [
                [
                    ChainStep(name="a", goal="use the tool then continue", tools=[look]),
                    ChainStep(name="b", goal="use the tool then continue", tools=[look]),
                ]
            ],
            budget=Budget(max_tokens=20),  # 10 tokens per branch
        )

        assert result.status == "paused"
        assert result.success is False
        assert result.paused_step == "a"
        assert result.paused_run_id
        assert result.steps["a"] == "branch a"
        assert result.steps["b"] == "branch b"

    @pytest.mark.asyncio
    async def test_chain_budget_rebuild_keeps_max_iterations(self, tmp_path):
        """_chain_remaining_budget preserves max_iterations: a chain budget
        of 1 iteration constrains the step's turn loop."""
        from arcana.runtime_core import ChainStep

        @arcana.tool(side_effect="read")
        async def look(x: str) -> str:
            return "data"

        rt = _runtime(tmp_path, tools=[look], on_budget_exceeded="pause")
        _mock_gateway(rt, [_call_with_text("Working…", "look", '{"x": "a"}')])

        result = await rt.chain(
            [ChainStep(name="s", goal="use the tool then continue", tools=[look])],
            budget=Budget(max_iterations=1),
        )

        # The step consumed its single iteration on turn 1 and paused on
        # turn 2's budget check — proof the field survived the rebuild.
        assert result.status == "paused"
        assert result.paused_step == "s"
        rt._gateway.generate.assert_awaited_once()


# ---------------------------------------------------------------------------
# Batch pause/failure accounting
# ---------------------------------------------------------------------------


class TestBatchPause:
    @pytest.mark.asyncio
    async def test_raise_mode_failure_status_is_failed(self, tmp_path):
        """Raise-mode task failure synthesizes status="failed" (not the
        "completed" default contradicting success=False)."""
        rt = _runtime(tmp_path)
        rt._gateway.generate = AsyncMock(side_effect=RuntimeError("provider down"))
        rt._gateway.stream = MagicMock(side_effect=RuntimeError("provider down"))

        batch = await rt.run_batch([{"goal": "boom"}])

        assert batch.failed == 1
        assert batch.paused == 0
        assert batch.results[0].success is False
        assert batch.results[0].status == "failed"

    @pytest.mark.asyncio
    async def test_pause_mode_task_counted_and_resumable(self, tmp_path):
        """A paused batch task flows through with status/run_id; the batch
        paused count reflects it and the run_id resumes."""
        @arcana.tool(side_effect="read")
        async def look(x: str) -> str:
            return "data"

        rt = _runtime(tmp_path, tools=[look], on_budget_exceeded="pause")
        _mock_gateway(rt, [
            _call_with_text("Working on it…", "look", '{"x": "a"}'),
            _text("done"),  # consumed by the manual resume
        ])

        batch = await rt.run_batch([
            {"goal": "use the tool then continue", "budget": Budget(max_tokens=10)},
        ])

        assert batch.paused == 1
        assert batch.succeeded == 0
        assert batch.results[0].status == "paused"
        assert batch.results[0].run_id

        resumed = await rt.resume(
            batch.results[0].run_id, additional_budget=Budget(max_tokens=1000)
        )
        assert resumed.status == "completed"
        assert resumed.output == "done"
