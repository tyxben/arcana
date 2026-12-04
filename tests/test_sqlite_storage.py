"""Tests for SQLiteStorageBackend and durable SQLite pause/resume."""

from __future__ import annotations

from pathlib import Path

import pytest

import arcana
from arcana.contracts.llm import (
    LLMRequest,
    LLMResponse,
    ModelConfig,
    TokenUsage,
    ToolCallRequest,
)
from arcana.contracts.state import AgentState, ExecutionStatus
from arcana.contracts.trace import TraceContext
from arcana.runtime.state_manager import StateManager
from arcana.storage.sqlite import SQLiteStorageBackend


class TestSQLiteStorageBackend:
    @pytest.mark.asyncio
    async def test_trace_events_persist_across_reopen(self, tmp_path: Path) -> None:
        db = tmp_path / "state.db"
        async with SQLiteStorageBackend(db) as store:
            await store.store_trace_event("run-1", {"event_type": "llm_call", "seq": 1})
            await store.store_trace_event("run-1", {"event_type": "tool_call", "seq": 2})
            await store.store_trace_event("run-1", {"event_type": "llm_call", "seq": 3})
            await store.store_trace_event("run-2", {"event_type": "llm_call", "seq": 9})

        # Reopen fresh connection on the same DB file (simulates process restart).
        async with SQLiteStorageBackend(db) as store2:
            all_ev = await store2.get_trace_events("run-1")
            assert [e["seq"] for e in all_ev] == [1, 2, 3]

            llm_only = await store2.get_trace_events("run-1", event_type="llm_call", limit=1)
            assert len(llm_only) == 1
            assert llm_only[0]["seq"] == 1

            run2 = await store2.get_trace_events("run-2")
            assert len(run2) == 1 and run2[0]["seq"] == 9

    @pytest.mark.asyncio
    async def test_checkpoints_and_kv_persist_across_reopen(self, tmp_path: Path) -> None:
        db = tmp_path / "state.db"
        async with SQLiteStorageBackend(db) as store:
            await store.store_checkpoint("r1", "s1", {"step": 1})
            await store.store_checkpoint("r1", "s2", {"step": 2})
            await store.put("ns", "k1", {"nested": [1, 2, 3]})
            await store.put("ns", "k2", "v2")
            assert await store.delete("ns", "k2") is True
            assert await store.delete("ns", "missing") is False

        async with SQLiteStorageBackend(db) as store2:
            latest = await store2.get_latest_checkpoint("r1")
            assert latest is not None
            assert latest["step_id"] == "s2"
            assert latest["step"] == 2

            by_step = await store2.get_checkpoint("r1", "s1")
            assert by_step is not None and by_step["step"] == 1

            listed = await store2.list_checkpoints("r1")
            assert [c["step_id"] for c in listed] == ["s1", "s2"]

            assert await store2.get("ns", "k1") == {"nested": [1, 2, 3]}
            assert await store2.get("ns", "k2") is None

    @pytest.mark.asyncio
    async def test_state_manager_uses_sqlite_without_jsonl_files(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "checkpoints.db"
        ckpt_dir = tmp_path / "unused_jsonl_dir"
        store = SQLiteStorageBackend(db)
        sm = StateManager(checkpoint_dir=ckpt_dir, storage=store)

        state = AgentState(run_id="run-sql-1", goal="Test durable state", status=ExecutionStatus.PAUSED)
        snap = await sm.checkpoint(state, TraceContext(run_id="run-sql-1"), reason="budget_paused")
        assert not ckpt_dir.exists()
        await store.close()

        # Reopen and verify snapshot round-trip + hash integrity.
        store2 = SQLiteStorageBackend(db)
        sm2 = StateManager(checkpoint_dir=ckpt_dir, storage=store2)
        loaded = await sm2.load_snapshot("run-sql-1")
        assert loaded is not None
        assert loaded.step_id == snap.step_id
        assert sm2.verify_snapshot(loaded) is True
        assert len(await sm2.list_checkpoints("run-sql-1")) == 1
        await store2.close()

    @pytest.mark.asyncio
    async def test_runtime_pause_and_resume_across_restart_via_sqlite(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "durable_runtime.db"

        @arcana.tool(when_to_use="Inspect a number")
        def inspect_num(n: int) -> str:
            return f"value={n}"

        turn_counter = 0

        class _TwoTurnProvider:
            provider_name = "mock"
            default_model = "mock-1"

            async def generate(
                self,
                request: LLMRequest,
                config: ModelConfig,
                trace_ctx: object | None = None,
            ) -> LLMResponse:
                nonlocal turn_counter
                turn_counter += 1
                if turn_counter == 1:
                    return LLMResponse(
                        content="",
                        tool_calls=[
                            ToolCallRequest(
                                id="tc-1",
                                name="inspect_num",
                                arguments='{"n": 7}',
                            )
                        ],
                        finish_reason="tool_calls",
                        usage=TokenUsage(
                            prompt_tokens=6, completion_tokens=6, total_tokens=12
                        ),
                        model="mock-1",
                    )
                return LLMResponse(
                    content="Final answer: value=7",
                    finish_reason="stop",
                    usage=TokenUsage(
                        prompt_tokens=5, completion_tokens=5, total_tokens=10
                    ),
                    model="mock-1",
                )

            async def close(self) -> None:
                pass

        # Process 1: runs with tight token budget (10 tokens), pauses after turn 1 (12 used).
        rt1 = arcana.Runtime(
            tools=[inspect_num],
            budget=arcana.Budget(max_tokens=10),
            on_budget_exceeded="pause",
            storage=SQLiteStorageBackend(db),
            config=arcana.RuntimeConfig(default_provider="mock", default_model="mock-1"),
        )
        rt1._gateway.register("mock", _TwoTurnProvider())  # type: ignore[arg-type]
        rt1._gateway.set_default("mock")

        paused = await rt1.run("Inspect number 7", auto_route=False)
        assert paused.status == "paused"
        assert paused.success is False
        assert paused.run_id
        await rt1.close()

        # Process 2: brand-new Runtime instance opening the same SQLite DB resumes and finishes.
        rt2 = arcana.Runtime(
            tools=[inspect_num],
            budget=arcana.Budget(max_tokens=10),
            on_budget_exceeded="pause",
            storage=SQLiteStorageBackend(db),
            config=arcana.RuntimeConfig(default_provider="mock", default_model="mock-1"),
        )
        rt2._gateway.register("mock", _TwoTurnProvider())  # type: ignore[arg-type]
        rt2._gateway.set_default("mock")

        resumed = await rt2.resume(
            paused.run_id,
            additional_budget=arcana.Budget(max_tokens=100),
        )
        assert resumed.status == "completed"
        assert resumed.success is True
        assert resumed.run_id == paused.run_id
        assert "value=7" in str(resumed.output)
        assert resumed.tokens_used >= 22
        await rt2.close()
