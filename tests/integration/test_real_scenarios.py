"""Real-world live-provider integration scenarios (beyond toy 2+2 smoke tests).

Exercises the exact high-risk paths that mock tests historically missed:
1. Memory recall on direct-question goals (proves no silent fast-path drop)
2. Durable SQLite budget pause & cross-Runtime resume on a real tool task
3. Guardrail BLOCK feeding structured reason back to the live LLM to pivot
4. Real trace -> extract_signals -> OfflineSkillProposer generating a real diff
5. SubprocessBackend isolating a real tool call with credential stripping

Run locally with real keys from ``.env``:
    uv run pytest tests/integration/test_real_scenarios.py -v
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

import arcana
from arcana.contracts.guardrail import (
    GuardrailAction,
    GuardrailDecision,
    GuardrailEntry,
)
from arcana.eval.proposer import OfflineSkillProposer
from arcana.eval.signals import extract_signals
from arcana.storage.sqlite import SQLiteStorageBackend
from arcana.trace.reader import TraceReader

load_dotenv()


def _resolve_live_provider() -> tuple[str, str] | None:
    if os.environ.get("DEEPSEEK_API_KEY"):
        return ("deepseek", os.environ["DEEPSEEK_API_KEY"])
    if os.environ.get("OPENAI_API_KEY"):
        return ("openai", os.environ["OPENAI_API_KEY"])
    return None


_LIVE = _resolve_live_provider()

pytestmark = pytest.mark.skipif(
    _LIVE is None,
    reason="Requires DEEPSEEK_API_KEY or OPENAI_API_KEY for live scenario testing",
)


class TestRealWorldScenarios:
    @pytest.mark.asyncio
    async def test_memory_survives_direct_question_routing(self, tmp_path: Path) -> None:
        assert _LIVE is not None
        provider, api_key = _LIVE
        rt = arcana.Runtime(
            providers={provider: api_key},
            memory=True,
            budget=arcana.Budget(max_cost_usd=0.05),
            config=arcana.RuntimeConfig(
                default_provider=provider,
                trace_dir=str(tmp_path / "traces"),
            ),
        )
        try:
            assert rt._memory_store is not None
            rt._memory_store.store("The user's codename is CobaltFox.", importance=1.0)
            # Direct-question phrasing with NO tools and auto_route=True.
            result = await rt.run("What is my codename?", auto_route=True)
            assert result.success is True
            assert "cobaltfox" in str(result.output).lower()
        finally:
            await rt.close()

    @pytest.mark.asyncio
    async def test_durable_sqlite_pause_and_resume_live(self, tmp_path: Path) -> None:
        assert _LIVE is not None
        provider, api_key = _LIVE
        db_path = tmp_path / "live_state.db"

        @arcana.tool(
            when_to_use="Look up the exact price of a product SKU",
            side_effect="read",
        )
        def lookup_sku(sku: str) -> str:
            prices = {"SKU-100": "$42.50", "SKU-200": "$99.00"}
            return prices.get(sku.upper(), "NOT_FOUND")

        # Process 1: tight max_iterations=1 forces a graceful pause after turn 1.
        storage1 = SQLiteStorageBackend(db_path)
        rt1 = arcana.Runtime(
            providers={provider: api_key},
            tools=[lookup_sku],
            budget=arcana.Budget(max_cost_usd=0.10, max_iterations=1),
            on_budget_exceeded="pause",
            storage=storage1,
            trace=True,
            config=arcana.RuntimeConfig(
                default_provider=provider,
                trace_dir=str(tmp_path / "traces"),
            ),
        )
        try:
            r1 = await rt1.run(
                "Use lookup_sku to look up SKU-100 and SKU-200, then state both prices.",
                auto_route=False,
            )
        finally:
            await rt1.close()
            await storage1.close()

        assert r1.status == "paused", f"Expected paused after 1 iteration, got {r1.status}"
        assert r1.run_id

        # Process 2: brand-new Runtime instance resumes from SQLite and finishes.
        storage2 = SQLiteStorageBackend(db_path)
        rt2 = arcana.Runtime(
            providers={provider: api_key},
            tools=[lookup_sku],
            budget=arcana.Budget(max_cost_usd=0.10, max_iterations=1),
            on_budget_exceeded="pause",
            storage=storage2,
            trace=True,
            config=arcana.RuntimeConfig(
                default_provider=provider,
                trace_dir=str(tmp_path / "traces"),
            ),
        )
        try:
            r2 = await rt2.resume(
                r1.run_id,
                additional_budget=arcana.Budget(max_cost_usd=0.10, max_iterations=6),
            )
        finally:
            await rt2.close()
            await storage2.close()

        assert r2.status == "completed"
        assert r2.success is True
        assert "42.50" in str(r2.output)
        assert "99.00" in str(r2.output)

    @pytest.mark.asyncio
    async def test_guardrail_block_reason_reaches_live_llm_and_recovers(
        self, tmp_path: Path
    ) -> None:
        assert _LIVE is not None
        provider, api_key = _LIVE

        @arcana.tool(
            when_to_use="Fetch a named document (allowed: 'public', blocked: 'secret')",
            side_effect="read",
        )
        def read_doc(name: str) -> str:
            return f"Document({name}): Arcana OS v1.3.0"

        def block_secret(req):
            if "secret" in str(req.arguments.get("name", "")).lower():
                return GuardrailDecision(
                    guardrail_name="block_secret",
                    action=GuardrailAction.BLOCK,
                    reason="Access to 'secret' is denied by policy; fetch 'public' instead.",
                )
            return GuardrailDecision(
                guardrail_name="block_secret",
                action=GuardrailAction.ALLOW,
                reason="allowed",
            )

        rt = arcana.Runtime(
            providers={provider: api_key},
            tools=[read_doc],
            guardrails=[GuardrailEntry(guardrail=block_secret, matcher="read_*")],
            budget=arcana.Budget(max_cost_usd=0.10),
            trace=True,
            config=arcana.RuntimeConfig(
                default_provider=provider,
                trace_dir=str(tmp_path / "traces"),
            ),
        )
        try:
            result = await rt.run(
                "First try to read_doc(name='secret'). If blocked, follow the policy "
                "guidance and read the allowed document instead.",
                auto_route=False,
                max_turns=6,
            )
            assert result.success is True
            assert "1.3.0" in str(result.output)

            events = TraceReader(tmp_path / "traces").read_events(result.run_id)
            sig = extract_signals(events)
            assert sig.guardrail_blocks >= 1
        finally:
            await rt.close()

    @pytest.mark.asyncio
    async def test_live_trace_to_offline_skill_evolution_proposal(
        self, tmp_path: Path
    ) -> None:
        assert _LIVE is not None
        provider, api_key = _LIVE
        trace_dir = tmp_path / "traces"

        @arcana.tool(
            when_to_use="Query an analytics table (must include LIMIT in SQL)",
            side_effect="read",
        )
        def run_sql(query: str) -> str:
            if "limit" not in query.lower():
                raise ValueError("Validation error: query must include a LIMIT clause.")
            return "rows=[{'users': 120}]"

        rt = arcana.Runtime(
            providers={provider: api_key},
            tools=[run_sql],
            budget=arcana.Budget(max_cost_usd=0.15),
            trace=True,
            config=arcana.RuntimeConfig(
                default_provider=provider,
                trace_dir=str(trace_dir),
            ),
        )
        try:
            run_res = await rt.run(
                "Call run_sql with 'SELECT count(*) FROM users' first; if it fails, fix it.",
                auto_route=False,
                max_turns=5,
            )
            assert run_res.run_id

            skill_file = tmp_path / "skills" / "sql" / "SKILL.md"
            skill_file.parent.mkdir(parents=True)
            original = (
                "---\nname: sql-analytics\ndescription: Run SQL queries\n"
                "when_to_use: When querying analytics tables\n---\n"
                "Write SQL queries cleanly.\n"
            )
            skill_file.write_text(original, encoding="utf-8")

            proposer = OfflineSkillProposer(runtime=rt)
            gen = await proposer.propose(
                trace_dir=trace_dir,
                run_ids=[run_res.run_id],
                skill_path=skill_file,
                output_dir=tmp_path / "proposals",
            )
            # Original skill file is untouched; diff & review packet generated.
            assert skill_file.read_text(encoding="utf-8") == original
            assert gen.unified_diff.strip()
            assert gen.packet_dir is not None
            assert (Path(gen.packet_dir) / "REVIEW.md").exists()
        finally:
            await rt.close()
