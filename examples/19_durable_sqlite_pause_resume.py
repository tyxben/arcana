"""Example 19: Durable SQLite Budget Pause & Cross-Restart Resume.

Demonstrates why Arcana is built like an Agent OS:
- Tight budget limits pause cleanly at turn boundaries instead of crashing.
- State snapshots persist into a zero-dependency SQLite database (WAL mode)
  with SHA-256 hash verification.
- A completely new Runtime instance (simulating another worker or restarted
  process) loads the verified snapshot, adds budget, and finishes the run with
  one continuous trace timeline.

Run:
    export DEEPSEEK_API_KEY="sk-..."   # or OPENAI_API_KEY
    uv run python examples/19_durable_sqlite_pause_resume.py
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv

import arcana
from arcana.eval.signals import extract_signals
from arcana.storage import SQLiteStorageBackend
from arcana.trace.reader import TraceReader

load_dotenv()


@arcana.tool(
    when_to_use="Inspect metrics for a service component",
    what_to_expect="Returns latency and error-rate metrics as text",
    side_effect="read",
)
def fetch_service_metrics(service: str) -> str:
    data = {
        "auth": "p99=42ms, error_rate=0.02%, status=healthy",
        "billing": "p99=310ms, error_rate=1.85%, status=degraded",
        "search": "p99=88ms, error_rate=0.10%, status=healthy",
    }
    return data.get(service.lower(), f"Unknown service: {service}")


def _resolve_provider() -> tuple[str, str]:
    if os.environ.get("DEEPSEEK_API_KEY"):
        return ("deepseek", os.environ["DEEPSEEK_API_KEY"])
    if os.environ.get("OPENAI_API_KEY"):
        return ("openai", os.environ["OPENAI_API_KEY"])
    raise SystemExit("Set DEEPSEEK_API_KEY or OPENAI_API_KEY to run this example.")


async def main() -> None:
    provider, api_key = _resolve_provider()

    with tempfile.TemporaryDirectory(prefix="arcana_durable_") as tmp:
        work_dir = Path(tmp)
        db_path = work_dir / "agent_state.db"
        trace_dir = work_dir / "traces"

        # ── Phase 1: Run under a tight iteration budget -> graceful pause ──
        print(f"1) Starting Runtime #1 with SQLite storage: {db_path}")
        rt1 = arcana.Runtime(
            providers={provider: api_key},
            tools=[fetch_service_metrics],
            budget=arcana.Budget(max_cost_usd=0.20, max_iterations=1),
            on_budget_exceeded="pause",
            storage=SQLiteStorageBackend(db_path),
            trace=True,
            config=arcana.RuntimeConfig(
                default_provider=provider,
                trace_dir=str(trace_dir),
            ),
        )
        try:
            r1 = await rt1.run(
                "Check metrics for 'auth', 'billing', and 'search' using "
                "fetch_service_metrics, then identify which service needs attention.",
                auto_route=False,
            )
            print(f"   Run ID: {r1.run_id} | status={r1.status} | tokens={r1.tokens_used}")
        finally:
            await rt1.close()

        if r1.status != "paused":
            print(f"Completed in phase 1: {r1.output}")
            return

        # ── Phase 2: Brand-new Runtime opens the same SQLite DB & resumes ──
        print("\n2) Starting fresh Runtime #2 against the same SQLite DB...")
        rt2 = arcana.Runtime(
            providers={provider: api_key},
            tools=[fetch_service_metrics],
            budget=arcana.Budget(max_cost_usd=0.20, max_iterations=1),
            on_budget_exceeded="pause",
            storage=SQLiteStorageBackend(db_path),
            trace=True,
            config=arcana.RuntimeConfig(
                default_provider=provider,
                trace_dir=str(trace_dir),
            ),
        )
        try:
            r2 = await rt2.resume(
                r1.run_id,
                additional_budget=arcana.Budget(max_cost_usd=0.20, max_iterations=8),
            )
            print(f"   Resumed status={r2.status} | total_tokens={r2.tokens_used}")
            print(f"\nFinal Answer:\n{r2.output}\n")
        finally:
            await rt2.close()

        # ── Phase 3: Inspect honest F5 trace signals ──
        events = TraceReader(trace_dir).read_events(r1.run_id)
        signals = extract_signals(events)
        print(
            f"3) Trace Evidence ({len(events)} events): "
            f"llm_calls={signals.llm_calls}, tool_calls={signals.tool_calls}, "
            f"digest={signals.signals_digest}"
        )


if __name__ == "__main__":
    asyncio.run(main())
