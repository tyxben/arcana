"""Example 21: Hard USD Budget Pause -> Process Restart -> Verified SQLite Resume.

A self-contained showcase of Arcana v1.5.0 production runtime boundaries:
1. Model-aware billing with Anthropic prompt-cache read discounts.
2. Pre-flight USD budget gate with ``on_budget_exceeded="pause"`` (pauses
   cleanly BEFORE overspending, instead of crashing mid-run).
3. Zero-dependency ``SQLiteStorageBackend`` checkpointing across a simulated
   process restart (brand-new ``Runtime`` instance).
4. ``Runtime.resume(..., response_format=IncidentReport)`` re-binding Pydantic
   structured-output validation across restarts.
5. Unified JSONL trace evidence spanning both processes.

Run immediately with ZERO API keys (deterministic Claude Sonnet 4.6 simulation):
    uv run python examples/21_budget_pause_resume_showcase.py

Or run against a real provider:
    export ANTHROPIC_API_KEY="sk-ant-..."   # or DEEPSEEK_API_KEY / OPENAI_API_KEY
    uv run python examples/21_budget_pause_resume_showcase.py --live
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel

import arcana
from arcana.contracts.llm import (
    LLMRequest,
    LLMResponse,
    ModelConfig,
    StreamChunk,
    TokenUsage,
    ToolCallRequest,
)
from arcana.eval.signals import extract_signals
from arcana.storage import SQLiteStorageBackend
from arcana.trace.reader import TraceReader


class IncidentReport(BaseModel):
    """Structured incident report preserved across pause/resume restarts."""

    service: str
    severity: str
    root_cause: str
    recommended_action: str


@arcana.tool(
    when_to_use="Inspect live latency and error-rate metrics for a service",
    what_to_expect="Returns p99 latency, error rate, and health status",
    side_effect="read",
)
def fetch_service_metrics(service: str) -> str:
    metrics = {
        "auth": "p99=41ms, error_rate=0.01%, status=healthy",
        "billing": "p99=1420ms, error_rate=4.80%, status=degraded",
        "search": "p99=79ms, error_rate=0.08%, status=healthy",
    }
    return metrics.get(service.lower(), f"Unknown service: {service}")


@arcana.tool(
    when_to_use="Read recent error logs for a degraded service",
    what_to_expect="Returns recent structured error log entries",
    side_effect="read",
)
def read_incident_log(service: str) -> str:
    if service.lower() == "billing":
        return (
            "[10:14:02] ERROR stripe_pool: connection pool exhausted (active=64/64, waiting=198)\n"
            "[10:14:05] WARN  retry_worker: exponential backoff triggered on /v1/invoices\n"
            "[10:14:09] ERROR checkout_api: upstream timeout after 1200ms (pool_wait=1180ms)"
        )
    return f"[10:14:00] INFO {service}: no recent errors"


class _ShowcaseProvider:
    """Deterministic BaseProvider simulating Claude Sonnet 4.6 with prompt caching."""

    provider_name = "anthropic"
    supported_models = ["claude-sonnet-4-6"]

    def __init__(self, script: list[LLMResponse]) -> None:
        self._script = list(script)
        self._idx = 0

    async def generate(
        self,
        request: LLMRequest,
        config: ModelConfig,
        trace_ctx: Any = None,
    ) -> LLMResponse:
        if self._idx >= len(self._script):
            raise RuntimeError("ShowcaseProvider script exhausted")
        resp = self._script[self._idx]
        self._idx += 1
        return resp

    async def stream(
        self,
        request: LLMRequest,
        config: ModelConfig,
        trace_ctx: Any = None,
    ) -> AsyncIterator[StreamChunk]:
        resp = await self.generate(request, config, trace_ctx)
        if resp.content:
            yield StreamChunk(type="text_delta", text=resp.content)
        for tc in resp.tool_calls or []:
            yield StreamChunk(
                type="tool_call_delta",
                tool_call_id=tc.id,
                tool_name=tc.name,
                arguments_delta=tc.arguments,
            )
        yield StreamChunk(
            type="done",
            usage=resp.usage,
            metadata={"finish_reason": resp.finish_reason},
        )

    async def health_check(self) -> bool:
        return True


def _build_demo_scripts() -> tuple[list[LLMResponse], list[LLMResponse]]:
    """Script two turns for Process #1 (hits $0.015 pre-flight pause) and one for Process #2."""
    model = "claude-sonnet-4-6"
    # Claude Sonnet 4.6 rates: $3.00/M uncached in, $0.30/M cache read, $15.00/M out.
    # Turn 1: 2,000 uncached in ($0.0060) + 140 out ($0.0021) = $0.0081
    turn1 = LLMResponse(
        content="Checking auth and billing metrics concurrently.",
        tool_calls=[
            ToolCallRequest(
                id="call_auth",
                name="fetch_service_metrics",
                arguments=json.dumps({"service": "auth"}),
            ),
            ToolCallRequest(
                id="call_billing",
                name="fetch_service_metrics",
                arguments=json.dumps({"service": "billing"}),
            ),
        ],
        usage=TokenUsage(
            prompt_tokens=2000,
            completion_tokens=140,
            total_tokens=2140,
        ),
        model=model,
        finish_reason="tool_calls",
    )
    # Turn 2: 2,000 cached + 1,000 new in ($0.0006 + $0.0030) + 180 out ($0.0027) = $0.0063
    # Cumulative = $0.0144 (just under $0.015 cap -> Turn 3 pre-flight cleanly pauses!)
    turn2 = LLMResponse(
        content="Billing is degraded (p99=1420ms, 4.8% errors). Pulling incident logs.",
        tool_calls=[
            ToolCallRequest(
                id="call_log",
                name="read_incident_log",
                arguments=json.dumps({"service": "billing"}),
            ),
        ],
        usage=TokenUsage(
            prompt_tokens=3000,
            completion_tokens=180,
            total_tokens=3180,
            cache_read_input_tokens=2000,
        ),
        model=model,
        finish_reason="tool_calls",
    )
    # Turn 3 (Process #2 after restart): structured IncidentReport with cache hit
    report = IncidentReport(
        service="billing",
        severity="high",
        root_cause="Stripe connection pool exhausted (64/64 active, 198 queued)",
        recommended_action="Raise stripe_pool max_size and shed retry_worker burst traffic",
    )
    turn3 = LLMResponse(
        content=report.model_dump_json(),
        usage=TokenUsage(
            prompt_tokens=3600,
            completion_tokens=120,
            total_tokens=3720,
            cache_read_input_tokens=3000,
        ),
        model=model,
        finish_reason="stop",
    )
    return ([turn1, turn2], [turn3])


def _resolve_live_provider() -> tuple[str, str, str | None]:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return ("anthropic", os.environ["ANTHROPIC_API_KEY"], "claude-sonnet-4-6")
    if os.environ.get("DEEPSEEK_API_KEY"):
        return ("deepseek", os.environ["DEEPSEEK_API_KEY"], None)
    if os.environ.get("OPENAI_API_KEY"):
        return ("openai", os.environ["OPENAI_API_KEY"], "gpt-4o-mini")
    raise SystemExit("Set ANTHROPIC_API_KEY, DEEPSEEK_API_KEY, or OPENAI_API_KEY for --live mode.")


def _make_runtime(
    *,
    db_path: Path,
    trace_dir: Path,
    budget: arcana.Budget,
    live: bool,
    script: list[LLMResponse] | None = None,
) -> arcana.Runtime:
    if live:
        provider_name, api_key, model_id = _resolve_live_provider()
        provider_cfg: str | dict[str, Any] = (
            {"api_key": api_key, "model": model_id} if model_id else api_key
        )
        return arcana.Runtime(
            providers={provider_name: provider_cfg},
            tools=[fetch_service_metrics, read_incident_log],
            budget=budget,
            on_budget_exceeded="pause",
            storage=SQLiteStorageBackend(db_path),
            trace=True,
            config=arcana.RuntimeConfig(
                default_provider=provider_name,
                trace_dir=str(trace_dir),
            ),
        )

    rt = arcana.Runtime(
        tools=[fetch_service_metrics, read_incident_log],
        budget=budget,
        on_budget_exceeded="pause",
        storage=SQLiteStorageBackend(db_path),
        trace=True,
        config=arcana.RuntimeConfig(
            default_provider="anthropic",
            default_model="claude-sonnet-4-6",
            trace_dir=str(trace_dir),
        ),
    )
    rt._gateway.register("anthropic", _ShowcaseProvider(script or []))
    rt._gateway.set_default("anthropic")
    return rt


async def run_showcase(*, live: bool = False) -> None:
    phase1_script, phase2_script = _build_demo_scripts()
    goal = (
        "Investigate auth and billing service health, inspect logs for any degraded "
        "service, and return an IncidentReport."
    )

    with tempfile.TemporaryDirectory(prefix="arcana_showcase_") as tmp:
        work_dir = Path(tmp)
        db_path = work_dir / "state.db"
        trace_dir = work_dir / "traces"

        # ── Process #1: tight hard USD budget -> graceful pre-flight pause ──
        initial_budget = (
            arcana.Budget(max_cost_usd=0.015, max_iterations=6)
            if not live
            else arcana.Budget(max_cost_usd=0.10, max_iterations=1)
        )
        print("== Process #1: Run under hard budget ($0.015 cap, pause on limit) ==")
        rt1 = _make_runtime(
            db_path=db_path,
            trace_dir=trace_dir,
            budget=initial_budget,
            live=live,
            script=phase1_script,
        )
        rt1.on(
            "tool_end",
            lambda event: print(
                f"  [tool] turn={event.turn} {event.tool_name} ({event.tool_call_id}) -> "
                f"{'ok' if event.success else event.error}"
            ),
        )
        try:
            r1 = await rt1.run(
                goal,
                response_format=IncidentReport,
                auto_route=False,
            )
            print(
                f"  run_id     : {r1.run_id}\n"
                f"  status     : {r1.status}  (pre-flight stopped BEFORE overspend)\n"
                f"  spent      : ${r1.cost_usd:.4f} / ${initial_budget.max_cost_usd:.4f}  "
                f"({r1.tokens_used:,} tokens)\n"
                f"  checkpoint : persisted to {db_path.name} (SHA-256 verified)"
            )
        finally:
            await rt1.close()

        if r1.status != "paused":
            print(f"\nCompleted in Process #1: {r1.parsed or r1.output}")
            return

        # ── Simulated process restart: fresh Runtime, same SQLite DB ──
        print("\n== Process #2: Restarted worker resumes from SQLite checkpoint ==")
        rt2 = _make_runtime(
            db_path=db_path,
            trace_dir=trace_dir,
            budget=initial_budget,
            live=live,
            script=phase2_script,
        )
        try:
            r2 = await rt2.resume(
                r1.run_id,
                additional_budget=arcana.Budget(max_cost_usd=0.05, max_iterations=6),
                response_format=IncidentReport,
            )
            report = r2.parsed
            print(
                f"  status     : {r2.status}\n"
                f"  total cost : ${r2.cost_usd:.4f}  ({r2.tokens_used:,} tokens, cache-aware)\n"
                f"  proc #2 Δ  : ${rt2.budget_used_usd:.4f}  "
                f"({rt2.tokens_used:,} tokens incremental, zero double-count)"
            )
            if isinstance(report, IncidentReport):
                print(
                    "\n== Validated Structured Output (IncidentReport) ==\n"
                    f"  service    : {report.service}\n"
                    f"  severity   : {report.severity}\n"
                    f"  root_cause : {report.root_cause}\n"
                    f"  action     : {report.recommended_action}"
                )
        finally:
            await rt2.close()

        # ── Unified JSONL trace evidence across both processes ──
        events = TraceReader(trace_dir).read_events(r1.run_id)
        signals = extract_signals(events)
        turns = sum(1 for e in events if e.event_type.value == "turn")
        checkpoints = sum(1 for e in events if e.event_type.value == "checkpoint")
        print(
            "\n== Unified Trace Evidence ==\n"
            f"  events     : {len(events)} JSONL records (1 continuous timeline)\n"
            f"  activity   : {turns} turns, {signals.tool_calls} tool calls, "
            f"{checkpoints} checkpoints\n"
            f"  digest     : {signals.signals_digest}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Arcana v1.5.0 pause/resume showcase")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use a real provider API key from env instead of the offline Claude 4.6 simulation",
    )
    args = parser.parse_args()
    asyncio.run(run_showcase(live=args.live))


if __name__ == "__main__":
    main()
