"""Example 20: Safe Tool Isolation + Offline Skill Self-Evolution (Constitution v3.7).

Demonstrates Arcana's complete safety & offline-evolution loop:
1. SubprocessBackend isolates a tool in a child process and strips provider
   API keys from the child environment by default (even if the tool prints to
   stdout or spawns child commands).
2. Tool-call guardrails block policy violations and feed structured reasons
   back to the LLM so it self-corrects.
3. OfflineSkillProposer reads the persisted JSONL trace, drafts a targeted
   SKILL.md refinement, computes a unified diff, derives AuthorityClass, and
   writes a reviewable proposal packet WITHOUT ever mutating the live skill.

Run:
    export DEEPSEEK_API_KEY="sk-..."   # or OPENAI_API_KEY
    uv run python examples/20_safe_tools_and_skill_evolution.py
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv

import arcana
from arcana.contracts.guardrail import (
    GuardrailAction,
    GuardrailDecision,
    GuardrailEntry,
)
from arcana.contracts.tool import SideEffect, ToolCall, ToolSpec
from arcana.eval.proposer import OfflineSkillProposer
from arcana.sdk import _FunctionToolProvider
from arcana.tool_gateway import SubprocessBackend

load_dotenv()


def _resolve_provider() -> tuple[str, str]:
    if os.environ.get("DEEPSEEK_API_KEY"):
        return ("deepseek", os.environ["DEEPSEEK_API_KEY"])
    if os.environ.get("OPENAI_API_KEY"):
        return ("openai", os.environ["OPENAI_API_KEY"])
    raise SystemExit("Set DEEPSEEK_API_KEY or OPENAI_API_KEY to run this example.")


async def main() -> None:
    provider, api_key = _resolve_provider()
    env_var = "DEEPSEEK_API_KEY" if provider == "deepseek" else "OPENAI_API_KEY"
    # Ensure the secret is present in parent process env so the child check
    # genuinely proves SubprocessBackend stripped it (rather than merely unset).
    os.environ.setdefault(env_var, api_key)

    # ── Part 1: Verify SubprocessBackend strips provider secrets ──
    print("1) Verifying SubprocessBackend isolation & secret stripping...")
    print(f"   Parent process has {env_var} set = {bool(os.environ.get(env_var))}")
    backend = SubprocessBackend(timeout_ms=10_000)
    # Use importable stdlib `os.getenv` so this script works cleanly even when
    # executed directly as __main__ (SubprocessBackend refuses __main__ functions).
    probe_provider = _FunctionToolProvider(
        spec=ToolSpec(
            name="env_probe",
            description="Check whether an env var is visible inside the worker",
            input_schema={
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "default": {"type": "string"},
                },
            },
            side_effect=SideEffect.READ,
        ),
        func=os.getenv,
    )
    probe_res = await backend.execute(
        probe_provider,
        ToolCall(
            id="probe-1",
            name="env_probe",
            arguments={"key": env_var, "default": "<STRIPPED_BY_SUBPROCESS_BACKEND>"},
        ),
    )
    assert probe_res.success, f"Subprocess probe failed: {probe_res.error}"
    print(f"   Child process sees {env_var} = {probe_res.output!r}")
    await backend.cleanup()

    # ── Part 2: Guardrail-protected live run producing trace evidence ──
    with tempfile.TemporaryDirectory(prefix="arcana_evolve_") as tmp:
        work_dir = Path(tmp)
        trace_dir = work_dir / "traces"
        proposals_dir = work_dir / "proposals"

        @arcana.tool(
            when_to_use="Run a read-only SQL query against analytics tables",
            side_effect="read",
        )
        def run_analytics_sql(query: str) -> str:
            if "limit" not in query.lower():
                raise ValueError("Validation error: analytics queries must include LIMIT.")
            return "rows=[{'active_users': 4820}]"

        def block_writes(req):
            q = str(req.arguments.get("query", "")).lower()
            if any(k in q for k in ("drop ", "delete ", "update ")):
                return GuardrailDecision(
                    guardrail_name="block_writes",
                    action=GuardrailAction.BLOCK,
                    reason="Destructive SQL is prohibited; SELECT only.",
                )
            return GuardrailDecision(
                guardrail_name="block_writes",
                action=GuardrailAction.ALLOW,
                reason="allowed",
            )

        rt = arcana.Runtime(
            providers={provider: api_key},
            tools=[run_analytics_sql],
            guardrails=[GuardrailEntry(guardrail=block_writes, matcher="run_*")],
            budget=arcana.Budget(max_cost_usd=0.20),
            trace=True,
            config=arcana.RuntimeConfig(
                default_provider=provider,
                trace_dir=str(trace_dir),
            ),
        )
        try:
            print("\n2) Running traced agent task...")
            result = await rt.run(
                "Query active users by calling run_analytics_sql with "
                "'SELECT count(*) FROM users' first; if it fails validation, fix the query.",
                auto_route=False,
                max_turns=5,
            )
            print(f"   Run {result.run_id} finished: success={result.success}")

            # ── Part 3: OfflineSkillProposer drafts a reviewable SKILL.md diff ──
            skill_file = work_dir / "skills" / "analytics" / "SKILL.md"
            skill_file.parent.mkdir(parents=True)
            skill_file.write_text(
                "---\nname: analytics-sql\n"
                "description: Query analytics tables safely\n"
                "when_to_use: When running analytics SQL queries\n---\n"
                "Use SELECT statements to answer analytics questions.\n",
                encoding="utf-8",
            )

            print("\n3) Running OfflineSkillProposer on the persisted trace...")
            proposer = OfflineSkillProposer(runtime=rt)
            gen = await proposer.propose(
                trace_dir=trace_dir,
                run_ids=[result.run_id],
                skill_path=skill_file,
                output_dir=proposals_dir,
            )
            print(
                f"   Proposal {gen.proposal.proposal_id} | "
                f"authority={gen.proposal.authority_class.value} | "
                f"human_approval={gen.proposal.requires_human_approval}"
            )
            print(f"   Review packet: {gen.packet_dir}")
            print("\nProposed unified diff:\n" + gen.unified_diff)
        finally:
            await rt.close()


if __name__ == "__main__":
    asyncio.run(main())
