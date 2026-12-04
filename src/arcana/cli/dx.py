"""Developer-experience & Phase 4 CLI helpers (doctor, timeline, export, skills, eval).

Kept separate from ``cli/main.py`` so new operational commands do not bloat the
main entrypoint module.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import typer
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.table import Table

from arcana import __version__
from arcana.contracts.evolution import EvolutionTarget, EvolutionTargetKind
from arcana.contracts.skill import SkillRegistry, verify_skill_integrity
from arcana.contracts.trace import EventType, TraceEvent
from arcana.eval.evolution import (
    build_evidence_bundle_from_traces,
    create_proposal,
    write_proposal_artifact,
)
from arcana.eval.signals import extract_signals
from arcana.trace.reader import TraceReader

# Secret patterns redacted by default on bundle export (Phase 4 privacy boundary).
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # OpenAI / Anthropic / DeepSeek / generic sk-* keys
    (re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_\-]{12,}\b"), "[REDACTED_API_KEY]"),
    # Google Gemini API keys (AIza...)
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"), "[REDACTED_API_KEY]"),
    # Zhipu GLM API keys (<32-hex>.<secret>)
    (re.compile(r"\b[0-9a-fA-F]{32}\.[A-Za-z0-9_\-]{10,}\b"), "[REDACTED_API_KEY]"),
    # AWS access key IDs (AKIA...)
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    # GitHub personal / OAuth / fine-grained tokens (ghp_..., github_pat_...)
    (
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
        "[REDACTED_GITHUB_TOKEN]",
    ),
    # Bearer tokens
    (re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{12,}\b", re.IGNORECASE), "Bearer [REDACTED_TOKEN]"),
    # HTTP header / query style x-api-key: <value>
    (
        re.compile(r"(\bx-api-key\s*[:=]\s*)([A-Za-z0-9._\-]{8,})", re.IGNORECASE),
        r"\1[REDACTED]",
    ),
    # Plain JSON key-value secrets: "api_key": "...", "x-api-key": "...", etc.
    (
        re.compile(
            r'("(?:api[_-]?key|x[_-]api[_-]key|authorization|token|secret|password)"\s*:\s*")([^"]+)(")',
            re.IGNORECASE,
        ),
        r"\1[REDACTED]\3",
    ),
    # Escaped JSON string secrets inside JSONL payloads: \"api_key\": \"...\"
    (
        re.compile(
            r'(\\"(?:api[_-]?key|x[_-]api[_-]key|authorization|token|secret|password)\\"\s*:\s*\\")((?:[^"\\]|\\[^"])+)(\\")',
            re.IGNORECASE,
        ),
        r"\1[REDACTED]\3",
    ),
)

_PROVIDER_ENV_VARS: tuple[tuple[str, str], ...] = (
    ("deepseek", "DEEPSEEK_API_KEY"),
    ("openai", "OPENAI_API_KEY"),
    ("anthropic", "ANTHROPIC_API_KEY"),
    ("gemini", "GEMINI_API_KEY"),
    ("kimi", "KIMI_API_KEY"),
    ("glm", "GLM_API_KEY"),
    ("minimax", "MINIMAX_API_KEY"),
)

_OPTIONAL_EXTRAS: tuple[tuple[str, str], ...] = (
    ("anthropic", "anthropic"),
    ("gemini (google-genai)", "google.genai"),
    ("ui (fastapi)", "fastapi"),
)


def redact_secrets(text: str) -> str:
    """Redact common API key / bearer token patterns from exported trace text."""
    redacted = text
    for pattern, replacement in _SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


# ---------------------------------------------------------------------------
# arcana doctor
# ---------------------------------------------------------------------------


def _is_module_installed(module: str) -> bool:
    """Return True if ``module`` (including dotted submodules) is importable."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def collect_doctor_report(
    *,
    trace_dir: str = "./traces",
    checkpoint_dir: str = "./checkpoints",
    skill_paths: list[str] | None = None,
) -> dict[str, Any]:
    """Gather environment, provider, optional extra, storage, and skill health."""
    providers = {
        name: bool(os.environ.get(env_var))
        for name, env_var in _PROVIDER_ENV_VARS
    }
    extras = {
        label: _is_module_installed(module)
        for label, module in _OPTIONAL_EXTRAS
    }

    trace_path = Path(trace_dir)
    trace_files = list(trace_path.glob("*.jsonl")) if trace_path.exists() else []

    checkpoint_path = Path(checkpoint_dir)
    checkpoint_files = (
        list(checkpoint_path.glob("*.jsonl")) if checkpoint_path.exists() else []
    )

    resolved_skill_paths = list(skill_paths or [])
    if not resolved_skill_paths:
        for default_dir in (Path(".arcana/skills"), Path.home() / ".arcana/skills"):
            if default_dir.exists():
                resolved_skill_paths.append(str(default_dir))

    registry = SkillRegistry.from_paths(resolved_skill_paths) if resolved_skill_paths else SkillRegistry()
    skills = registry.list_skills()
    integrity_failures = [
        s.name for s in skills if not verify_skill_integrity(s)
    ]

    return {
        "arcana_version": __version__,
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "providers": providers,
        "configured_provider_count": sum(1 for ok in providers.values() if ok),
        "optional_extras": extras,
        "trace_dir": {
            "path": str(trace_path),
            "exists": trace_path.exists(),
            "trace_count": len(trace_files),
        },
        "checkpoint_dir": {
            "path": str(checkpoint_path),
            "exists": checkpoint_path.exists(),
            "checkpoint_count": len(checkpoint_files),
        },
        "skills": {
            "paths": resolved_skill_paths,
            "count": len(skills),
            "integrity_failures": integrity_failures,
        },
    }


def run_doctor(
    console: Console,
    *,
    trace_dir: str = "./traces",
    checkpoint_dir: str = "./checkpoints",
    skill_paths: list[str] | None = None,
    as_json: bool = False,
) -> None:
    """Print environment health diagnostics for Arcana."""
    report = collect_doctor_report(
        trace_dir=trace_dir,
        checkpoint_dir=checkpoint_dir,
        skill_paths=skill_paths,
    )
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    console.print(
        Panel(
            f"[bold]Arcana Doctor[/bold]\n"
            f"Version: [cyan]{rich_escape(str(report['arcana_version']))}[/cyan]  |  "
            f"Python: [cyan]{rich_escape(str(report['python_version']))}[/cyan]",
            border_style="cyan",
        )
    )

    prov_table = Table(title="Providers (Environment Keys)")
    prov_table.add_column("Provider", style="bold")
    prov_table.add_column("Env Var")
    prov_table.add_column("Status")
    for name, env_var in _PROVIDER_ENV_VARS:
        configured = report["providers"][name]
        status = "[green]configured[/green]" if configured else "[dim]not set[/dim]"
        prov_table.add_row(rich_escape(name), rich_escape(env_var), status)
    console.print(prov_table)
    console.print()

    extras_table = Table(title="Optional Extras & Local State")
    extras_table.add_column("Component", style="bold")
    extras_table.add_column("Status")
    extras_table.add_column("Details")
    for label, installed in report["optional_extras"].items():
        extras_table.add_row(
            rich_escape(f"extra:{label}"),
            "[green]installed[/green]" if installed else "[dim]not installed[/dim]",
            "",
        )
    td = report["trace_dir"]
    extras_table.add_row(
        "traces",
        "[green]ready[/green]" if td["exists"] else "[dim]not created[/dim]",
        rich_escape(f"{td['path']} ({td['trace_count']} files)"),
    )
    cd = report["checkpoint_dir"]
    extras_table.add_row(
        "checkpoints",
        "[green]ready[/green]" if cd["exists"] else "[dim]not created[/dim]",
        rich_escape(f"{cd['path']} ({cd['checkpoint_count']} files)"),
    )
    sk = report["skills"]
    sk_status = (
        "[red]integrity error[/red]"
        if sk["integrity_failures"]
        else "[green]ok[/green]"
    )
    extras_table.add_row(
        "skills",
        sk_status,
        rich_escape(f"{sk['count']} loaded from {sk['paths'] or ['(default paths absent)']}"),
    )
    console.print(extras_table)


# ---------------------------------------------------------------------------
# arcana trace timeline
# ---------------------------------------------------------------------------


def build_run_timeline(
    events: list[TraceEvent],
    *,
    agent: str | None = None,
    tool: str | None = None,
) -> list[dict[str, Any]]:
    """Build a human-readable chronological timeline of events for a trace run."""
    step_to_turn: dict[str, int] = {}
    for ev in events:
        if ev.event_type == EventType.TURN:
            step = (ev.metadata or {}).get("step")
            if isinstance(step, int):
                step_to_turn[ev.step_id] = step

    entries: list[dict[str, Any]] = []
    for idx, ev in enumerate(events):
        meta = ev.metadata or {}
        source_agent = meta.get("source_agent")
        if agent is not None and source_agent != agent:
            continue

        tool_name = ev.tool_call.name if ev.tool_call is not None else meta.get("tool_name")
        if tool is not None and tool_name != tool:
            continue

        turn_num: int | None = None
        if ev.event_type == EventType.TURN and isinstance(meta.get("step"), int):
            turn_num = meta["step"]
        elif ev.parent_step_id and ev.parent_step_id in step_to_turn:
            turn_num = step_to_turn[ev.parent_step_id]
        elif isinstance(meta.get("turn"), int):
            turn_num = meta["turn"]

        summary = _summarize_timeline_event(ev)
        entries.append(
            {
                "index": idx,
                "timestamp": ev.timestamp.isoformat(),
                "turn": turn_num,
                "event_type": ev.event_type.value,
                "agent": source_agent,
                "model": ev.model,
                "tool": tool_name,
                "summary": summary,
            }
        )
    return entries


def _summarize_timeline_event(ev: TraceEvent) -> str:
    meta = ev.metadata or {}
    et = ev.event_type

    if et == EventType.LLM_CALL:
        parts = [ev.model or meta.get("model") or "llm"]
        if ev.budgets:
            parts.append(f"tokens={ev.budgets.tokens_used}")
        degraded = meta.get("degraded_capabilities")
        if degraded:
            parts.append(f"degraded={degraded}")
        return " | ".join(str(p) for p in parts)

    if et == EventType.TOOL_CALL and ev.tool_call is not None:
        tc = ev.tool_call
        status = "ok" if tc.error is None else f"err({tc.error_category or 'unexpected'})"
        perm = meta.get("permission_decision")
        perm_str = f" perm={perm.get('action')}" if isinstance(perm, dict) else ""
        return f"{tc.name} [{tc.side_effect}] -> {status}{perm_str}"

    if et == EventType.GUARDRAIL_DECISION:
        return f"guardrail {meta.get('action', '?')} on {meta.get('tool_name', '?')}: {meta.get('reason', '')}"

    if et == EventType.CAPABILITY_ADMISSION:
        return f"admission {meta.get('decision', '?')} for {meta.get('tool_name', '?')}"

    if et == EventType.CONTEXT_DECISION:
        dec = meta.get("context_decision")
        if isinstance(dec, dict):
            return (
                f"in={dec.get('messages_in', 0)} out={dec.get('messages_out', 0)} "
                f"compressed={dec.get('compressed_count', 0)}"
            )
        return "context decision"

    if et == EventType.COGNITIVE_PRIMITIVE:
        return f"primitive={meta.get('primitive', '?')}"

    if et == EventType.TURN:
        step = meta.get("step", "?")
        return f"turn {step}"

    if et == EventType.ERROR:
        return str(meta.get("error") or meta.get("message") or "error")

    return str(et.value)


def run_trace_timeline(
    console: Console,
    *,
    trace_path: Path,
    run_id: str,
    agent: str | None = None,
    tool: str | None = None,
    as_json: bool = False,
) -> None:
    """Display a readable per-turn timeline for a trace run."""
    reader = TraceReader(trace_dir=trace_path)
    if not reader.exists(run_id):
        console.print(
            f"[red]Trace not found: {rich_escape(str(trace_path / f'{run_id}.jsonl'))}[/red]"
        )
        raise typer.Exit(1)

    events = reader.read_events(run_id)
    timeline = build_run_timeline(events, agent=agent, tool=tool)
    signals = extract_signals(events)

    if as_json:
        print(
            json.dumps(
                {
                    "run_id": run_id,
                    "event_count": len(timeline),
                    "signals": signals.model_dump(mode="json"),
                    "timeline": timeline,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    table = Table(title=f"Trace Timeline: {rich_escape(run_id)}")
    table.add_column("#", justify="right", style="dim")
    table.add_column("Turn", justify="right")
    table.add_column("Time", style="dim")
    table.add_column("Type", style="bold")
    table.add_column("Agent")
    table.add_column("Detail")

    for entry in timeline:
        turn_str = str(entry["turn"]) if entry["turn"] is not None else "-"
        ts = str(entry["timestamp"])[11:19]
        et = entry["event_type"]
        color = "red" if "error" in et else "cyan" if "tool" in et else "green" if et == "llm_call" else "white"
        table.add_row(
            str(entry["index"]),
            turn_str,
            ts,
            f"[{color}]{rich_escape(str(et))}[/{color}]",
            rich_escape(str(entry["agent"] or "-")),
            rich_escape(str(entry["summary"])),
        )

    console.print(table)
    console.print(
        f"[dim]Signals: llm_calls={signals.llm_calls}, tool_calls={signals.tool_calls}, "
        f"permission_denials={signals.permission_denials}, guardrail_blocks={signals.guardrail_blocks}, "
        f"degraded={signals.provider_degraded}[/dim]"
    )


# ---------------------------------------------------------------------------
# arcana trace bundle-export
# ---------------------------------------------------------------------------


def export_bundle_zip(
    reader: TraceReader,
    bundle_id: str,
    out_path: Path,
    *,
    redact: bool = True,
) -> dict[str, Any]:
    """Export all runs correlated under ``bundle_id`` into a portable zip archive."""
    bundle = reader.read_bundle(bundle_id)
    if bundle is None:
        raise FileNotFoundError(f"Bundle {bundle_id!r} not found in {reader.trace_dir}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    run_manifests: list[dict[str, Any]] = []

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for run_entry in bundle.runs:
            run_file = reader.trace_dir / f"{run_entry.run_id}.jsonl"
            raw_text = run_file.read_text(encoding="utf-8") if run_file.exists() else ""
            exported_text = redact_secrets(raw_text) if redact else raw_text
            zf.writestr(f"traces/{run_entry.run_id}.jsonl", exported_text)

            events = reader.read_events(run_entry.run_id)
            sig = extract_signals(events)
            run_manifests.append(
                {
                    "run_id": run_entry.run_id,
                    "source_agent": run_entry.source_agent,
                    "delegated_by_run_id": run_entry.delegated_by_run_id,
                    "event_count": run_entry.total_events,
                    "tokens": run_entry.total_tokens,
                    "cost_usd": run_entry.total_cost_usd,
                    "signals": sig.model_dump(mode="json"),
                }
            )

        manifest: dict[str, Any] = {
            "schema_version": "1.0",
            "exported_at": datetime.now(UTC).isoformat(),
            "arcana_version": __version__,
            "bundle_id": bundle.bundle_id,
            "redacted": redact,
            "privacy_warning": (
                "Exported traces may still contain private prompts or tool outputs; "
                "review before sharing externally."
            ),
            "total_tokens": bundle.total_tokens,
            "total_cost_usd": bundle.total_cost_usd,
            "runs": run_manifests,
        }
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))

    return manifest


def run_trace_bundle_export(
    console: Console,
    *,
    trace_path: Path,
    bundle_id: str,
    out_path: Path,
    redact: bool = True,
    as_json: bool = False,
) -> None:
    """CLI entrypoint for exporting a session trace bundle to a zip archive."""
    reader = TraceReader(trace_dir=trace_path)
    try:
        manifest = export_bundle_zip(reader, bundle_id, out_path, redact=redact)
    except FileNotFoundError as exc:
        console.print(f"[red]{rich_escape(str(exc))}[/red]")
        raise typer.Exit(1) from None

    if as_json:
        print(
            json.dumps(
                {"output": str(out_path), "manifest": manifest},
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    console.print(
        f"[green]Exported bundle {rich_escape(bundle_id)}[/green] -> "
        f"[bold]{rich_escape(str(out_path))}[/bold] "
        f"({len(manifest['runs'])} runs, redacted={redact})"
    )
    console.print(
        f"[yellow]Privacy warning:[/yellow] {rich_escape(str(manifest['privacy_warning']))}"
    )


# ---------------------------------------------------------------------------
# arcana skills
# ---------------------------------------------------------------------------


def run_skills_command(
    console: Console,
    *,
    action: str,
    name: str | None = None,
    paths: list[str] | None = None,
    as_json: bool = False,
) -> None:
    """List or inspect discovered ``SKILL.md`` capabilities."""
    search_paths = list(paths or [])
    if not search_paths:
        for candidate in (Path(".arcana/skills"), Path.home() / ".arcana/skills"):
            if candidate.exists():
                search_paths.append(str(candidate))

    registry = SkillRegistry.from_paths(search_paths) if search_paths else SkillRegistry()

    if action == "list":
        skills = registry.list_skills()
        if as_json:
            print(
                json.dumps(
                    [
                        {
                            "name": s.name,
                            "description": s.description,
                            "scope": s.scope,
                            "lifecycle_state": s.lifecycle_state.value,
                            "token_estimate": s.token_estimate,
                            "integrity_ok": verify_skill_integrity(s),
                            "digest": s.digest,
                            "source_path": s.source_path,
                        }
                        for s in skills
                    ],
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return

        if not skills:
            console.print("[dim]No skills discovered.[/dim]")
            return

        table = Table(title=f"Skills ({len(skills)})")
        table.add_column("Name", style="bold")
        table.add_column("Scope")
        table.add_column("Lifecycle")
        table.add_column("Integrity")
        table.add_column("Tokens", justify="right")
        table.add_column("Description")
        for s in skills:
            integrity = "[green]ok[/green]" if verify_skill_integrity(s) else "[red]FAIL[/red]"
            table.add_row(
                rich_escape(s.name),
                rich_escape(s.scope),
                rich_escape(s.lifecycle_state.value),
                integrity,
                str(s.token_estimate),
                rich_escape(s.description[:60]),
            )
        console.print(table)
        return

    if action == "show" and name:
        skill = registry.get(name)
        if skill is None:
            console.print(f"[red]Skill not found: {rich_escape(name)}[/red]")
            raise typer.Exit(1)

        if as_json:
            data = skill.model_dump(mode="json")
            data["integrity_ok"] = verify_skill_integrity(skill)
            print(json.dumps(data, ensure_ascii=False, indent=2))
            return

        console.print(
            Panel(
                f"[bold]{rich_escape(skill.name)}[/bold] ({rich_escape(skill.lifecycle_state.value)})\n"
                f"Description: {rich_escape(skill.description)}\n"
                f"When to use: {rich_escape(skill.when_to_use or '-')}\n"
                f"Scope: {rich_escape(skill.scope)} | Trust: {rich_escape(skill.trust_scope)} | "
                f"Integrity: {'ok' if verify_skill_integrity(skill) else 'FAIL'}\n"
                f"Source: {rich_escape(str(skill.source_path))}\n"
                f"Digest: {rich_escape(str(skill.digest))}\n\n"
                f"{rich_escape(skill.body)}",
                title="Skill Spec",
                border_style="cyan",
            )
        )
        return

    console.print("[red]Usage: arcana skills list [--path DIR] | show <name> [--path DIR][/red]")
    raise typer.Exit(1)


# ---------------------------------------------------------------------------
# arcana eval signals / propose
# ---------------------------------------------------------------------------


def run_eval_signals(
    console: Console,
    *,
    run_id: str,
    trace_dir: str = "./traces",
    as_json: bool = False,
) -> None:
    """Extract and print deterministic F5 ``TraceSignals`` for a trace run."""
    reader = TraceReader(trace_dir=trace_dir)
    if not reader.exists(run_id):
        console.print(
            f"[red]Trace not found: {rich_escape(str(Path(trace_dir) / f'{run_id}.jsonl'))}[/red]"
        )
        raise typer.Exit(1)

    events = reader.read_events(run_id)
    sig = extract_signals(events)

    if as_json:
        print(json.dumps(sig.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return

    table = Table(title=f"Trace Signals: {rich_escape(run_id)}")
    table.add_column("Signal", style="bold")
    table.add_column("Value")
    rows = [
        ("trace_available", str(sig.trace_available)),
        ("llm_calls", str(sig.llm_calls)),
        ("tool_calls", str(sig.tool_calls)),
        ("write_tool_calls", str(sig.write_tool_calls)),
        ("imported_capability_calls", str(sig.imported_capability_calls)),
        ("permission_denials", str(sig.permission_denials)),
        ("permission_asks", str(sig.permission_asks)),
        ("guardrail_blocks", str(sig.guardrail_blocks)),
        ("guardrail_warns", str(sig.guardrail_warns)),
        ("capability_downgrades", str(sig.capability_downgrades)),
        ("provider_degraded", f"{sig.provider_degraded} ({sig.degraded_capabilities})"),
        ("tool_error_categories", json.dumps(sig.tool_error_categories)),
        ("context_loss_ratio", f"{sig.context_loss_ratio:.3f} (min={sig.context_fidelity_min or 'L0'})"),
        ("signals_digest", sig.signals_digest),
    ]
    for k, v in rows:
        table.add_row(rich_escape(k), rich_escape(v))
    console.print(table)


def run_eval_propose(
    console: Console,
    *,
    run_ids: list[str],
    trace_dir: str,
    target_kind: str,
    target_id: str,
    candidate_file: Path,
    out_dir: Path,
    rationale: str = "",
    as_json: bool = False,
) -> None:
    """Generate an offline Constitution v3.7 ``EvolutionProposal`` artifact packet."""
    try:
        kind = EvolutionTargetKind(target_kind)
    except ValueError:
        valid = ", ".join(k.value for k in EvolutionTargetKind)
        console.print(
            f"[red]Invalid target kind {rich_escape(repr(target_kind))}. Valid: {rich_escape(valid)}[/red]"
        )
        raise typer.Exit(1) from None

    if not candidate_file.is_file():
        console.print(f"[red]Candidate file not found: {rich_escape(str(candidate_file))}[/red]")
        raise typer.Exit(1)

    candidate_content = candidate_file.read_text(encoding="utf-8")
    try:
        bundle = build_evidence_bundle_from_traces(
            trace_dir,
            run_ids,
            target_kind=kind,
            target_ref=target_id,
        )
        patch_fmt: Literal["unified_diff", "skill_md", "json_patch"] = (
            "skill_md" if kind == EvolutionTargetKind.SKILL else "unified_diff"
        )
        proposal = create_proposal(
            target=EvolutionTarget(kind=kind, identifier=target_id),
            candidate_content=candidate_content,
            patch_format=patch_fmt,
            bundle=bundle,
            rationale=rationale,
        )
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]{rich_escape(str(exc))}[/red]")
        raise typer.Exit(1) from None

    packet_dir = write_proposal_artifact(
        out_dir,
        proposal=proposal,
        bundle=bundle,
        candidate_content=candidate_content,
    )

    if as_json:
        print(
            json.dumps(
                {
                    "packet_dir": str(packet_dir),
                    "proposal": proposal.model_dump(mode="json"),
                    "bundle": bundle.model_dump(mode="json"),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    console.print(
        f"[green]Created offline evolution proposal[/green] "
        f"[bold]{rich_escape(proposal.proposal_id)}[/bold] "
        f"-> {rich_escape(str(packet_dir))}"
    )
    console.print(
        f"  Target: {rich_escape(proposal.target.kind.value)} "
        f"({rich_escape(proposal.target.identifier)}) | "
        f"Authority: [bold]{rich_escape(proposal.authority_class.value)}[/bold] | "
        f"Human approval required: {proposal.requires_human_approval}"
    )


def run_eval_evolve(
    console: Console,
    *,
    run_ids: list[str],
    trace_dir: str,
    skill_path: Path,
    out_dir: Path,
    provider: str = "deepseek",
    model: str | None = None,
    as_json: bool = False,
) -> None:
    """Use an offline LLM to draft a Constitution v3.7 SKILL.md proposal from traces."""
    import asyncio

    import arcana
    from arcana.eval.proposer import OfflineSkillProposer

    async def _run() -> Any:
        api_key_env = {
            "deepseek": "DEEPSEEK_API_KEY",
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "kimi": "KIMI_API_KEY",
            "glm": "GLM_API_KEY",
            "minimax": "MINIMAX_API_KEY",
        }.get(provider, f"{provider.upper()}_API_KEY")
        api_key = os.environ.get(api_key_env, "")
        if not api_key and provider != "ollama":
            raise ValueError(
                f"Provider {provider!r} requires environment variable {api_key_env} to be set."
            )
        prov_cfg: str | dict[str, str] = (
            {"api_key": api_key, "model": model} if model else api_key
        )
        rt = arcana.Runtime(
            providers={provider: prov_cfg},
            config=arcana.RuntimeConfig(default_provider=provider),
        )
        try:
            proposer = OfflineSkillProposer(runtime=rt)
            return await proposer.propose(
                trace_dir=trace_dir,
                run_ids=run_ids,
                skill_path=skill_path,
                output_dir=out_dir,
            )
        finally:
            await rt.close()

    try:
        gen = asyncio.run(_run())
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]{rich_escape(str(exc))}[/red]")
        raise typer.Exit(1) from None

    if as_json:
        print(json.dumps(gen.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return

    console.print(
        f"[green]Drafted offline skill evolution proposal[/green] "
        f"[bold]{rich_escape(gen.proposal.proposal_id)}[/bold] -> "
        f"{rich_escape(str(gen.packet_dir))}"
    )
    console.print(
        f"  Authority: [bold]{rich_escape(gen.proposal.authority_class.value)}[/bold] | "
        f"Human approval required: {gen.proposal.requires_human_approval}"
    )
    if gen.unified_diff:
        console.print(
            Panel(
                rich_escape(gen.unified_diff.strip()),
                title="Candidate Diff",
                border_style="cyan",
            )
        )
