"""Single-turn trace explanation and causal flow DAG CLI views."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer
from rich.console import Console

from arcana.cli._console import console as _default_console


def _trace_explain(
    *,
    trace_path: Path,
    run_id: str,
    turn: int,
    as_json: bool,
    console: Console | None = None,
) -> None:
    """Single-turn full-story view.

    Prints everything needed to debug one turn: inputs summary, context
    decision, LLM thinking + assistant text, tool calls + results,
    TurnAssessment verdict, budget delta. Degrades gracefully when
    PROMPT_SNAPSHOT is absent (i.e. when ``trace_include_prompt_snapshots``
    was off during the run).
    """
    from arcana.trace.reader import TraceReader

    active_console = console or _default_console

    reader = TraceReader(trace_dir=trace_path)
    if not reader.exists(run_id):
        active_console.print(f"[red]Trace not found: {trace_path / (run_id + '.jsonl')}[/red]")
        raise typer.Exit(1)

    bundle = reader.collect_turn(run_id, turn)
    turn_event = bundle["turn_event"]
    if turn_event is None:
        available = reader.list_turns(run_id)
        active_console.print(f"[red]No TURN event for turn={turn} in run {run_id}[/red]")
        if available:
            active_console.print(f"[dim]Turns with events: {available}[/dim]")
        raise typer.Exit(1)

    if as_json:
        active_console.print(
            json.dumps(
                {
                    "run_id": run_id,
                    "turn": turn,
                    "turn_event": turn_event.model_dump(mode="json"),
                    "context_decision": (
                        bundle["context_decision"].model_dump(mode="json")
                        if bundle["context_decision"]
                        else None
                    ),
                    "prompt_snapshot": (
                        bundle["prompt_snapshot"].model_dump(mode="json")
                        if bundle["prompt_snapshot"]
                        else None
                    ),
                    "tool_calls": [e.model_dump(mode="json") for e in bundle["tool_calls"]],
                    "cognitive": [e.model_dump(mode="json") for e in bundle["cognitive"]],
                    "errors": [e.model_dump(mode="json") for e in bundle["errors"]],
                },
                indent=2,
                default=str,
            )
        )
        return

    # Header
    meta = turn_event.metadata or {}
    facts = meta.get("facts", {}) or {}
    assessment = meta.get("assessment", {}) or {}
    model = (
        turn_event.model
        or facts.get("model")
        or (
            (bundle["prompt_snapshot"].metadata or {}).get("prompt_snapshot", {}).get("model")
            if bundle["prompt_snapshot"]
            else None
        )
        or "?"
    )

    source_agent = (meta.get("source_agent") or "") if meta else ""
    agent_label = f" [dim]\\[{source_agent}][/dim]" if source_agent else ""
    active_console.print(
        f"[bold]Turn {turn}[/bold] — run [dim]{run_id}[/dim] · model [cyan]{model}[/cyan]{agent_label}"
    )
    active_console.print(f"[dim]step_id={turn_event.step_id}[/dim]")
    active_console.print()

    # Inputs (context decision + prompt snapshot)
    active_console.print("[bold yellow]Inputs[/bold yellow]")
    cd = bundle["context_decision"]
    if cd is not None:
        cdm = cd.metadata or {}
        rep = cdm.get("context_report") or {}
        msgs_in = rep.get("messages_in", "?")
        msgs_out = rep.get("messages_out", "?")
        compressed = rep.get("compressed_count", 0)
        tokens_in = rep.get("input_tokens")
        tokens_out = rep.get("output_tokens")
        line = f"  messages: {msgs_in} → {msgs_out}"
        if compressed:
            line += f"  ({compressed} compressed)"
        if tokens_in is not None and tokens_out is not None:
            line += f"  · tokens: {tokens_in} → {tokens_out}"
        active_console.print(line)
        explanation = cdm.get("explanation")
        if explanation:
            active_console.print(f"  [dim]{explanation}[/dim]")
        decision_dump = cdm.get("context_decision") or {}
        if isinstance(decision_dump, dict):
            pinned = [
                d for d in decision_dump.get("decisions", []) if d.get("reason") == "pinned"
            ]
            for d in pinned:
                active_console.print(
                    f"  [bright_magenta][PIN][/bright_magenta] "
                    f"[{d.get('index', '?')}] {d.get('role', '?')} "
                    f"{d.get('token_count_before', 0)} tokens (kept at L0)"
                )
    else:
        active_console.print("  [dim]<no context decision recorded>[/dim]")

    ps = bundle["prompt_snapshot"]
    if ps is not None:
        snap = (ps.metadata or {}).get("prompt_snapshot") or {}
        messages = snap.get("messages", [])
        tools = snap.get("tools", [])
        active_console.print(f"  prompt: {len(messages)} messages, {len(tools)} tools available")
        for i, m in enumerate(messages[-3:]):  # last 3 messages preview
            role = m.get("role", "?")
            content = m.get("content") or ""
            if isinstance(content, list):
                parts = [
                    c.get("text", "")
                    for c in content
                    if isinstance(c, dict) and c.get("type") == "text"
                ]
                content = " ".join(parts)
            preview = (content or "").strip().replace("\n", " ")
            if len(preview) > 120:
                preview = preview[:120] + "…"
            active_console.print(
                f"    [dim][-{len(messages) - (len(messages) - 3) - i}][/dim] [cyan]{role}[/cyan]: {preview}"
            )
    else:
        active_console.print(
            "  [dim]<prompt snapshot not recorded — enable dev_mode=True or "
            "trace_include_prompt_snapshots=True for full inputs>[/dim]"
        )
    active_console.print()

    # LLM output
    active_console.print("[bold cyan]LLM output[/bold cyan]")
    thinking = facts.get("thinking") or ""
    if thinking:
        preview = thinking.strip().replace("\n", " ")
        if len(preview) > 500:
            preview = preview[:500] + "…"
        active_console.print(f"  [italic dim]thinking:[/italic dim] {preview}")
    assistant_text = facts.get("assistant_text") or ""
    if assistant_text:
        preview = assistant_text.strip().replace("\n", " ")
        if len(preview) > 500:
            preview = preview[:500] + "…"
        active_console.print(f"  text: {preview}")
    tool_call_requests = facts.get("tool_calls") or []
    if tool_call_requests:
        active_console.print(f"  tool_calls: {len(tool_call_requests)}")
        for tc in tool_call_requests:
            name = tc.get("name", "?")
            args = tc.get("arguments") or ""
            if len(args) > 120:
                args = args[:120] + "…"
            active_console.print(f"    [yellow]→ {name}[/yellow]({args})")
    if not thinking and not assistant_text and not tool_call_requests:
        active_console.print("  [dim]<empty>[/dim]")
    active_console.print()

    # Tool results
    tool_events = bundle["tool_calls"]
    if tool_events:
        active_console.print(f"[bold yellow]Tool results[/bold yellow] ({len(tool_events)})")
        for ev in tool_events:
            tc = ev.tool_call
            if tc is None:
                continue
            mark = "[red]✗[/red]" if tc.error else "[green]✓[/green]"
            dur = f"{tc.duration_ms}ms" if tc.duration_ms is not None else ""
            detail = ""
            if tc.error:
                detail = f"  [red]error:[/red] {tc.error}"
            elif tc.result_digest:
                detail = f"  digest={tc.result_digest}"
            active_console.print(f"  {mark} [yellow]{tc.name}[/yellow] {dur}{detail}")
        active_console.print()

    # Cognitive
    cog_events = bundle["cognitive"]
    if cog_events:
        active_console.print("[bold bright_magenta]Cognitive[/bold bright_magenta]")
        for ev in cog_events:
            em = ev.metadata or {}
            prim = em.get("primitive", "?")
            args = em.get("args") or {}
            result = em.get("result") or {}
            if prim == "recall":
                tgt = args.get("turn")
                n = len(result.get("messages", []) or [])
                status = f"→ {n} messages" if result.get("found") else "→ not found"
                active_console.print(f"  recall turn={tgt} {status}")
            elif prim == "pin":
                if result.get("pinned"):
                    active_console.print(
                        f"  pin pin_id={result.get('pin_id')} label={result.get('label')!r}"
                    )
                else:
                    active_console.print(
                        f"  [red]pin REJECTED[/red] reason={result.get('reason')}"
                    )
            elif prim == "unpin":
                ok = result.get("unpinned")
                active_console.print(
                    f"  unpin pin_id={args.get('pin_id')} {'ok' if ok else '(unknown id)'}"
                )
        active_console.print()

    # Verdict
    active_console.print("[bold green]Runtime verdict[/bold green]")
    completed = assessment.get("completed", False)
    failed = assessment.get("failed", False)
    confidence = assessment.get("confidence")
    reason = assessment.get("completion_reason")
    active_console.print(f"  completed: {completed}   failed: {failed}")
    if confidence is not None:
        active_console.print(f"  confidence: {confidence}")
    if reason:
        active_console.print(f"  completion_reason: {reason}")

    # Errors attached to this turn
    err_events = bundle["errors"]
    if err_events:
        active_console.print()
        active_console.print(f"[bold red]Errors[/bold red] ({len(err_events)})")
        for ev in err_events:
            em = ev.metadata or {}
            msg = em.get("message") or em.get("error") or str(em)
            active_console.print(f"  [red]{msg}[/red]")


def _trace_flow(
    *,
    trace_path: Path,
    run_id: str,
    as_json: bool,
    console: Console | None = None,
) -> None:
    """ASCII DAG of a run — turn → tools → turn chain.

    Walks the causal chain via parent_step_id. Falls back to turn number
    ordering when parent links are missing (legacy traces).
    """
    from arcana.contracts.trace import EventType
    from arcana.trace.reader import TraceReader

    active_console = console or _default_console

    reader = TraceReader(trace_dir=trace_path)
    if not reader.exists(run_id):
        active_console.print(f"[red]Trace not found: {trace_path / (run_id + '.jsonl')}[/red]")
        raise typer.Exit(1)

    events = reader.read_events(run_id)
    if not events:
        active_console.print("[dim]<empty trace>[/dim]")
        return

    turn_events = [e for e in events if e.event_type == EventType.TURN]
    turn_events.sort(key=lambda e: (e.metadata or {}).get("step", 0))

    tools_by_parent: dict[str, list[Any]] = {}
    for e in events:
        if e.event_type == EventType.TOOL_CALL and e.parent_step_id:
            tools_by_parent.setdefault(e.parent_step_id, []).append(e)

    stop_reason = None
    for e in reversed(events):
        if e.stop_reason:
            stop_reason = e.stop_reason.value
            break
    if stop_reason is None and turn_events:
        last_assessment = (turn_events[-1].metadata or {}).get("assessment") or {}
        if last_assessment.get("completed"):
            stop_reason = "completed"
        elif last_assessment.get("failed"):
            stop_reason = "failed"

    if as_json:
        payload = {
            "run_id": run_id,
            "turns": [
                {
                    "turn": (e.metadata or {}).get("step"),
                    "step_id": e.step_id,
                    "parent_step_id": e.parent_step_id,
                    "model": e.model,
                    "tool_calls": [
                        {
                            "name": te.tool_call.name if te.tool_call else None,
                            "error": te.tool_call.error if te.tool_call else None,
                            "duration_ms": te.tool_call.duration_ms if te.tool_call else None,
                        }
                        for te in tools_by_parent.get(e.step_id, [])
                    ],
                }
                for e in turn_events
            ],
            "stop": stop_reason,
        }
        active_console.print(json.dumps(payload, indent=2, default=str))
        return

    active_console.print(
        f"[bold]Flow[/bold] — run [dim]{run_id}[/dim] · {len(turn_events)} turns"
    )
    active_console.print()
    for i, e in enumerate(turn_events):
        step = (e.metadata or {}).get("step", i + 1)
        assessment = (e.metadata or {}).get("assessment") or {}
        facts = (e.metadata or {}).get("facts") or {}
        n_tool_calls = len(facts.get("tool_calls") or [])
        status = ""
        if assessment.get("completed"):
            status = " [green](completed)[/green]"
        elif assessment.get("failed"):
            status = " [red](failed)[/red]"
        active_console.print(
            f"  [cyan]Turn {step}[/cyan]{status}  [dim]{e.model or '?'}[/dim]"
        )
        tool_events = tools_by_parent.get(e.step_id, [])
        for te in tool_events:
            tc = te.tool_call
            if tc is None:
                continue
            mark = "[red]✗[/red]" if tc.error else "[green]✓[/green]"
            dur = f" {tc.duration_ms}ms" if tc.duration_ms is not None else ""
            active_console.print(f"    ├─ {mark} [yellow]{tc.name}[/yellow]{dur}")
        # Legacy fallback: show claimed tool call count when no parent_step_id links
        if not tool_events and n_tool_calls:
            active_console.print(
                f"    ├─ [dim]{n_tool_calls} tool calls (legacy trace, no parent_step_id)[/dim]"
            )
        if i < len(turn_events) - 1:
            active_console.print("    │")
    if stop_reason:
        active_console.print(f"  [dim]→ stop: {stop_reason}[/dim]")
