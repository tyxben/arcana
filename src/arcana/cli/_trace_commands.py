"""Trace CLI dispatcher and listing/show/summary/bundle/serve handlers."""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from arcana.cli._console import console as _default_console
from arcana.cli._trace_inspect import _trace_explain, _trace_flow
from arcana.cli._trace_replay import _trace_pool_replay, _trace_replay


def dispatch_trace(
    *,
    action: str,
    run_id: str | None,
    trace_dir: str,
    port: int,
    last: int,
    errors: bool,
    tools: bool,
    llm: bool,
    context: bool,
    cognitive: bool,
    turn: int | None,
    prompt_only: bool,
    decision_only: bool,
    as_json: bool,
    agent: str | None,
    tool: str | None,
    out: str | None,
    no_redact: bool,
    explain: bool,
    console: Console | None = None,
) -> None:
    """Dispatch `arcana trace` sub-actions."""
    active_console = console or _default_console
    trace_path = Path(trace_dir)

    if action == "serve":
        _trace_serve(trace_dir=trace_dir, port=port, console=active_console)
        return

    if action == "list":
        _trace_list(trace_path=trace_path, trace_dir=trace_dir, console=active_console)

    elif action == "summary":
        _trace_summary(trace_path, last, console=active_console)

    elif action == "show" and run_id:
        _trace_show(
            trace_path=trace_path,
            run_id=run_id,
            errors=errors,
            tools=tools,
            llm=llm,
            context=context,
            cognitive=cognitive,
            agent=agent,
            explain=explain,
            console=active_console,
        )

    elif action == "replay" and run_id:
        _trace_replay(
            trace_path=trace_path,
            run_id=run_id,
            turn=turn,
            prompt_only=prompt_only,
            decision_only=decision_only,
            as_json=as_json,
            agent=agent,
            console=active_console,
        )

    elif action == "pool-replay" and run_id:
        _trace_pool_replay(
            trace_path=trace_path,
            run_id=run_id,
            turn=turn,
            agent=agent,
            prompt_only=prompt_only,
            decision_only=decision_only,
            as_json=as_json,
            console=active_console,
        )

    elif action == "explain" and run_id:
        if turn is None:
            active_console.print("[red]--turn N is required for explain[/red]")
            raise typer.Exit(1)
        _trace_explain(
            trace_path=trace_path,
            run_id=run_id,
            turn=turn,
            as_json=as_json,
            console=active_console,
        )

    elif action == "flow" and run_id:
        _trace_flow(
            trace_path=trace_path,
            run_id=run_id,
            as_json=as_json,
            console=active_console,
        )

    elif action == "timeline" and run_id:
        from arcana.cli.dx import run_trace_timeline

        run_trace_timeline(
            active_console,
            trace_path=trace_path,
            run_id=run_id,
            agent=agent,
            tool=tool,
            as_json=as_json,
        )

    elif action == "bundles":
        _trace_bundles(trace_path=trace_path, as_json=as_json, console=active_console)

    elif action == "bundle" and run_id:
        if out:
            from arcana.cli.dx import run_trace_bundle_export

            run_trace_bundle_export(
                active_console,
                trace_path=trace_path,
                bundle_id=run_id,
                out_path=Path(out),
                redact=not no_redact,
                as_json=as_json,
            )
        else:
            _trace_bundle_show(
                trace_path=trace_path,
                bundle_id=run_id,
                as_json=as_json,
                console=active_console,
            )

    elif action == "bundle-export" and run_id:
        from arcana.cli.dx import run_trace_bundle_export

        export_path = Path(out) if out else Path(f"{run_id}.zip")
        run_trace_bundle_export(
            active_console,
            trace_path=trace_path,
            bundle_id=run_id,
            out_path=export_path,
            redact=not no_redact,
            as_json=as_json,
        )

    else:
        active_console.print(
            "[red]Usage: arcana trace list | show <run_id> [--agent NAME] [--errors --explain] | "
            "summary | serve | replay <run_id> --turn N [--agent NAME] | "
            "pool-replay <run_id> [--agent NAME --turn N] | "
            "explain <run_id> --turn N | flow <run_id> | timeline <run_id> | "
            "bundles | bundle <bundle_id> | bundle-export <bundle_id> --out FILE.zip[/red]"
        )


def _trace_serve(
    *,
    trace_dir: str,
    port: int,
    console: Console | None = None,
) -> None:
    """Start the optional web trace viewer."""
    active_console = console or _default_console
    try:
        from arcana.trace.web import serve_traces
    except ImportError:
        active_console.print("[red]Error: UI dependencies not installed.[/red]")
        active_console.print("Install with: pip install arcana-agent[ui]")
        raise typer.Exit(1) from None
    active_console.print(f"[bold]Starting Trace Viewer[/bold] on http://127.0.0.1:{port}")
    active_console.print(f"Trace dir: {trace_dir}")
    serve_traces(trace_dir=trace_dir, port=port)


def _trace_list(
    *,
    trace_path: Path,
    trace_dir: str,
    console: Console | None = None,
) -> None:
    """List recent trace files in ``trace_path``."""
    active_console = console or _default_console
    if not trace_path.exists():
        active_console.print(f"[dim]No traces found in {trace_dir}[/dim]")
        return

    files = sorted(trace_path.glob("*.jsonl"), reverse=True)
    if not files:
        active_console.print("[dim]No trace files found[/dim]")
        return

    table = Table(title="Traces")
    table.add_column("Run ID")
    table.add_column("File")
    table.add_column("Size")
    table.add_column("Modified")

    for f in files[:20]:
        mtime = datetime.datetime.fromtimestamp(f.stat().st_mtime)
        table.add_row(
            f.stem,
            f.name,
            f"{f.stat().st_size:,} bytes",
            mtime.strftime("%Y-%m-%d %H:%M"),
        )
    active_console.print(table)


def _trace_show(
    *,
    trace_path: Path,
    run_id: str,
    errors: bool,
    tools: bool,
    llm: bool,
    context: bool,
    cognitive: bool,
    agent: str | None,
    explain: bool,
    console: Console | None = None,
) -> None:
    """Display filtered events for a single trace run."""
    active_console = console or _default_console
    trace_file = trace_path / f"{run_id}.jsonl"
    if not trace_file.exists():
        active_console.print(f"[red]Trace not found: {trace_file}[/red]")
        raise typer.Exit(1)

    all_events = []
    with open(trace_file) as fh:
        for line in fh:
            if line.strip():
                all_events.append(json.loads(line))

    # Apply filters
    filter_types: set[str] | None = None
    if errors or tools or llm or context or cognitive:
        filter_types = set()
        if errors:
            filter_types.add("error")
        if tools:
            filter_types.add("tool_call")
        if llm:
            filter_types.add("llm_call")
        if context:
            filter_types.add("context_decision")
        if cognitive:
            filter_types.add("cognitive_primitive")

    events = all_events
    if filter_types is not None:
        events = [e for e in all_events if e.get("event_type", "") in filter_types]
    # v0.8.0 — optional pool-agent scoping via metadata.source_agent
    if agent is not None:
        events = [
            e for e in events if (e.get("metadata", {}) or {}).get("source_agent") == agent
        ]

    active_console.print(
        f"[bold]Trace: {run_id}[/bold]" + (f" [dim](agent={agent})[/dim]" if agent else "")
    )
    active_console.print(
        f"Events: {len(events)}"
        + (f" (filtered from {len(all_events)})" if filter_types or agent else "")
    )
    active_console.print()

    for i, event in enumerate(events):
        event_type = event.get("event_type", "unknown")
        timestamp = event.get("timestamp", "")[:19]
        model = event.get("model", "")

        if "complete" in event_type:
            style = "green"
        elif "error" in event_type:
            style = "red"
        elif "context_decision" in event_type:
            style = "magenta"
        elif "cognitive_primitive" in event_type:
            style = "bright_magenta"
        elif "llm" in event_type:
            style = "cyan"
        elif "tool" in event_type:
            style = "yellow"
        else:
            style = "dim"
        # v0.8.0 — show [agent] tag when the event came from a pool member
        source_agent = (event.get("metadata", {}) or {}).get("source_agent")
        agent_tag = f" [dim]\\[{source_agent}][/dim]" if source_agent else ""
        active_console.print(
            f"  [{style}]{i + 1:3d}. {event_type:20s}[/{style}]{agent_tag} {timestamp} {model}"
        )

        # Show context decision details
        if event_type == "context_decision" and context:
            meta = event.get("metadata", {})
            explanation = meta.get("explanation", "")
            compressed = meta.get("compressed_count", 0)
            active_console.print(f"       [dim]{explanation}[/dim]")
            if compressed > 0:
                msgs_in = meta.get("messages_in", 0)
                msgs_out = meta.get("messages_out", 0)
                active_console.print(
                    f"       [dim]messages: {msgs_in} → {msgs_out} ({compressed} compressed)[/dim]"
                )
            # v0.7.0 — flag pinned entries with [PIN]
            decision = meta.get("context_decision", {})
            if isinstance(decision, dict):
                for d in decision.get("decisions", []):
                    if d.get("reason") == "pinned":
                        role = d.get("role", "?")
                        before = d.get("token_count_before", 0)
                        active_console.print(
                            f"       [bright_magenta][PIN][/bright_magenta] "
                            f"[{d.get('index', '?')}] {role} "
                            f"{before} tokens (kept at L0)"
                        )

        # Show cognitive primitive details
        if event_type == "cognitive_primitive" and cognitive:
            meta = event.get("metadata", {})
            primitive = meta.get("primitive", "?")
            args = meta.get("args", {}) or {}
            result = meta.get("result", {}) or {}
            if primitive == "recall":
                turn_val = args.get("turn")
                found = result.get("found")
                msg_count = len(result.get("messages", []) or [])
                note = result.get("note") or ""
                status = f"→ {msg_count} messages" if found else f"→ {note}"
                active_console.print(
                    f"       [bright_magenta]recall[/bright_magenta] "
                    f"turn={turn_val} {status}"
                )
            elif primitive == "pin":
                pid = result.get("pin_id")
                label = result.get("label") or "(no label)"
                pinned = result.get("pinned")
                if pinned:
                    active_console.print(
                        f"       [bright_magenta]pin[/bright_magenta] "
                        f"pin_id={pid} label={label!r}"
                    )
                else:
                    reason = result.get("reason", "?")
                    active_console.print(f"       [red]pin REJECTED[/red] reason={reason}")
            elif primitive == "unpin":
                pid = args.get("pin_id")
                unpinned = result.get("unpinned")
                active_console.print(
                    f"       [bright_magenta]unpin[/bright_magenta] "
                    f"pin_id={pid} {'ok' if unpinned else '(unknown id)'}"
                )

    # --errors --explain: auto-unfold explain view for each error's turn
    if errors and explain:
        from arcana.trace.reader import TraceReader

        reader = TraceReader(trace_dir=trace_path)
        all_typed = reader.read_events(run_id)
        # Map turn step_id → turn number
        turn_by_step = {
            ev.step_id: (ev.metadata or {}).get("step")
            for ev in all_typed
            if ev.event_type.value == "turn"
        }
        # For each error event, resolve its turn via parent_step_id
        error_events = [ev for ev in all_typed if ev.event_type.value == "error"]
        seen_turns: set[int] = set()
        for ev in error_events:
            t_num = turn_by_step.get(ev.parent_step_id or "")
            if not isinstance(t_num, int) or t_num in seen_turns:
                continue
            seen_turns.add(t_num)
            active_console.print()
            active_console.print(f"[bold red]━━ Error at turn {t_num} ━━[/bold red]")
            _trace_explain(
                trace_path=trace_path,
                run_id=run_id,
                turn=t_num,
                as_json=False,
                console=active_console,
            )
        if error_events and not seen_turns:
            active_console.print(
                "[dim]No error events have parent_step_id linking them to a turn.[/dim]"
            )


def _trace_bundles(
    trace_path: Path,
    as_json: bool = False,
    *,
    console: Console | None = None,
) -> None:
    """List session bundles -- runs correlated by ``bundle_id`` metadata."""
    from arcana.trace.reader import TraceReader

    active_console = console or _default_console

    reader = TraceReader(trace_dir=trace_path)
    bundles = reader.list_bundles()

    if as_json:
        active_console.print(json.dumps([b.model_dump() for b in bundles], indent=2))
        return

    if not bundles:
        active_console.print(
            "[dim]No session bundles found (no runs carry bundle_id metadata).[/dim]"
        )
        return

    table = Table(title="Session Bundles")
    table.add_column("Bundle ID")
    table.add_column("Runs", justify="right")
    table.add_column("Agents")
    table.add_column("Tokens", justify="right")
    table.add_column("Cost (USD)", justify="right")
    for b in bundles:
        table.add_row(
            b.bundle_id,
            str(b.run_count),
            ", ".join(b.agents) or "[dim]-[/dim]",
            f"{b.total_tokens:,}",
            f"{b.total_cost_usd:.4f}",
        )
    active_console.print(table)
    active_console.print("[dim]Inspect one with: arcana trace bundle <bundle_id>[/dim]")


def _trace_bundle_show(
    trace_path: Path,
    bundle_id: str,
    as_json: bool = False,
    *,
    console: Console | None = None,
) -> None:
    """Show the runs in one session bundle and their parent/child links."""
    from arcana.trace.reader import TraceReader

    active_console = console or _default_console

    reader = TraceReader(trace_dir=trace_path)
    bundle = reader.read_bundle(bundle_id)

    if bundle is None:
        if as_json:
            active_console.print("null")
        else:
            active_console.print(f"[red]Bundle not found: {bundle_id}[/red]")
        raise typer.Exit(1)

    if as_json:
        active_console.print(json.dumps(bundle.model_dump(), indent=2))
        return

    active_console.print(f"[bold]Bundle:[/bold] {bundle.bundle_id}")
    active_console.print(
        f"[dim]{bundle.run_count} runs · agents: "
        f"{', '.join(bundle.agents) or '-'} · "
        f"{bundle.total_tokens:,} tokens · "
        f"${bundle.total_cost_usd:.4f}[/dim]"
    )

    table = Table(title="Runs")
    table.add_column("Run ID")
    table.add_column("Agent")
    table.add_column("Delegated by")
    table.add_column("Events", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Started")
    for r in bundle.runs:
        table.add_row(
            r.run_id,
            r.source_agent or "[dim]-[/dim]",
            r.delegated_by_run_id or "[dim]-[/dim]",
            str(r.total_events),
            f"{r.total_tokens:,}",
            (r.start_time or "")[:19],
        )
    active_console.print(table)
    active_console.print("[dim]Replay a run with: arcana trace show <run_id>[/dim]")


def _trace_summary(
    trace_path: Path,
    last: int,
    *,
    console: Console | None = None,
) -> None:
    """Display aggregate metrics from trace files."""
    from arcana.contracts.trace import TraceEvent
    from arcana.observability.metrics import MetricsCollector

    active_console = console or _default_console

    if not trace_path.exists():
        active_console.print(f"[dim]No traces found in {trace_path}[/dim]")
        return

    files = sorted(trace_path.glob("*.jsonl"), reverse=True)
    if last > 0:
        files = files[:last]
    if not files:
        active_console.print("[dim]No trace files found[/dim]")
        return

    summaries = []
    for f in files:
        events = []
        with open(f) as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    events.append(TraceEvent.model_validate_json(line))
                except Exception:
                    pass  # Skip malformed lines
        if events:
            summaries.append(MetricsCollector.summarize_run(events))

    if not summaries:
        active_console.print("[dim]No valid traces found[/dim]")
        return

    agg = MetricsCollector.aggregate(summaries)

    active_console.print(f"[bold]Trace Summary[/bold] ({agg.count} runs)")
    active_console.print()

    table = Table(show_header=False)
    table.add_column("Metric", style="bold")
    table.add_column("Value")

    table.add_row("Total runs", str(agg.count))
    table.add_row("Avg tokens", f"{agg.avg_tokens:,.0f}")
    table.add_row("Avg cost", f"${agg.avg_cost_usd:.4f}")
    table.add_row("Avg duration", f"{agg.avg_duration_ms:,.0f} ms")
    table.add_row("P95 duration", f"{agg.p95_duration_ms:,.0f} ms")
    table.add_row("Success rate", f"{agg.success_rate:.0%}")
    table.add_row("Error rate", f"{agg.error_rate:.0%}")

    if agg.error_type_counts:
        table.add_row(
            "Error types",
            ", ".join(f"{k}: {v}" for k, v in agg.error_type_counts.items()),
        )

    active_console.print(table)
