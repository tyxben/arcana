"""Trace prompt-replay and pool-replay CLI helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from arcana.cli._console import console as _default_console


def _trace_replay(
    *,
    trace_path: Path,
    run_id: str,
    turn: int | None,
    prompt_only: bool,
    decision_only: bool,
    as_json: bool,
    agent: str | None = None,
    console: Console | None = None,
) -> None:
    """Print the reconstructed prompt composition for a given turn.

    When ``agent`` is given, only CONTEXT_DECISION / PROMPT_SNAPSHOT
    events whose metadata.source_agent matches are considered — use this
    to replay a specific pool member's turn in an interleaved pool trace.
    """
    from arcana.trace.reader import TraceReader

    active_console = console or _default_console

    reader = TraceReader(trace_dir=trace_path)
    if not reader.exists(run_id):
        active_console.print(f"[red]Trace not found: {trace_path / (run_id + '.jsonl')}[/red]")
        raise typer.Exit(1)

    if turn is None:
        turns = _list_turns(reader, run_id, agent=agent)
        if not turns:
            scope = f" for agent {agent!r}" if agent else ""
            active_console.print(
                f"[yellow]No replay evidence in this run{scope} "
                "(no CONTEXT_DECISION or PROMPT_SNAPSHOT events).[/yellow]"
            )
            raise typer.Exit(1)
        active_console.print(
            "[yellow]--turn is required. Available turns:[/yellow] "
            + ", ".join(str(t) for t in turns)
        )
        raise typer.Exit(2)

    replay = _replay_prompt_scoped(reader, run_id, turn=turn, agent=agent)
    if replay is None:
        scope = f" for agent {agent!r}" if agent else ""
        active_console.print(f"[red]No replay events for turn {turn}{scope}[/red]")
        raise typer.Exit(1)

    if as_json:
        active_console.print_json(data=replay.model_dump(mode="json"))
        return

    decision = replay.context_decision
    report = replay.context_report
    snapshot = replay.prompt_snapshot

    header_bits: list[str] = [f"run {run_id}", f"turn {turn}"]
    if agent:
        header_bits.append(f"agent={agent}")
    if decision is not None:
        header_bits.append(f"strategy={decision.strategy}")
    if report is not None:
        header_bits.append(f"utilization={report.utilization:.2%}")
    active_console.print("[bold]" + " | ".join(header_bits) + "[/bold]")
    active_console.print()

    if not prompt_only and decision is not None:
        active_console.print("[cyan]Context decision[/cyan]")
        active_console.print(f"  {decision.explanation}")
        active_console.print(
            f"  messages: {decision.messages_in} → {decision.messages_out}, "
            f"compressed={decision.compressed_count}, "
            f"budget={decision.budget_used}/{decision.budget_total}"
        )
        if decision.decisions:
            active_console.print("  per-message:")
            for d in decision.decisions:
                fid = f" [{d.fidelity}]" if d.fidelity else ""
                score = f" score={d.relevance_score:.2f}" if d.relevance_score is not None else ""
                active_console.print(
                    f"    [{d.index:>3}] {d.role:<9} {d.outcome:<10}"
                    f" {d.token_count_before:>5}→{d.token_count_after:<5}"
                    f" {d.reason}{fid}{score}"
                )
        active_console.print()

    if not decision_only and snapshot is not None:
        active_console.print(f"[cyan]Prompt snapshot[/cyan] (model={snapshot.model})")
        active_console.print(f"  messages ({len(snapshot.messages)}):")
        for i, msg in enumerate(snapshot.messages):
            role = msg.get("role", "?")
            content = msg.get("content")
            if isinstance(content, str):
                preview = content[:120] + ("..." if len(content) > 120 else "")
            else:
                preview = f"<{type(content).__name__}>"
            active_console.print(f"    [{i:>3}] {role:<9} {preview}")
        if snapshot.tools:
            active_console.print(f"  tools ({len(snapshot.tools)}):")
            for t in snapshot.tools:
                active_console.print(f"    - {t.get('name', t)}")
    elif not decision_only and snapshot is None:
        active_console.print(
            "[dim]No prompt snapshot recorded. "
            "Enable with RuntimeConfig.trace_include_prompt_snapshots=True.[/dim]"
        )

    # v0.7.0 — derive and show active pin state at this turn from
    # COGNITIVE_PRIMITIVE trace events.
    active_pins = _active_pins_at_turn(reader, run_id, turn, agent=agent)
    if active_pins:
        active_console.print()
        active_console.print(f"[cyan]Active pins at turn {turn}[/cyan]")
        for p in active_pins:
            label = p.get("label") or "(no label)"
            pid = p.get("pin_id", "?")
            tokens = p.get("token_count", 0)
            created = p.get("created_turn", "?")
            active_console.print(
                f"  {pid}  label={label!r}  {tokens} tokens  pinned at turn {created}"
            )


def _active_pins_at_turn(
    reader: Any,  # arcana.trace.reader.TraceReader
    run_id: str,
    turn: int,
    agent: str | None = None,
) -> list[dict[str, Any]]:
    """Replay COGNITIVE_PRIMITIVE events to derive pin state at ``turn``.

    Returns a list of dicts {pin_id, label, token_count, created_turn}.
    Pins whose ``until_turn`` has passed are filtered out. Pins with a
    later unpin event are excluded. Best-effort — malformed events are
    skipped silently. When ``agent`` is given (v0.8.0 pool replay), only
    events whose metadata.source_agent matches are considered — pool
    agents have independent ``PinState``s.
    """
    pins: dict[str, dict[str, Any]] = {}
    try:
        events = reader.read_events(run_id)
    except Exception:  # pragma: no cover — best effort
        return []
    for event in events:
        if event.event_type.value != "cognitive_primitive":
            continue
        meta = event.metadata or {}
        if agent is not None and meta.get("source_agent") != agent:
            continue
        primitive = meta.get("primitive")
        args = meta.get("args") or {}
        result = meta.get("result") or {}
        if primitive == "pin" and result.get("pinned") and not result.get("already_pinned"):
            pid = result.get("pin_id")
            if pid:
                created = result.get("created_turn") or meta.get("turn") or 0
                # Best-effort: derive token count from args content
                content = args.get("content", "") or ""
                from arcana.context.builder import estimate_tokens

                pins[pid] = {
                    "pin_id": pid,
                    "label": result.get("label"),
                    "token_count": estimate_tokens(content),
                    "created_turn": created,
                    "until_turn": args.get("until_turn"),
                }
        elif primitive == "unpin" and result.get("unpinned"):
            pid = args.get("pin_id")
            if pid and pid in pins:
                pins.pop(pid)

    # Filter out expired pins
    active = []
    for pin in pins.values():
        until = pin.get("until_turn")
        if until is not None and until < turn:
            continue
        active.append(pin)
    return active


def _event_agent(event: Any) -> str | None:
    """Best-effort extraction of the pool source_agent from a TraceEvent."""
    meta = getattr(event, "metadata", None) or {}
    value = meta.get("source_agent")
    return value if isinstance(value, str) else None


def _list_turns(reader: Any, run_id: str, agent: str | None = None) -> list[int]:
    """Like ``TraceReader.list_turns`` but scoped to a pool agent.

    ``agent=None`` delegates to the reader unchanged (v0.7.0 behaviour).
    """
    if agent is None:
        return list(reader.list_turns(run_id))

    from arcana.contracts.trace import EventType

    turns: set[int] = set()
    try:
        events = reader.iter_events(run_id)
    except Exception:  # pragma: no cover — best effort
        return []
    for event in events:
        if event.event_type not in (
            EventType.CONTEXT_DECISION,
            EventType.PROMPT_SNAPSHOT,
        ):
            continue
        if _event_agent(event) != agent:
            continue
        meta = event.metadata or {}
        turn = meta.get("turn")
        if turn is None:
            decision = meta.get("context_decision")
            if isinstance(decision, dict):
                turn = decision.get("turn")
        if isinstance(turn, int):
            turns.add(turn)
    return sorted(turns)


def _replay_prompt_scoped(
    reader: Any,
    run_id: str,
    *,
    turn: int,
    agent: str | None,
) -> Any:
    """Like ``TraceReader.replay_prompt`` but scoped to a pool agent.

    When ``agent`` is None, delegates unchanged. When set, only events
    matching ``metadata.source_agent == agent`` participate in replay
    reconstruction.
    """
    if agent is None:
        return reader.replay_prompt(run_id, turn=turn)

    from arcana.contracts.context import ContextDecision, ContextReport
    from arcana.contracts.trace import BudgetSnapshot, EventType, PromptSnapshot
    from arcana.trace.reader import PromptReplay

    snapshot: PromptSnapshot | None = None
    decision: ContextDecision | None = None
    report: ContextReport | None = None
    budget: BudgetSnapshot | None = None
    seen = False

    for event in reader.iter_events(run_id):
        if event.event_type not in (
            EventType.CONTEXT_DECISION,
            EventType.PROMPT_SNAPSHOT,
        ):
            continue
        if _event_agent(event) != agent:
            continue
        meta = event.metadata or {}
        event_turn = meta.get("turn")
        if event_turn is None:
            decision_dump = meta.get("context_decision")
            if isinstance(decision_dump, dict):
                event_turn = decision_dump.get("turn")
        if event_turn != turn:
            continue
        seen = True

        if event.event_type == EventType.PROMPT_SNAPSHOT:
            snap = meta.get("prompt_snapshot")
            if isinstance(snap, dict):
                try:
                    snapshot = PromptSnapshot.model_validate(snap)
                except ValueError:
                    snapshot = None
                if snapshot is not None and snapshot.budget_snapshot is not None:
                    budget = snapshot.budget_snapshot
        elif event.event_type == EventType.CONTEXT_DECISION:
            dec = meta.get("context_decision")
            if isinstance(dec, dict):
                try:
                    decision = ContextDecision.model_validate(dec)
                except ValueError:
                    decision = None
            rep = meta.get("context_report")
            if isinstance(rep, dict):
                try:
                    report = ContextReport.model_validate(rep)
                except ValueError:
                    report = None

    if not seen:
        return None
    return PromptReplay(
        run_id=run_id,
        turn=turn,
        prompt_snapshot=snapshot,
        context_decision=decision,
        context_report=report,
        budget_snapshot=budget,
    )


def _pool_agents_in_trace(reader: Any, run_id: str) -> dict[str, int]:
    """Count events per pool agent found in ``run_id``'s trace.

    Agent attribution is via ``metadata.source_agent`` (set by
    :class:`_PoolTaggedTraceWriter` in v0.8.0). Returns an
    agent-name → event-count dict. Events without ``source_agent`` are
    bucketed under ``"(no-agent)"`` — typically present only when pool
    traces are mixed with non-pool events.
    """
    counts: dict[str, int] = {}
    try:
        events = reader.iter_events(run_id)
    except Exception:  # pragma: no cover
        return {}
    for event in events:
        name = _event_agent(event) or "(no-agent)"
        counts[name] = counts.get(name, 0) + 1
    return counts


def _trace_pool_replay(
    *,
    trace_path: Path,
    run_id: str,
    turn: int | None,
    agent: str | None,
    prompt_only: bool,
    decision_only: bool,
    as_json: bool,
    console: Console | None = None,
) -> None:
    """v0.8.0 — pool-aware replay.

    Without ``--agent``: lists which pool members participated and how
    many events each emitted. With ``--agent``: defers to
    :func:`_trace_replay` scoped to that agent.
    """
    from arcana.trace.reader import TraceReader

    active_console = console or _default_console

    reader = TraceReader(trace_dir=trace_path)
    if not reader.exists(run_id):
        active_console.print(f"[red]Trace not found: {trace_path / (run_id + '.jsonl')}[/red]")
        raise typer.Exit(1)

    if agent is None:
        counts = _pool_agents_in_trace(reader, run_id)
        if not counts or (len(counts) == 1 and "(no-agent)" in counts):
            active_console.print(
                "[yellow]No pool events in this trace "
                "(no metadata.source_agent found). "
                "Was the run produced by runtime.collaborate()?[/yellow]"
            )
            raise typer.Exit(1)

        active_console.print(f"[bold]Pool trace: {run_id}[/bold]")
        active_console.print()
        table = Table(title="Pool agents")
        table.add_column("Agent")
        table.add_column("Events", justify="right")
        table.add_column("Replayable turns")
        for name in sorted(counts):
            turns = _list_turns(reader, run_id, agent=name if name != "(no-agent)" else None)
            turn_list = ", ".join(str(t) for t in turns) if turns else "(none)"
            table.add_row(name, str(counts[name]), turn_list)
        active_console.print(table)
        active_console.print()
        active_console.print(
            "[dim]Next: arcana trace pool-replay "
            f"{run_id} --agent <name> --turn <N>[/dim]"
        )
        return

    # With --agent → delegate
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
