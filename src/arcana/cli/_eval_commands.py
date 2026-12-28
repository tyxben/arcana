"""Evaluation suite and offline evolution CLI command helpers."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from arcana.cli._console import console as _default_console


def dispatch_eval(
    *,
    action: str,
    target_arg: str | None,
    category: str | None,
    trace_dir: str,
    run_id: list[str] | None,
    target_kind: str,
    target_id: str | None,
    candidate: str | None,
    skill: str | None,
    provider: str,
    model: str | None,
    out: str,
    rationale: str,
    json_output: bool,
    console: Console | None = None,
) -> None:
    """Dispatch `arcana eval` sub-actions."""
    active_console = console or _default_console

    if action == "run":
        asyncio.run(
            _run_eval(category=category, json_output=json_output, console=active_console)
        )
        return

    if action == "signals":
        resolved_run = target_arg or (run_id[0] if run_id else None)
        if not resolved_run:
            active_console.print(
                "[red]Usage: arcana eval signals <run_id> [--dir ./traces][/red]"
            )
            raise typer.Exit(1)
        from arcana.cli.dx import run_eval_signals

        run_eval_signals(
            active_console,
            run_id=resolved_run,
            trace_dir=trace_dir,
            as_json=json_output,
        )
        return

    if action == "propose":
        if not run_id or not target_id or not candidate:
            active_console.print(
                "[red]Usage: arcana eval propose --run-id <id> --target <id> "
                "--candidate <file> [--kind skill] [--out ./proposals][/red]"
            )
            raise typer.Exit(1)
        from arcana.cli.dx import run_eval_propose

        run_eval_propose(
            active_console,
            run_ids=list(run_id),
            trace_dir=trace_dir,
            target_kind=target_kind,
            target_id=target_id,
            candidate_file=Path(candidate),
            out_dir=Path(out),
            rationale=rationale,
            as_json=json_output,
        )
        return

    if action == "evolve":
        if not run_id or not skill:
            active_console.print(
                "[red]Usage: arcana eval evolve --run-id <id> --skill <SKILL.md> "
                "[--provider deepseek] [--out ./proposals][/red]"
            )
            raise typer.Exit(1)
        from arcana.cli.dx import run_eval_evolve

        run_eval_evolve(
            active_console,
            run_ids=list(run_id),
            trace_dir=trace_dir,
            skill_path=Path(skill),
            out_dir=Path(out),
            provider=provider,
            model=model,
            as_json=json_output,
        )
        return

    active_console.print(
        "[red]Usage: arcana eval run | signals <run_id> | propose ... | evolve ...[/red]"
    )
    raise typer.Exit(1)


async def _run_eval(
    *,
    category: str | None = None,
    json_output: bool = False,
    console: Console | None = None,
) -> None:
    """Execute the eval suite with mock provider."""
    from arcana.eval.baseline import EvalGate, build_baseline_cases

    active_console = console or _default_console

    gate = EvalGate()
    for case in build_baseline_cases():
        gate.register(case)

    if not json_output:
        active_console.print("[bold]Running eval suite...[/bold]")
        if category:
            active_console.print(f"  Category filter: {category}")
        active_console.print()

    report = await gate.run_all(category=category)

    if json_output:
        print(
            json.dumps(
                {
                    "total": report.total,
                    "passed": report.passed,
                    "failed": report.failed,
                    "score": report.score,
                    "by_category": report.by_category,
                    "results": [
                        {
                            "name": name,
                            "passed": r.passed,
                            "score": r.score,
                            "detail": r.detail,
                            "duration_ms": r.duration_ms,
                        }
                        for name, r in report.results
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        table = Table(title="Eval Results")
        table.add_column("Case", style="bold")
        table.add_column("Status")
        table.add_column("Score")
        table.add_column("Duration")
        table.add_column("Detail")

        for name, r in report.results:
            status = "[green]PASS[/green]" if r.passed else "[red]FAIL[/red]"
            table.add_row(
                name,
                status,
                f"{r.score:.1%}",
                f"{r.duration_ms}ms",
                r.detail[:60],
            )
        active_console.print(table)
        active_console.print()

        for cat, rate in report.by_category.items():
            style = "green" if rate == 1.0 else "yellow" if rate >= 0.5 else "red"
            active_console.print(f"  [{style}]{cat}: {rate:.0%}[/{style}]")

        active_console.print()
        style = "green" if report.score >= 0.9 else "yellow" if report.score >= 0.5 else "red"
        active_console.print(
            f"[{style}]Overall: {report.passed}/{report.total} passed "
            f"({report.score:.0%})[/{style}]"
        )

        if report.failed > 0:
            raise typer.Exit(1)
