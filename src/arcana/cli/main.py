"""Arcana CLI — Agent Runtime for Production."""

from __future__ import annotations

import asyncio

import typer

from arcana.cli._console import console as console
from arcana.cli._eval_commands import (
    _run_eval as _run_eval,
)
from arcana.cli._eval_commands import (
    dispatch_eval,
)
from arcana.cli._init_commands import (
    _TEMPLATE_AGENT_YAML as _TEMPLATE_AGENT_YAML,
)
from arcana.cli._init_commands import (
    _TEMPLATE_ENV as _TEMPLATE_ENV,
)
from arcana.cli._init_commands import (
    _TEMPLATE_MAIN as _TEMPLATE_MAIN,
)
from arcana.cli._init_commands import (
    run_init,
)
from arcana.cli._run_commands import (
    _chat_session as _chat_session,
)
from arcana.cli._run_commands import (
    _load_yaml_config as _load_yaml_config,
)
from arcana.cli._run_commands import (
    _run_agent as _run_agent,
)
from arcana.cli._run_commands import (
    execute_run,
    render_providers,
)
from arcana.cli._trace_commands import (
    _trace_bundle_show as _trace_bundle_show,
)
from arcana.cli._trace_commands import (
    _trace_bundles as _trace_bundles,
)
from arcana.cli._trace_commands import (
    _trace_summary as _trace_summary,
)
from arcana.cli._trace_commands import (
    dispatch_trace,
)
from arcana.cli._trace_inspect import (
    _trace_explain as _trace_explain,
)
from arcana.cli._trace_inspect import (
    _trace_flow as _trace_flow,
)
from arcana.cli._trace_replay import (
    _active_pins_at_turn as _active_pins_at_turn,
)
from arcana.cli._trace_replay import (
    _event_agent as _event_agent,
)
from arcana.cli._trace_replay import (
    _list_turns as _list_turns,
)
from arcana.cli._trace_replay import (
    _pool_agents_in_trace as _pool_agents_in_trace,
)
from arcana.cli._trace_replay import (
    _replay_prompt_scoped as _replay_prompt_scoped,
)
from arcana.cli._trace_replay import (
    _trace_pool_replay as _trace_pool_replay,
)
from arcana.cli._trace_replay import (
    _trace_replay as _trace_replay,
)

app = typer.Typer(
    name="arcana",
    help="Arcana — Agent Runtime for Production",
    no_args_is_help=True,
)


@app.command()
def run(
    goal: str = typer.Argument(..., help="Goal string or path to .yaml/.yml config file"),
    provider: str = typer.Option(None, "--provider", "-p", help="LLM provider"),
    model: str = typer.Option(None, "--model", "-m", help="Model ID"),
    api_key: str = typer.Option(None, "--api-key", "-k", help="API key (or set env var)"),
    max_turns: int = typer.Option(None, "--max-turns", help="Maximum turns"),
    max_cost: float = typer.Option(None, "--max-cost", help="Maximum cost in USD"),
    engine: str = typer.Option(
        None,
        "--engine",
        "-e",
        help="Engine: conversation (default) or adaptive (deprecated V1)",
    ),
    override: str = typer.Option(None, "--override", help="Override goal from config file"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Run an agent task.

    Usage:
        arcana run "What is 2+2?"
        arcana run agent.yaml
        arcana run agent.yaml --override "Override this goal"
        arcana run agent.yaml --provider openai
    """
    execute_run(
        goal=goal,
        provider=provider,
        model=model,
        api_key=api_key,
        max_turns=max_turns,
        max_cost=max_cost,
        engine=engine,
        override=override,
        json_output=json_output,
        console=console,
    )


@app.command()
def trace(
    action: str = typer.Argument(
        ...,
        help="Action: list, show, summary, serve, replay, pool-replay, explain, flow, timeline, bundles, bundle, bundle-export",
    ),
    run_id: str = typer.Argument(None, help="Run ID or Bundle ID"),
    trace_dir: str = typer.Option("./traces", "--dir", help="Trace directory"),
    port: int = typer.Option(8100, "--port", help="Port for serve"),
    last: int = typer.Option(0, "--last", help="Limit to last N traces (summary)"),
    errors: bool = typer.Option(False, "--errors", help="Show only error events"),
    tools: bool = typer.Option(False, "--tools", help="Show only tool call events"),
    llm: bool = typer.Option(False, "--llm", help="Show only LLM call events"),
    context: bool = typer.Option(False, "--context", help="Show only context decision events"),
    cognitive: bool = typer.Option(
        False,
        "--cognitive",
        help="Show only cognitive primitive events (recall/pin/unpin)",
    ),
    turn: int = typer.Option(None, "--turn", help="Turn number to replay / explain"),
    prompt_only: bool = typer.Option(
        False, "--prompt-only", help="Replay: only show the prompt snapshot"
    ),
    decision_only: bool = typer.Option(
        False, "--decision-only", help="Replay: only show the context decision"
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit raw JSON instead of formatted output"),
    agent: str = typer.Option(
        None, "--agent", help="Filter events by pool agent name (metadata.source_agent)"
    ),
    tool: str = typer.Option(None, "--tool", help="Filter timeline events by tool name"),
    out: str = typer.Option(None, "--out", help="Output zip path for bundle-export"),
    no_redact: bool = typer.Option(
        False, "--no-redact", help="Disable secret redaction on bundle-export"
    ),
    explain: bool = typer.Option(
        False,
        "--explain",
        help="With show --errors: auto-unfold explain view for each error's turn",
    ),
) -> None:
    """View agent execution traces."""
    dispatch_trace(
        action=action,
        run_id=run_id,
        trace_dir=trace_dir,
        port=port,
        last=last,
        errors=errors,
        tools=tools,
        llm=llm,
        context=context,
        cognitive=cognitive,
        turn=turn,
        prompt_only=prompt_only,
        decision_only=decision_only,
        as_json=as_json,
        agent=agent,
        tool=tool,
        out=out,
        no_redact=no_redact,
        explain=explain,
        console=console,
    )


@app.command()
def chat(
    provider: str = typer.Option("deepseek", "--provider", "-p", help="LLM provider"),
    model: str = typer.Option(None, "--model", "-m", help="Model override"),
    api_key: str = typer.Option(None, "--api-key", "-k", help="API key (or set env var)"),
    system: str = typer.Option(None, "--system", "-s", help="System prompt"),
    budget: float = typer.Option(10.0, "--budget", help="Max cost in USD"),
    trace: bool = typer.Option(False, "--trace", help="Enable tracing"),
) -> None:
    """Start an interactive chat session with an Arcana agent.

    Usage:
        arcana chat
        arcana chat --provider openai --model gpt-4o
        arcana chat --system "You are a math tutor"
        arcana chat --budget 5.0 --trace
    """
    asyncio.run(
        _chat_session(
            provider=provider,
            model=model,
            api_key=api_key,
            system_prompt=system,
            budget=budget,
            trace=trace,
            console=console,
        )
    )


@app.command()
def version() -> None:
    """Show Arcana version."""
    from arcana import __version__

    console.print(f"arcana {__version__}")


@app.command()
def providers() -> None:
    """List supported providers."""
    render_providers(console=console)


@app.command()
def init(
    directory: str = typer.Argument(".", help="Directory to initialize (default: current)"),
    force: bool = typer.Option(False, "--force", "-f", help="Overwrite existing files"),
) -> None:
    """Scaffold a starter Arcana agent project.

    Usage:
        arcana init
        arcana init my-agent
        arcana init --force
    """
    run_init(directory=directory, force=force, console=console)


@app.command()
def doctor(
    trace_dir: str = typer.Option("./traces", "--dir", help="Trace directory"),
    checkpoint_dir: str = typer.Option("./checkpoints", "--checkpoints", help="Checkpoint directory"),
    skill_path: list[str] | None = typer.Option(None, "--skill-path", help="Skill directory to inspect"),  # noqa: B008
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Diagnose local Arcana configuration, providers, extras, traces, and skills."""
    from arcana.cli.dx import run_doctor

    run_doctor(
        console,
        trace_dir=trace_dir,
        checkpoint_dir=checkpoint_dir,
        skill_paths=list(skill_path) if skill_path else None,
        as_json=json_output,
    )


@app.command()
def skills(
    action: str = typer.Argument("list", help="Action: list, show"),
    name: str = typer.Argument(None, help="Skill name for show"),
    path: list[str] | None = typer.Option(None, "--path", "-p", help="Skill search directory"),  # noqa: B008
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """List or inspect discovered SKILL.md capabilities."""
    from arcana.cli.dx import run_skills_command

    run_skills_command(
        console,
        action=action,
        name=name,
        paths=list(path) if path else None,
        as_json=json_output,
    )


@app.command(name="eval")
def eval_cmd(
    action: str = typer.Argument("run", help="Action: run, signals, propose, evolve"),
    target_arg: str = typer.Argument(None, help="Run ID for signals"),
    category: str = typer.Option(None, "--category", "-c", help="Filter by category (run)"),
    trace_dir: str = typer.Option(
        "./traces", "--dir", help="Trace directory (signals / propose / evolve)"
    ),
    run_id: list[str] | None = typer.Option(None, "--run-id", help="Trace run ID(s) cited by propose / evolve"),  # noqa: B008
    target_kind: str = typer.Option("skill", "--kind", help="EvolutionTargetKind for propose"),
    target_id: str = typer.Option(None, "--target", help="Target identifier for propose"),
    candidate: str = typer.Option(
        None, "--candidate", help="Path to candidate patch / SKILL.md (propose)"
    ),
    skill: str = typer.Option(None, "--skill", help="Path to existing SKILL.md to evolve offline"),
    provider: str = typer.Option("deepseek", "--provider", help="LLM provider for offline evolve"),
    model: str = typer.Option(None, "--model", help="Optional model override for offline evolve"),
    out: str = typer.Option(
        "./proposals", "--out", help="Output directory for propose / evolve artifact"
    ),
    rationale: str = typer.Option("", "--rationale", help="Human rationale (non-evidence)"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Run eval suites, extract trace signals, or generate offline evolution proposals.

    Usage:
        arcana eval run [--category CAT] [--json]
        arcana eval signals <run_id> [--dir ./traces] [--json]
        arcana eval propose --run-id <id> --target <id> --candidate <file> [--kind skill]
        arcana eval evolve --run-id <id> --skill <SKILL.md> [--provider deepseek] [--out ./proposals]
    """
    dispatch_eval(
        action=action,
        target_arg=target_arg,
        category=category,
        trace_dir=trace_dir,
        run_id=run_id,
        target_kind=target_kind,
        target_id=target_id,
        candidate=candidate,
        skill=skill,
        provider=provider,
        model=model,
        out=out,
        rationale=rationale,
        json_output=json_output,
        console=console,
    )


if __name__ == "__main__":
    app()
