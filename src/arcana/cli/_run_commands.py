"""Agent run, interactive chat, and provider listing CLI helpers."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from arcana.cli._console import console as _default_console

_PROVIDER_ENV_MAP: dict[str, str] = {
    "deepseek": "DEEPSEEK_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "kimi": "KIMI_API_KEY",
    "glm": "GLM_API_KEY",
    "minimax": "MINIMAX_API_KEY",
}


def _load_yaml_config(path: str) -> dict[str, Any]:
    """Load a YAML agent config file."""
    import yaml  # type: ignore[import-untyped]

    p = Path(path)
    if not p.exists():
        typer.echo(f"Error: Config file not found: {path}", err=False)
        raise typer.Exit(1)
    with open(p) as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        typer.echo(
            f"Error: Invalid config: expected a YAML mapping, got {type(data).__name__}",
            err=False,
        )
        raise typer.Exit(1)
    return data


def _resolve_api_key(
    provider: str,
    explicit_key: str,
    *,
    console: Console,
) -> str:
    """Resolve an API key from explicit config or environment variables."""
    resolved_key = explicit_key
    if not resolved_key:
        env_var = _PROVIDER_ENV_MAP.get(provider, f"{provider.upper()}_API_KEY")
        resolved_key = os.environ.get(env_var, "")
        if not resolved_key and provider != "ollama":
            console.print("[red]Error: API key required.[/red]")
            console.print(f"Pass --api-key or set {env_var}")
            raise typer.Exit(1)
    return resolved_key


def execute_run(
    *,
    goal: str,
    provider: str | None,
    model: str | None,
    api_key: str | None,
    max_turns: int | None,
    max_cost: float | None,
    engine: str | None,
    override: str | None,
    json_output: bool,
    console: Console | None = None,
) -> None:
    """Resolve run config (YAML + CLI overrides) and execute the agent task."""
    active_console = console or _default_console

    # ── Load YAML config if goal is a config file ────────────────
    yaml_cfg: dict[str, Any] = {}
    effective_goal = goal

    if goal.endswith((".yaml", ".yml")):
        yaml_cfg = _load_yaml_config(goal)
        effective_goal = override or yaml_cfg.get("goal", "")
        if not effective_goal:
            typer.echo("Error: No goal specified in config or command line.", err=False)
            raise typer.Exit(1)

    # ── Merge: CLI flags override YAML, YAML overrides defaults ──
    effective_provider = provider or yaml_cfg.get("provider", "deepseek")
    effective_model = model or yaml_cfg.get("model")
    effective_max_turns = max_turns if max_turns is not None else yaml_cfg.get("max_turns", 20)
    effective_max_cost = max_cost if max_cost is not None else yaml_cfg.get("max_cost", 1.0)
    effective_engine = engine or yaml_cfg.get("engine", "conversation")
    effective_system_prompt = yaml_cfg.get("system_prompt")
    effective_memory = yaml_cfg.get("memory", False)
    effective_trace = yaml_cfg.get("trace", False)

    # ── Resolve API key ──────────────────────────────────────────
    resolved_key = _resolve_api_key(
        effective_provider,
        api_key or yaml_cfg.get("api_key", ""),
        console=active_console,
    )

    asyncio.run(
        _run_agent(
            goal=effective_goal,
            provider=effective_provider,
            model=effective_model,
            api_key=resolved_key,
            max_turns=effective_max_turns,
            max_cost=effective_max_cost,
            engine=effective_engine,
            json_output=json_output,
            system_prompt=effective_system_prompt,
            memory=effective_memory,
            trace=effective_trace,
            console=active_console,
        )
    )


async def _run_agent(
    goal: str,
    provider: str,
    model: str | None,
    api_key: str,
    max_turns: int,
    max_cost: float,
    engine: str,
    json_output: bool,
    system_prompt: str | None = None,
    memory: bool = False,
    trace: bool = False,
    *,
    console: Console | None = None,
) -> None:
    """Execute the agent task."""
    from arcana.runtime_core import Budget, Runtime, RuntimeConfig

    active_console = console or _default_console

    if not json_output:
        active_console.print(
            Panel(f"[bold]{goal}[/bold]", title="Arcana", subtitle=f"{provider} | {engine}")
        )

    rt = Runtime(
        providers={provider: api_key},
        budget=Budget(max_cost_usd=max_cost),
        config=RuntimeConfig(
            default_provider=provider,
            default_model=model,
            max_turns=max_turns,
            system_prompt=system_prompt,
        ),
        memory=memory,
        trace=trace,
    )

    try:
        result = await rt.run(goal, engine=engine, max_turns=max_turns)
    except Exception as e:
        if json_output:
            print(json.dumps({"error": str(e), "success": False}))
        else:
            active_console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1) from None

    if json_output:
        print(
            json.dumps(
                {
                    "output": result.output,
                    "success": result.success,
                    "steps": result.steps,
                    "tokens": result.tokens_used,
                    "cost_usd": result.cost_usd,
                    "run_id": result.run_id,
                },
                ensure_ascii=False,
            )
        )
    else:
        active_console.print()
        if result.success:
            active_console.print(
                Panel(
                    str(result.output),
                    title="[green]Result[/green]",
                    subtitle=f"{result.steps} steps | {result.tokens_used} tokens | ${result.cost_usd:.4f}",
                )
            )
        else:
            active_console.print(
                Panel(
                    str(result.output) or "No output",
                    title="[yellow]Incomplete[/yellow]",
                    subtitle=f"{result.steps} steps | {result.tokens_used} tokens",
                )
            )


async def _chat_session(
    provider: str,
    model: str | None,
    api_key: str | None,
    system_prompt: str | None,
    budget: float,
    trace: bool,
    *,
    console: Console | None = None,
) -> None:
    """Run an interactive chat loop."""
    from arcana.contracts.llm import LLMRequest, Message, MessageRole
    from arcana.runtime_core import Budget, Runtime, RuntimeConfig

    active_console = console or _default_console

    resolved_key = _resolve_api_key(provider, api_key or "", console=active_console)

    rt = Runtime(
        providers={provider: resolved_key},
        budget=Budget(max_cost_usd=budget),
        config=RuntimeConfig(
            default_provider=provider,
            default_model=model,
        ),
        trace=trace,
    )

    active_console.print(
        Panel(
            f"Provider: [bold]{provider}[/bold] | Budget: [bold]${budget:.2f}[/bold]"
            + (
                f" | System: [dim]{system_prompt[:60]}...[/dim]"
                if system_prompt and len(system_prompt) > 60
                else f" | System: [dim]{system_prompt}[/dim]"
                if system_prompt
                else ""
            ),
            title="[bold]Arcana Chat[/bold]",
            subtitle="Type 'exit' or Ctrl-C to end",
        )
    )
    active_console.print()

    model_config = rt._resolve_model_config()
    messages: list[Message] = []
    if system_prompt:
        messages.append(Message(role=MessageRole.SYSTEM, content=system_prompt))

    total_tokens = 0
    total_cost = 0.0
    turn_count = 0

    while True:
        try:
            user_input = active_console.input("[bold blue]You:[/bold blue] ")
        except (EOFError, KeyboardInterrupt):
            active_console.print()
            break

        if user_input.strip().lower() in ("exit", "quit", "q"):
            break

        if not user_input.strip():
            continue

        messages.append(Message(role=MessageRole.USER, content=user_input))

        try:
            request = LLMRequest(messages=messages)
            response = await rt._gateway.generate(
                request=request,
                config=model_config,
            )
        except Exception as e:
            active_console.print(f"[red]Error: {e}[/red]")
            # Remove the failed user message so conversation stays consistent
            messages.pop()
            continue

        assistant_text = response.content or ""
        messages.append(Message(role=MessageRole.ASSISTANT, content=assistant_text))

        tokens = response.usage.total_tokens if response.usage else 0
        cost = response.usage.cost_estimate if response.usage else 0.0
        total_tokens += tokens
        total_cost += cost
        turn_count += 1

        active_console.print(f"[bold green]Agent:[/bold green] {assistant_text}")
        active_console.print(f"[dim]({tokens} tokens, ${cost:.4f})[/dim]")
        active_console.print()

        # Budget check
        if total_cost >= budget:
            active_console.print("[yellow]Budget limit reached.[/yellow]")
            break

    active_console.print(
        Panel(
            f"Turns: {turn_count} | Tokens: {total_tokens:,} | Cost: ${total_cost:.4f}",
            title="Session Summary",
        )
    )

    await rt.close()


def render_providers(*, console: Console | None = None) -> None:
    """Render the table of supported LLM providers."""
    active_console = console or _default_console
    data = [
        ("deepseek", "DEEPSEEK_API_KEY", "deepseek-chat", "Verified"),
        ("openai", "OPENAI_API_KEY", "gpt-4o-mini", "Verified"),
        ("anthropic", "ANTHROPIC_API_KEY", "claude-sonnet-4-20250514", "Verified"),
        ("kimi", "KIMI_API_KEY", "moonshot-v1-8k", "Supported"),
        ("glm", "GLM_API_KEY", "glm-4-flash", "Supported"),
        ("minimax", "MINIMAX_API_KEY", "abab6.5s-chat", "Supported"),
        ("gemini", "GEMINI_API_KEY", "gemini-2.0-flash", "Supported"),
        ("ollama", "(none)", "llama3.2", "Supported"),
    ]
    table = Table(title="Supported Providers")
    table.add_column("Provider")
    table.add_column("Env Variable")
    table.add_column("Default Model")
    table.add_column("Status")
    for name, env, default_model, status in data:
        style = "green" if status == "Verified" else "dim"
        table.add_row(name, env, default_model, f"[{style}]{status}[/{style}]")
    active_console.print(table)
