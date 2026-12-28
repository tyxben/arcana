# Arcana

**Production Python runtime for LLM agents — hard USD/token budgets with zero-infra SQLite pause/resume, cache-aware billing, lossless large-output recall, and safe MCP tool isolation.**

English | [简体中文](./README_CN.md) | [Documentation](https://tyxben.github.io/arcana/) | [Changelog](./CHANGELOG.md) | [Constitution](./CONSTITUTION.md)

[![PyPI](https://img.shields.io/pypi/v/arcana-agent)](https://pypi.org/project/arcana-agent/)
[![Python](https://img.shields.io/pypi/pyversions/arcana-agent)](https://pypi.org/project/arcana-agent/)
[![License](https://img.shields.io/github/license/tyxben/arcana)](./LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/tyxben/arcana/ci.yml?label=tests)](https://github.com/tyxben/arcana/actions)
[![Coverage](https://img.shields.io/codecov/c/github/tyxben/arcana)](https://codecov.io/gh/tyxben/arcana)

---

![Arcana v1.5.0 hard USD budget pause and cross-restart SQLite resume demo](./docs/assets/arcana-demo.gif)

*Run this exact showcase locally with **zero API keys**:*

```bash
pip install arcana-agent
python examples/21_budget_pause_resume_showcase.py
```

---

## Why Arcana

Most agent frameworks make the demo easy and leave production boundaries to you. When an agent runs for 20 turns in real workloads, four things break first:

1. **Runaway spend & lost work**: Hard caps either overshoot after the fact or crash your process and throw away 15 minutes of tool state.
2. **Context blowups & silent truncation**: Reading a 200KB log or source file overflows the window, or gets truncated so the model hallucinates the missing middle.
3. **Unsafe tool & MCP boundaries**: Imported MCP servers leak orphan subprocesses on failure, drop camelCase schemas, or overwrite local approval-gated tools.
4. **Vendor lock-in**: Switching between Claude, OpenAI, Gemini, DeepSeek, Kimi, MiniMax, GLM, or Ollama breaks tool calling, caching, or billing assumptions.

Arcana treats the runtime like an **Agent OS**: **the LLM owns strategy** (direct answer when one call suffices, multi-step loop only when needed), while **the runtime enforces hard boundaries** — budgets, context ceilings, permissions, guardrails, subprocess isolation, checkpoints, and tamper-anchored JSONL traces — verified by **2,200+ tests** and executable constitutional invariants.

---

## 30-Second Quick Start

```bash
pip install arcana-agent                   # Core (DeepSeek, OpenAI, Kimi, MiniMax, GLM, Ollama)
pip install arcana-agent[anthropic]        # + Claude (Anthropic SDK v2+ ready)
pip install arcana-agent[all-providers]    # All providers
```

```python
import asyncio
import arcana

async def main():
    result = await arcana.run("Summarize this incident timeline", api_key="sk-xxx")
    print(result.output)
    print(f"Cost: ${result.cost_usd:.4f} | Tokens: {result.tokens_used}")

asyncio.run(main())
```

Switch providers with one argument — same tools, same budget caps, same structured outputs:

```python
# Anthropic (Claude 3 / 4 / 4.5 / 4.6 / 4.7 / 5 with prompt-cache billing)
result = await arcana.run(
    "Review this diff",
    provider="anthropic",
    model="claude-sonnet-4-6",
    api_key="sk-ant-xxx",
)

# OpenAI / DeepSeek / Gemini / Kimi / MiniMax / GLM / Ollama
result = await arcana.run("Review this diff", provider="openai", api_key="sk-proj-xxx")
```

---

## What's Production-Hardened in v1.5.0

- **Hard USD & Token Budgets with Pre-Flight Gating**: Estimates input + minimum output headroom (with byte-aware non-ASCII, hex/Base64 heuristics, and live self-calibration against observed `prompt_tokens`) and clamps per-call `max_tokens` against context window, token cap, and USD cap *before* sending the HTTP request. Usage settles immediately upon provider response so early stream `aclose()` or mid-tool cancellation never drops already-billed tokens.
- **Model-Aware Cache Billing**: Built-in per-1M rates and prompt-cache read/write discounts for Claude 3–5 (Opus / Sonnet / Haiku / Fable / Mythos), GPT-4o/4.1/5, o1/o3/o4, Gemini 2.0/2.5/3, DeepSeek, Kimi, and MiniMax — plus `register_model_capabilities()` for custom/internal models.
- **Zero-Infra Pause & Cross-Restart Resume (SQLite)**: Set `on_budget_exceeded="pause"` + `SQLiteStorageBackend("./state.db")` to persist SHA-256-verified checkpoints instead of crashing. Resume in a brand-new process with `runtime.resume(run_id, additional_budget=..., response_format=...)` — preserving Pydantic validation and one unbroken trace timeline.
- **Lossless Large Tool Outputs & Chunked `recall`**: Working-set L0–L3 context compression with hard window ceilings, plus optional off-window verbatim storage and paginated `recall(ref, offset, limit)` so 200KB+ outputs remain byte-for-byte recoverable even inside tight 12k–128k windows.
- **Production MCP & Tool Sandbox**: `PermissionPolicy`, `GuardrailDecision` (`fnmatch` matchers), credential-stripped `SubprocessBackend`, MCP `BaseException` subprocess rollback, duplicate-server & local-tool overwrite protection, camelCase `inputSchema` preservation, and JSON Schema union type validation.

---

## Honest Comparison: When to Use Arcana

| Dimension | **Arcana** | LangGraph | PydanticAI | OpenAI / Claude Agent SDKs |
|---|---|---|---|---|
| **Primary mental model** | Bounded Python Runtime (LLM owns strategy) | Explicit state-machine graph DSL | Type-safe agent & DI framework | Provider-native agent loop |
| **Hard USD/token pre-flight & pause/resume** | Built-in (`SQLiteStorageBackend`, zero external infra) | Checkpointer available; budget gating DIY | Usage limits (no built-in SQLite pause/resume) | Provider-specific; no cross-provider USD pause/resume |
| **Cache-aware multi-provider billing** | Built-in across 8 providers (incl. DeepSeek/Kimi/MiniMax/GLM) | External / LangSmith | External / Logfire | Single-vendor focus |
| **Large tool outputs & context ceiling** | L0–L3 compression + verbatim spill + paginated `recall(ref, offset, limit)` | Manual state reducers | Manual history processors | Provider compaction / manual |
| **Tool & MCP isolation** | `PermissionPolicy` + guardrails + `SubprocessBackend` + MCP rollback | Custom middleware | Tool hooks / MCP client | Built-in for vendor ecosystem |
| **Best fit** | Long-running multi-provider production agents with strict cost/safety bounds | Complex deterministic DAG workflows & visual graph debugging | Clean typed apps tightly integrated with Pydantic/Logfire | Teams standardized on a single vendor's native ecosystem |

**When NOT to use Arcana**: If you specifically want a drag-and-drop visual workflow studio, a strict node-by-node graph DSL, or a single-vendor managed platform, LangGraph or your vendor's official SDK may fit better. Pick Arcana when you want plain Python, multi-provider freedom, and hard runtime guarantees you can verify offline.

---

## Core Capabilities

### 1. Runtime, Budgets & Durable SQLite Pause/Resume

Create `Runtime` once at startup and reuse it across requests. Combine `on_budget_exceeded="pause"` with zero-dependency `SQLiteStorageBackend` so hitting a cap becomes a verified checkpoint instead of a crash:

```python
from pydantic import BaseModel
from arcana.storage import SQLiteStorageBackend

class AuditReport(BaseModel):
    risk_level: str
    findings: list[str]

runtime = arcana.Runtime(
    providers={"anthropic": "sk-ant-xxx", "deepseek": "sk-xxx"},
    tools=[calc],
    budget=arcana.Budget(max_cost_usd=0.50, max_iterations=10),
    on_budget_exceeded="pause",
    storage=SQLiteStorageBackend("./arcana_state.db"),
    trace=True,
)

result = await runtime.run("Audit this service", response_format=AuditReport)
if result.status == "paused":
    # Can resume in the same process OR a brand-new Runtime after restart:
    result = await runtime.resume(
        result.run_id,
        additional_budget=arcana.Budget(max_cost_usd=1.00, max_iterations=10),
        response_format=AuditReport,
    )
print(result.parsed.risk_level, f"${result.cost_usd:.4f}")
```

### 2. Tools with Affordances, Guardrails & Subprocess Isolation

Tools declare *when* and *why*, not just *how*. Read tools execute concurrently; write tools serialize automatically by `side_effect`. Every local or MCP-imported tool passes through the same visible boundary:

```python
from arcana.contracts import GuardrailAction, GuardrailDecision, GuardrailEntry
from arcana.tool_gateway import SubprocessBackend

@arcana.tool(
    when_to_use="Evaluate a read-only diagnostic query",
    what_to_expect="Returns metric summary as text",
    side_effect="read",
)
def fetch_metrics(service: str) -> str:
    return f"{service}: p99=42ms, err=0.01%"

def block_destructive(req):
    if "rm -rf" in str(req.arguments):
        return GuardrailDecision(
            guardrail_name="block_destructive",
            action=GuardrailAction.BLOCK,
            reason="Destructive shell command is outside policy.",
        )
    return GuardrailDecision(
        guardrail_name="block_destructive",
        action=GuardrailAction.ALLOW,
        reason="ok",
    )

runtime = arcana.Runtime(
    providers={"deepseek": "sk-xxx"},
    tools=[fetch_metrics],
    guardrails=[GuardrailEntry(guardrail=block_destructive, matcher="shell_*")],
)
backend = SubprocessBackend(timeout_ms=10_000)  # strips *_API_KEY / *_SECRET env vars
```

### 3. Multi-Turn Chat, Structured Output & `ask_user`

`runtime.chat()` runs the full V2 `ConversationAgent` (fidelity-graded L0–L3 compression, lazy tools, opt-in cognitive primitives `recall`/`pin`/`unpin`, and `ChatResponse.parsed` / `rejected_tools`):

```python
async with runtime.chat() as c:
    r = await c.send("What are the main risks in this dataset?")
    r = await c.send("Return a structured summary", response_format=AuditReport)
    print(r.parsed, c.total_cost_usd)
```

### 4. Multi-Agent Collaboration, Pipelines (`chain`) & Batch (`run_batch`)

Shared budget, trace correlation, and addressable communication without forcing a built-in planner/executor hierarchy — your Python code decides who speaks and when:

```python
async with runtime.collaborate(budget=arcana.Budget(max_cost_usd=2.0)) as pool:
    researcher = pool.add("researcher", system="Gather verified facts.")
    writer = pool.add("writer", system="Write concise technical briefs.")

    findings = await researcher.send("Compare SQLite WAL vs Postgres for agent checkpoints")
    brief = await writer.send(f"Draft a one-page brief from:\n{findings.content}")
```

```python
# Parallel branches + per-step budget caps
result = await runtime.chain([
    arcana.ChainStep(name="research", goal="Collect facts on MCP security"),
    [
        arcana.ChainStep(name="summary", goal="Write executive summary"),
        arcana.ChainStep(name="critique", goal="Find edge cases", budget=arcana.Budget(max_cost_usd=0.25)),
    ],
    arcana.ChainStep(name="final", goal="Synthesize final report"),
])
```

### 5. CLI, Traces & Offline Self-Evolution

```bash
arcana doctor                                                   # Diagnose providers, extras, traces, skills
arcana trace timeline <run_id>                                  # Inspect human-readable timeline
arcana trace bundle-export <bundle_id> --out bundle.zip         # Export redacted evidence bundle
arcana eval signals <run_id>                                    # Extract deterministic trace signals
arcana eval evolve --run-id <run_id> --skill skills/rev/SKILL.md --out ./proposals
```

---

## Featured Examples

Start with these four runnable scripts (the first two need **no API key**):

- [`examples/21_budget_pause_resume_showcase.py`](./examples/21_budget_pause_resume_showcase.py) — **Zero-API-key showcase**: cache-aware USD pause, SQLite restart `resume(..., response_format=...)`, and unified JSONL trace (`--live` for real providers).
- [`examples/17_context_benchmark.py`](./examples/17_context_benchmark.py) — **Zero-API-key benchmark**: L0–L3 context compression fidelity & token savings.
- [`examples/19_durable_sqlite_pause_resume.py`](./examples/19_durable_sqlite_pause_resume.py) — Live durable SQLite pause/resume across two `Runtime` processes.
- [`examples/20_safe_tools_and_skill_evolution.py`](./examples/20_safe_tools_and_skill_evolution.py) — `SubprocessBackend` secret stripping, guardrails, and offline `SKILL.md` evolution proposals.

See [`examples/README.md`](./examples/README.md) for all 21 examples.

---

## Providers

**Anthropic (Claude)** | **OpenAI** | **Google Gemini** | **DeepSeek** | **Kimi (Moonshot)** | **MiniMax** | **GLM (Zhipu)** | **Ollama**

All OpenAI-format providers share a single adapter with prompt-caching telemetry, reasoning-aware `max_tokens` defaults (16384 for reasoner/R1/o-series/QwQ/GLM-Z1/MiniMax-M2/`*-thinking`), and cross-provider fallback.

---

## Documentation

| Guide | Description |
|---|---|
| [Quick Start](./docs/guide/quickstart.md) | Installation through production deployment |
| [Configuration](./docs/guide/configuration.md) | Full `RuntimeConfig`, `Budget`, and `ContextStrategy` reference |
| [Providers](./docs/guide/providers.md) | Multi-provider setup, custom rates, and fallback chains |
| [API Reference](./docs/guide/api.md) | Stable public API surface |
| [Multi-Agent](./docs/guide/multi-agent.md) | `collaborate()`, `AgentPool`, and hierarchical budgets |
| [Cognitive Primitives](./docs/guide/cognitive-primitives.md) | Opt-in `recall(ref, offset, limit)`, `pin`, and `unpin` |
| [Stability Policy](./docs/guide/stability.md) | SemVer commitments and deprecation policy |
| [Architecture](./docs/architecture.md) | System design and layering boundaries |
| [Constitution](./CONSTITUTION.md) | Design laws and executable invariants |

---

## Installation

```bash
pip install arcana-agent                   # Core (DeepSeek, OpenAI, Kimi, MiniMax, GLM, Ollama)
pip install arcana-agent[anthropic]        # + Anthropic Claude
pip install arcana-agent[gemini]           # + Google Gemini
pip install arcana-agent[all-providers]    # All LLM providers
pip install arcana-agent[ui]               # + Trace Web UI
```

Or with `uv`:

```bash
uv add arcana-agent
uv add arcana-agent --extra all-providers
```

Requires **Python 3.11+**.

---

## License

MIT
