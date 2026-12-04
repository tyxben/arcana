# Arcana

**An operating system for LLM agents — bounded autonomy, honest evidence, and offline self-evolution.**

[![PyPI](https://img.shields.io/pypi/v/arcana-agent)](https://pypi.org/project/arcana-agent/)
[![Python](https://img.shields.io/pypi/pyversions/arcana-agent)](https://pypi.org/project/arcana-agent/)
[![License](https://img.shields.io/github/license/tyxben/arcana)](./LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/tyxben/arcana/ci.yml?label=tests)](https://github.com/tyxben/arcana/actions)
[![Coverage](https://img.shields.io/codecov/c/github/tyxben/arcana)](https://codecov.io/gh/tyxben/arcana)

---

## The Problem

Most agent frameworks treat LLMs as unreliable workers that need a manager watching every step. They force rigid formats — ReAct loops, fixed multi-agent hierarchies, mechanical retries — and dump entire tool catalogs into every prompt. The result is high ceremony, low capability.

## The Arcana Approach

Arcana is an **operating system for LLM agents**, not a pipeline:

- **The LLM owns strategy**: direct answer when one call is enough, multi-step loop only when needed.
- **The runtime owns boundaries and services**: budgets (with pause/resume), permissions, tool guardrails, isolated execution backends, working-set context compression, structured error diagnostics, and full JSONL trace evidence.
- **Facts and judgment stay separate**: raw LLM output (`TurnFacts`) and runtime assessment (`TurnAssessment`) are never conflated.
- **Self-evolution stays offline and authority-bounded**: traces and eval signals produce reviewable `EvolutionProposal` artifacts verified in sandboxes — never in-place mutation of running state or auto-approval of authority boundaries.
- **Enforced by law and tests**: nine design principles, four prohibitions, and stability commitments are codified in [CONSTITUTION.md](./CONSTITUTION.md) (v3.7) and pinned by executable invariant tests in `tests/test_constitutional_invariants.py`.

---

## Quick Start

```bash
pip install arcana-agent
```

```python
import asyncio
import arcana

async def main():
    result = await arcana.run("Summarize this article", api_key="sk-xxx")
    print(result.output)
    print(f"Cost: ${result.cost_usd:.4f} | Tokens: {result.tokens_used}")

asyncio.run(main())
```

Switch providers with one argument:

```python
import asyncio, arcana

# OpenAI
result = asyncio.run(arcana.run("Hello", provider="openai", api_key="sk-proj-xxx"))

# Anthropic (pip install arcana-agent[anthropic])
result = asyncio.run(
    arcana.run("Hello", provider="anthropic", model="claude-sonnet-4-20250514", api_key="sk-ant-xxx")
)
```

---

## Core Capabilities

### Tools with Affordances

Tools declare *when* and *why*, not just *how*. Read tools run concurrently; write tools serialize automatically by `side_effect`.

```python
@arcana.tool(
    when_to_use="When you need to evaluate a math expression",
    what_to_expect="Returns the numeric result as a string",
    failure_meaning="The expression was malformed",
    side_effect="read",
)
def calc(expression: str) -> str:
    return str(eval(expression))

result = await arcana.run("What is 15 * 37 + 89?", tools=[calc], api_key="sk-xxx")
```

### Runtime, Budgets & Durable SQLite Pause/Resume

Create `Runtime` once at startup and reuse it across your app. Combine `on_budget_exceeded="pause"` with zero-dependency `SQLiteStorageBackend` to turn budget exhaustion into a hash-verified, cross-restart resumable checkpoint instead of a crash.

```python
from arcana.storage import SQLiteStorageBackend

runtime = arcana.Runtime(
    providers={"deepseek": "sk-xxx", "openai": "sk-proj-xxx"},
    tools=[calc],
    budget=arcana.Budget(max_cost_usd=1.0, max_iterations=10),
    on_budget_exceeded="pause",
    storage=SQLiteStorageBackend("./arcana_state.db"),
    trace=True,
)

result = await runtime.run("Deeply analyze this repository")
if result.status == "paused":
    # Can resume in the same process OR a brand-new Runtime after restart:
    result = await runtime.resume(
        result.run_id,
        additional_budget=arcana.Budget(max_cost_usd=2.0, max_iterations=10),
    )
```

### Permissions, Guardrails, MCP & Subprocess Isolation

Every local or MCP-imported tool passes through the same visible boundary: `PermissionPolicy`, tool-call guardrails (with `fnmatch` matchers), and pluggable `ExecutionBackend`s (including credential-stripped `SubprocessBackend`).

```python
from arcana.contracts import GuardrailDecision, GuardrailEntry, PermissionPolicy
from arcana.tool_gateway import SubprocessBackend

def block_rm(req):
    if "rm -rf" in str(req.arguments):
        return GuardrailDecision.block("Destructive shell command is outside policy.")
    return GuardrailDecision.allow()

runtime = arcana.Runtime(
    providers={"deepseek": "sk-xxx"},
    tools=[calc],
    guardrails=[GuardrailEntry(guardrail=block_rm, matcher="shell_*")],
)
backend = SubprocessBackend(timeout_ms=10_000)  # strips *_API_KEY / *_SECRET env vars
```

### Multi-Turn Chat & `ask_user`

`runtime.chat()` delegates to the full V2 `ConversationAgent` (fidelity-graded L0–L3 context compression, lazy tools, thinking assessment, and opt-in cognitive primitives `recall`/`pin`/`unpin`).

```python
async with runtime.chat() as c:
    r = await c.send("What are the main themes in this dataset?")
    r = await c.send("Expand on the second theme")
    print(c.total_cost_usd)
```

```python
# LLM can ask clarifying questions; proceeds gracefully if no handler is given.
result = await runtime.run(
    "Plan a team offsite",
    input_handler=lambda q: input(f"Agent asks: {q}\n> "),
)
```

### Structured Output & Multimodal

Return validated Pydantic models while keeping tools available.

```python
from pydantic import BaseModel

class Summary(BaseModel):
    title: str
    key_points: list[str]
    sentiment: str

result = await arcana.run(
    "Summarize this article",
    response_format=Summary,
    api_key="sk-xxx",
)
print(result.parsed.title)
```

```python
result = await arcana.run(
    "Describe what you see in this image",
    images=["https://example.com/photo.jpg"],
    provider="openai",
    api_key="sk-proj-xxx",
)
```

### Multi-Agent Collaboration (User-Controlled, No Forced Topology)

Arcana provides shared budget, trace correlation, and addressable communication without imposing a built-in planner/executor hierarchy. Your code decides who speaks and when:

```python
async with runtime.collaborate(budget=arcana.Budget(max_cost_usd=2.0)) as pool:
    researcher = pool.add("researcher", system="You gather verified facts.")
    writer = pool.add("writer", system="You write clear technical briefs.")

    findings = await researcher.send("Collect key trade-offs of SQLite vs Postgres")
    brief = await writer.send(f"Draft a one-page brief from:\n{findings.content}")
```

### Pipelines (`chain`) & Batch Processing (`run_batch`)

```python
result = await runtime.chain([
    arcana.ChainStep(name="research", goal="Find key facts about quantum computing"),
    [  # parallel branch
        arcana.ChainStep(name="summary", goal="Write a concise summary"),
        arcana.ChainStep(
            name="critique",
            goal="Identify gaps and biases",
            budget=arcana.Budget(max_cost_usd=0.50),
        ),
    ],
    arcana.ChainStep(name="final", goal="Integrate summary and critique into a report"),
])
print(result.steps["final"])
```

```python
batch = await runtime.run_batch(
    [
        {"goal": "Summarize article 1", "response_format": Summary},
        {"goal": "Summarize article 2", "response_format": Summary},
    ],
    concurrency=10,
)
print(f"{batch.succeeded}/{len(batch.results)} succeeded | paused={batch.paused}")
```

### Lazy Skills & Offline Self-Evolution (Constitution v3.7)

Load reusable `SKILL.md` knowledge lazily on demand without turning context into a warehouse, and turn trace evidence into reviewable offline improvement proposals:

```bash
# Diagnose local providers, extras, traces, checkpoints, and skills
arcana doctor

# Inspect discovered SKILL.md capabilities and integrity digests
arcana skills list --path ./skills

# Inspect a run's human-readable timeline or export a redacted session bundle
arcana trace timeline <run_id>
arcana trace bundle-export <bundle_id> --out bundle.zip

# Extract F5 trace signals or draft an offline SKILL.md EvolutionProposal with diff
arcana eval signals <run_id>
arcana eval evolve --run-id <run_id> --skill skills/review/SKILL.md --out ./proposals
```

---

## What Makes Arcana Different

| | Traditional Chain / Crew Frameworks | **Arcana (Agent OS)** |
|---|---|---|
| **LLM autonomy** | Framework-driven step templates / role locks | LLM decides strategy within explicit OS boundaries |
| **Token efficiency** | Full context & tool catalog dumped every call | Working-set L0–L3 fidelity compression + lazy tools & skills |
| **Observability & evals** | Dashboards / controllability theater | Tamper-anchored JSONL traces, `TraceSignals`, `GoldenStore` replay |
| **Long-running control** | Hard crash on budget overrun | Graceful `on_budget_exceeded="pause"` + verified `Runtime.resume()` |
| **Safety & protocols** | Protocol membership treated as trust | Admission gates, `PermissionPolicy`, `GuardrailDecision`, `SubprocessBackend` |
| **Self-evolution** | Ad-hoc prompt rewriting or live self-mutation | Offline `EvidenceBundle` -> `EvolutionProposal` -> sandbox gate -> human approval for authority |

---

## Providers

DeepSeek | OpenAI | Anthropic | Google Gemini | Kimi (Moonshot) | GLM (Zhipu) | MiniMax | Ollama

All OpenAI-format providers share a single adapter with automatic prompt caching, reasoning-aware `max_tokens` defaults (16384 for reasoner/R1/o-series/QwQ/GLM-Z1/`*-thinking`), and cross-provider fallback.

---

## Documentation

| Guide | Description |
|---|---|
| [Quick Start](./docs/guide/quickstart.md) | Installation through deployment |
| [Configuration](./docs/guide/configuration.md) | Full configuration reference |
| [Providers](./docs/guide/providers.md) | Provider setup and fallback chains |
| [API Reference](./docs/guide/api.md) | Public API documentation |
| [Multi-Agent](./docs/guide/multi-agent.md) | `collaborate()`, `AgentPool`, and migration notes |
| [Cognitive Primitives](./docs/guide/cognitive-primitives.md) | Opt-in `recall` / `pin` / `unpin` |
| [Stability Policy](./docs/guide/stability.md) | v1.0.0+ semver and deprecation commitments |
| [Architecture](./docs/architecture.md) | System design and internals |
| [Constitution](./CONSTITUTION.md) | Design laws and prohibitions (v3.7) |
| [Examples](./examples/) | Runnable code examples |
| [Changelog](./CHANGELOG.md) | Release history |

---

## Installation

```bash
pip install arcana-agent                   # Core (DeepSeek, OpenAI)
pip install arcana-agent[anthropic]        # + Claude support
pip install arcana-agent[gemini]           # + Gemini support
pip install arcana-agent[all-providers]    # All providers
pip install arcana-agent[ui]               # + Trace Web UI
```

Or with uv:

```bash
uv add arcana-agent
uv add arcana-agent --extra all-providers
```

Requires Python 3.11+.

---

## License

MIT
