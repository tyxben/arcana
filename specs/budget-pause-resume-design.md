# Budget Pause/Resume Design (Lifecycle Hooks RFC — Increment I3)

**Status**: Draft design

**Date**: 2026-07-29

**Owns**: the deferred I3 item from `specs/lifecycle-hooks-design-rfc.md` —
turning "budget exhausted" from an unrecoverable exception into a graceful,
resumable pause. Reference semantics: Gemini Managed Agents
(`max_total_tokens` → safe pause → `status: "incomplete"` → resume via
`previous_interaction_id`).

## 1. Verified Current State

- Budget exhaustion raises `BudgetExceededError` at the top of each turn
  (`src/arcana/runtime/conversation.py:399-402`), which propagates through
  `Runtime.run()` and is re-raised to the caller (`runtime_core.py:610-612`).
  The user gets an exception, never a `RunResult`.
- `max_turns` exhaustion is already graceful: state marked failed, partial
  answer returned as `RunResult(success=False)`
  (`conversation.py:841-848`). Pause follows this template.
- `ExecutionStatus.PAUSED` already exists in contracts
  (`contracts/state.py:19`) and `StateSnapshot.is_resumable` already treats
  it as resumable. No production path sets it today.
- `StateManager` + `ConversationAgent.resume(run_id)` exist and work, but V2
  never wires a `state_manager` in (`runtime_core.py:1763-1814`,
  `:2260`) — checkpoints are effectively test-only on the V2 path.
- `RunResult` has only `success: bool`; it cannot express "not finished"
  (`runtime_core.py:1929-1939`).
- `BudgetTracker` snapshots (`to_snapshot()` / `BudgetSnapshot`) exist, so
  restoring used amounts with raised limits is a seeding operation, not new
  accounting.

## 2. Semantics

- **Opt-in.** Default behavior (`on_budget_exceeded="raise"`) is byte-for-byte
  today's: `BudgetExceededError` propagates. This is a public behavior
  contract under the v1.0.0 stability promise; changing the default would be
  semver-major.
- **Pause is a result, not an error.** With `on_budget_exceeded="pause"`, a
  budget stop inside the turn loop exits the loop the way `max_turns` does:
  state → `PAUSED`, best partial answer kept, a checkpoint forced with
  reason `"budget_paused"`, and a normal `RunResult` returned with
  `status="paused"` and `success=False`. Observers see `run_end` as usual.
- **Resume continues the same run.** `runtime.resume(run_id,
  additional_budget=...)` loads the latest verified snapshot, restores
  messages and usage, seeds a tracker whose limits are
  `used + additional`, and continues the turn loop. Same `run_id`, trace
  continues in the same file.
- **No partial-turn transactions.** A pause lands at a turn boundary (the
  existing `check_budget()` point). In-flight tool calls are never
  interrupted mid-flight by this mechanism; cancellation keeps its own
  machinery.

## 3. API

```python
runtime = arcana.Runtime(
    providers={...},
    budget=arcana.Budget(max_cost_usd=1.0),
    on_budget_exceeded="pause",          # "raise" (default) | "pause"
)

result = await runtime.run("big task")
result.status        # "completed" | "paused" | "failed"  (new field)
result.success       # unchanged: True iff completed

if result.status == "paused":
    result = await runtime.resume(
        result.run_id,
        additional_budget=arcana.Budget(max_cost_usd=2.0),
    )
```

- `RunResult.status: str` — additive, defaults derived from state status;
  `success` semantics unchanged. Semver-minor per
  `specs/v1.0.0-stability.md` (additive field).
- `on_budget_exceeded` accepted by `Runtime(...)` and per-run via
  `runtime.run(..., on_budget_exceeded=...)` / `arcana.run(...)`.
- `Runtime.resume(run_id, *, additional_budget: Budget) -> RunResult`.
- Checkpoint persistence activates lazily: a `StateManager` is wired into
  `Session.run()` **only when pause is enabled** (checkpoint dir from Runtime
  config, default `./checkpoints`). Default users see zero new files.

## 4. Scope

In scope (this slice): `runtime.run()` path, pause at turn boundary,
forced checkpoint on pause, `Runtime.resume`, `RunResult.status`.

Out of scope (recorded, not lost):

- **ChatSession pause.** Chat has its own continuation model; the real bug
  there is separate (a budget stop leaves a dangling user message in
  `_messages`, `runtime_core.py:2128-2193`). Deserves its own fix.
- **Chain / batch pause.** `ChainStep` budget exhaustion stays an exception;
  propagating pause semantics through `ChainResult` is a follow-up design.

  > **Update (2026-07-29)**: propagation implemented per
  > `specs/chain-batch-pause-design.md` — `ChainResult.status` /
  > `paused_step` / `paused_run_id` with manual-relay recovery, and a
  > `BatchResult.paused` count. First-class chain resume stays out of scope.
- **Direct-answer path.** One LLM call, no loop, nothing to pause.
- **Two `Budget` models** (`runtime_core.py:145` vs `contracts/llm.py` via
  `gateway/budget.py`) remain unmerged; I3 touches only the runtime_core one.
- **Persistence format stability.** Checkpoint JSONL stays an internal
  debugging format; no cross-version restore promise in this slice.

## 5. Tests

- Pause: budget stops the loop → `RunResult(status="paused", success=False)`
  with partial output; no exception; `run_end` emitted; checkpoint file
  contains a `"budget_paused"` snapshot with `is_resumable`.
- Resume: from a paused run, `resume` with additional budget completes;
  usage accumulates across pause+resume; same run_id.
- Default path: `on_budget_exceeded` unset → `BudgetExceededError` still
  raised, no StateManager created, no checkpoint files.
- Resume guardrails: resuming a non-paused/completed/unknown run_id raises a
  clear error; tampered snapshot (hash mismatch) is rejected.
