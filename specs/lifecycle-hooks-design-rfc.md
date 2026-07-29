# Lifecycle Hooks Design RFC

**Status**: Draft RFC

**Date**: 2026-07-29

**Owns**: How Arcana absorbs external lifecycle-hook patterns — reference point:
Google Gemini Managed Agents environment hooks + Gemini CLI hooks (2026) —
into the V2 `ConversationAgent` execution flow without violating Constitution
v3.6.

## 1. External Reference Model

Gemini's hook design (sources at the end) has three load-bearing ideas:

1. **Decision protocol, not free-form callbacks.** Hooks return a structured
   object: `{"decision": "allow"|"deny", "reason": "..."}` plus event-specific
   output. Exit-code semantics separate "decision" from "hook itself failed".
2. **Deny-reason is fed back into the model context.** A denied tool call is
   skipped and the reason is injected so the LLM self-corrects. The hook
   becomes a conversation participant that never generates content.
3. **Hooks and triggers are separate concepts.** Hooks are in-loop
   interception points; triggers (cron-only today) decide when an agent
   starts. Budget overrun = safe pause with resumable state, a third
   orthogonal concept.

Gemini's *transport* (JSON manifest, external command/http handlers,
stdin/stdout protocol) is a consequence of Google being a hosted platform
running user code in sandboxes. Arcana is a library: in-process function
registration is the correct transport, and none of the transport design
carries over.

## 2. Design Axis: Decision Authority, Not Lifecycle Position

Every candidate hook point is classified by **what it may decide**, per the
three classes already defined in
`specs/arcana-agent-architecture-evolution-plan.html` Phase 4:

| Class | Semantics | Failure policy | Can block |
|---|---|---|---|
| Observer | metrics, logging, debug | fail-open + trace warning | no |
| Boundary | structured decision on a boundary crossing | structured decision object | yes |
| Transform | redact / schema normalize / metadata attach | failure becomes structured error | indirectly |

Design rules derived from this axis:

- **Observer is the default.** Any new lifecycle event starts as an observer
  with no return channel. This is enforced by
  `TestLifecycleHooksAreObservers` (`tests/test_constitutional_invariants.py`).
- **Veto power requires a structured decision object** — the
  `GuardrailDecision` pattern (`src/arcana/contracts/guardrail.py`). Never a
  bare bool, never "raise to veto" (that conflates control flow with error
  flow), never a callback mutating shared state.
- **Transform hooks are out of scope.** Gemini's rewrite capabilities
  (`BeforeTool` merging tool input, `BeforeModel` replacing requests, mock
  responses) have more legitimate homes in Arcana: input shaping belongs to
  tool schemas, mocking belongs to fake providers in tests. The only
  transform Arcana already sanctions is guardrail `REDACT`.

## 3. Current State (verified 2026-07-29)

- **Observer bus exists**: `Runtime.on(event, cb)` (`src/arcana/runtime_core.py`)
  emitting `run_start` / `run_end` / `error` (legacy kwargs) and typed frozen
  payloads `turn_start` / `turn_end` / `tool_start` / `tool_end`
  (`src/arcana/contracts/lifecycle.py`). Fail-open, return values ignored.
- **Boundary exists**: tool-call guardrails with
  `ALLOW / WARN / REDACT / REQUIRE_APPROVAL / BLOCK`.
- **Deny-reason loop is already closed** (this corrects an earlier working
  hypothesis): `BLOCK` produces `ToolError(category=PERMISSION,
  message=decision.reason, code="GUARDRAIL_BLOCKED")`
  (`src/arcana/tool_gateway/gateway.py` `_guardrail_error_result`), which
  flows back into the model conversation via `_add_tool_messages`, and the
  diagnoser additionally injects recovery suggestions for failed tool calls
  (`src/arcana/runtime/conversation.py`, `_diagnostic_message`). What remains
  is test coverage asserting the reason actually reaches the model, not new
  mechanism.

## 4. Increments

Ordered by (value / constitutional risk). Each is independently shippable.

### I1 — Observer coverage gaps (no constitutional risk)

- New observer events `llm_request` / `llm_response` around the provider call
  in `ConversationAgent`: payload carries run_id, turn, provider, model,
  request digest, and (response side) usage tokens incl. cached tokens,
  latency, finish reason. Frozen Pydantic, no return channel. Value: cost
  tracking, cache-hit observability, provider debugging — currently only
  reachable through trace files after the fact.
- `ToolStartEvent` gains `arguments: dict` (default `{}`). An audit hook that
  cannot see arguments is crippled; the data is already in-process.
- `run_end` gains an aggregate typed payload option (total turns, total
  tokens, total cost) so run-level observers stop re-aggregating turn events.

### I2 — Guardrail ergonomics (low risk, additive)

- **Matcher-style filtering**: guardrails and observer subscriptions accept a
  tool-name pattern (Gemini's `matcher` idea) instead of every hook
  re-implementing `if tool_name.startswith(...)` in its body.
- Assert-by-test that `GuardrailDecision.reason` for `BLOCK` reaches the
  model-visible tool result (closing I3's premise with evidence).

### I3 — Budget pause/resume semantics (deferred, mechanism design needed)

Gemini's `max_total_tokens` → safe pause → `previous_interaction_id` resume.
Arcana has Budget + checkpoints but no first-class "paused, resumable" run
status. Larger design question (session persistence contract); **not part of
this RFC's implementation scope**, recorded so it isn't lost.

> **Update (2026-07-29)**: implemented as `on_budget_exceeded="pause"` +
> `Runtime.resume` + `RunResult.status` on the `run()` path. See
> `specs/budget-pause-resume-design.md`.

## 5. Non-Goals

- **No external command/http hook protocol.** Hosted-platform transport;
  meaningless for an in-process library.
- **No trigger resources.** Cron/event scheduling is the host application's
  job; `runtime.run()` being callable by any scheduler is sufficient. For
  realtime event-driven integration, `astream()` is already the event stream.
- **No Transform hooks** (request rewrite, input merge, mock injection).
- **No `continue: false` kill-switch from hooks.** Cancellation already has
  exactly one owner (cancellation-safety machinery); a second path to
  terminate a run is a controllability-theater risk.
- **No V1 `RuntimeHook` unification.** Explicitly deferred in
  `specs/kimi-code-response-roadmap.md`; folding it in here is scope creep.
- Hook prohibitions from Phase 4 remain in force: no `next_tool` returns, no
  goal replacement, no reviewer-workflow insertion, observers never mutate
  runtime state, boundaries never loosen permission policy.

## 6. Constitutional Invariants and Tests

- `TestLifecycleHooksAreObservers` (`tests/test_constitutional_invariants.py`)
  must keep passing unchanged — I1 adds events, not authority.
- New invariant-style tests for I1: new payloads are `frozen=True`; hook
  exceptions on new events fail open; hook return values are ignored.
- I2 ships with an explicit test that a `BLOCK` reason is present in the
  tool-result content the provider receives (the deny-reason loop, as
  evidence).
- `specs/v1.0.0-stability.md` already places guardrails and lifecycle-hook
  semantics outside the frozen top-level surface ("lifecycle-hook semantics
  remain free to harden"); all changes here are additive (new events, new
  defaulted fields) and semver-minor at most.

## 7. Sources

- Google official blog, *Expanding Managed Agents* (2026-07-28):
  https://blog.google/innovation-and-ai/technology/developers-tools/expanding-managed-agents-gemini-api-3-6-flash-hooks/
- Gemini CLI hooks documentation: https://geminicli.com/docs/hooks/
- Gemini CLI hooks reference (per-event I/O schemas, exit codes):
  https://geminicli.com/docs/hooks/reference/
- Internal: `specs/arcana-agent-architecture-evolution-plan.html` Phase 4;
  `specs/kimi-code-response-roadmap.md`; `src/arcana/contracts/lifecycle.py`;
  `src/arcana/contracts/guardrail.py`.
