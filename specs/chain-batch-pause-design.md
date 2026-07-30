# Chain/Batch Pause Propagation Design (Lifecycle Hooks RFC — I3 follow-up)

**Status**: Draft design

**Date**: 2026-07-29

**Owns**: how `on_budget_exceeded="pause"` (I3, `specs/budget-pause-resume-design.md`)
propagates through `Runtime.chain()` and `Runtime.run_batch()`.

## 1. Verified Current State

- Chain executes each step as a full `self.run()` (`runtime_core.py:1214-1219`
  sequential, `:1173-1178` parallel branches via `asyncio.gather`). No shared
  execution state between steps; context passes as a string.
- Chain budget is a redistribution, not a shared tracker: remaining budget is
  recomputed between steps (`_chain_remaining_budget`, `:1094-1100`) and each
  step gets `min(step.budget, chain_remaining)` as a fresh full tracker.
- With runtime-level `on_budget_exceeded="pause"`, chain steps already pause
  correctly (Session-level fallback, `:1958-1963`) — but chain treats
  `paused` as `failed` (`:1225` checks only `not result.success`) and the
  resume handle (`run_id`) is dropped: `ChainResult.steps` stores only
  `result.output` values.
- `ChainResult` (`:174-181`): `output / success / steps / total_tokens /
  total_cost_usd`. No `status`, no `run_id`.
- Batch: `BatchResult.results` already passes each `RunResult` through
  verbatim (status + run_id survive), but the raise-mode synthesized failure
  `RunResult` (`:1293-1298`) leaves `status` at its `"completed"` default —
  contradicting `success=False`.
- `_chain_remaining_budget()` and `_parallel_budgets()` rebuild `Budget` with
  only `max_cost_usd / max_tokens`, dropping the `max_time_ms /
  max_iterations` fields unified in I3 follow-up.

## 2. Semantics

- **Step paused → stop the chain, return a partial `ChainResult`, keep the
  resume handle.** Stopping is already the behavior; this design only fixes
  the information loss. "Paused" and "failed" must not collapse into the
  same `success=False`.
- **Batch: passthrough, not policy.** Batch tasks are independent runs;
  per-task `status`/`run_id` already flow through. Batch adds counting
  visibility only, no new control flow.
- **Chain-level resume is out of scope.** Chain is a pure in-memory loop
  with no persistence of its own. The supported recovery pattern is
  **manual relay**: user takes `paused_run_id`, calls
  `runtime.resume(run_id, additional_budget=...)`, then re-invokes
  `chain()` for the remaining steps with the resumed output as context.
  A first-class `resume_chain()` requires chain-level persistence
  (chain_id + step index + accumulated outputs) — recorded as a possible
  future increment, not built now.

## 3. API

```python
result = await runtime.chain([...], budget=arcana.Budget(max_cost_usd=1.0))
result.status          # "completed" | "paused" | "failed"   (new field)
result.paused_step     # step name or None                    (new field)
result.paused_run_id   # run_id for runtime.resume, or None  (new field)

if result.status == "paused":
    step_result = await runtime.resume(
        result.paused_run_id, additional_budget=arcana.Budget(max_cost_usd=2.0)
    )
    # manual relay: continue remaining steps with step_result.output as context
```

```python
batch = await runtime.run_batch(tasks)
batch.paused           # count of results with status == "paused"  (new field)
# batch.results[i].status / .run_id already available per task
```

- All additions are additive fields with defaults — semver-minor per
  `specs/v1.0.0-stability.md`.
- `ChainResult.steps` keeps storing output values (changing to `RunResult`
  would be breaking).
- Parallel branch paused → same contract: chain stops at that group,
  `paused_step` is the branch name, `paused_run_id` its run_id.

## 4. Fixes bundled in this slice

- Raise-mode batch failure synthesis sets `status="failed"` explicitly
  (fixes the `status="completed"` + `success=False` contradiction).
- `_chain_remaining_budget()` / `_parallel_budgets()` preserve
  `max_time_ms / max_iterations` when rebuilding `Budget`.

## 5. Scope

Out of scope (recorded): first-class chain resume (needs chain-level
persistence design); raise-mode chain exception wrapping (the exception
still propagates with prior step outputs lost — documented behavior for
raise mode; pause mode is the recoverable path); batch-level shared budget
(no such concept today; not introduced).

## 6. Tests

- Chain: sequential step pauses → `ChainResult(status="paused",
  paused_step=..., paused_run_id=...)`, prior step outputs preserved;
  resume the paused run manually completes that run.
- Chain: parallel branch pauses → same contract, branch name in
  `paused_step`.
- Chain: budget rebuild keeps `max_iterations` (e.g. chain budget with
  `max_iterations` constrains steps).
- Batch: raise-mode failure → `status="failed"`; pause-mode task →
  `status="paused"` in results, `paused` count correct, `run_id` usable
  with `runtime.resume`.
