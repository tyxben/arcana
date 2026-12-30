# Changelog

All notable changes to Arcana will be documented in this file.

## [1.6.1] - 2026-12-30

> **Runtime Lifecycle, Canonical `run_id`, & Observer Isolation Patch Release** —
> eliminates dual-`run_id` drift across all Runtime / Session / Chat / Stream /
> Batch / Resume / Memory / V1 entry points, guarantees per-observer isolation
> without crashing on non-deepcopyable structured outputs, and preserves
> billed provider usage and clean history rollback across task cancellations.

### Fixed

- **Unified canonical `run_id` and lifecycle consistency across all Runtime entry points**:
  - `RunSession.run()` now forwards its caller-assigned `self.run_id` on its first
    execution, mints a fresh `run_id` on subsequent `run()` calls when a manual
    `Session` is reused, and resets stale `self.state = None` before starting each
    run so failures never expose a prior run's `COMPLETED` state.
  - `execute_batch()` now tracks the failing task's `run_id` via an isolated
    per-task single-write `ContextVar` slot (`begin_batch_run_id_capture`) rather
    than mutating exception objects, preventing `run_id` collisions both when
    concurrent tasks raise the same exception instance and when async `error`
    hooks or tools launch nested `runtime.run()` calls.
  - `_EventBus.emit_run_end()` now skips copying when no `run_end` observers are
    registered, gives each registered observer its own isolated snapshot (covering
    both `RunResult` and `ChatResponse`), and safely falls back on non-deepcopyable
    fields (including `frozen=True` Pydantic models, `extra="allow"`, mutable
    private attributes, `namedtuple` values, and shared `output is parsed`
    references alongside uncopyable locks).
  - `ChatSession.send()`, `ChatSession.stream()`, and `Runtime.stream()` now mint
    a single canonical per-turn/per-run `run_id` shared across outer lifecycle
    hooks (`run_start` / `run_end` / `error`), inner turn/LLM/tool events, stream
    events, traces, and return objects; `ChatSession.send()` and `stream()` roll
    back unanswered user messages, decrement `_turn_count`, record partial usage,
    and emit `error` on `CancelledError` / `KeyboardInterrupt` (including during
    async `run_start` hooks); and closing `Runtime.stream()` or `ChatSession.stream()`
    immediately after `RUN_COMPLETE` commits the completed turn and emits `run_end`.
  - `ConversationAgent` (both turn loop and direct-answer fast path) now settles
    provider token/cost usage BEFORE awaiting async `llm_response` observer hooks
    so cancellation inside a response observer never drops already-billed usage.
  - `execute_resume()` now emits `error` hooks on `CancelledError` /
    `KeyboardInterrupt`; `RunMemoryStore.store()` updates `source_run_id` on
    deduplicated fact updates; and V1 `Agent.run()` / `Agent.astream()` fast paths
    now propagate `TraceContext` and reject conflicting `initial_state.run_id` vs
    `run_id`.

## [1.6.0] - 2026-12-28

> **Security, Constitutional Governance, & Architecture Convergence Release** —
> unifies monotonic `_Authority` derivation across every `Runtime` / `AgentPool`
> / `SubagentService` / `ChatSession` / MCP entry point (S1–S5), ratifies
> `CONSTITUTION.md` v3.8 (Amendment 7 Part 1: four-tier stability model),
> decomposes all remaining oversized modules under a repo-wide `<= 1,150`-line
> architectural guard, wires `_RunLog` as the primary recall/checkpoint ledger,
> and reduces checkpoint storage from quadratic `O(T^2)` to linear `O(T)` disk
> growth with fail-closed integrity checks.
>
> **Upgrade & Rollback Notes**:
> - `SubagentService` (`Experimental`) policies now strictly narrow parent
>   `Runtime` / service policies rather than overriding them.
> - `StateManager` v2 delta checkpoints read legacy `v1.3`–`v1.5.0` snapshots
>   cleanly, but older `v1.5.0` readers cannot read v2 delta checkpoints (one-way
>   format upgrade for shared storage).
> - `Runtime.resume()` now fails closed on write confirmations if the paused run
>   originally carried a non-serializable per-run `confirmation_handler`.

### Security

- **Unified `_Authority` derivation across all Runtime / Pool / Subagent / Chat entry points (fixes S1–S4)**:
  - **S1**: Fixed `Runtime._tool_gateway_for_run()` bypassing a Runtime-level
    `confirmation_handler` (e.g. deny-all) when `Runtime` was constructed with
    no initial tools (`tools=[]`) and a per-call `confirmation_handler` was
    supplied. All gateways now derive through `Runtime._build_gateway_from_authority()`.
  - **S2**: Fixed `CompositePermissionPolicy.evaluate()` and
    `narrow_permission_policy()` dropping direct `rules` or non-`ALLOW`
    `default_action` attached to a `CompositePermissionPolicy` during narrowing.
  - **S3**: Removed `_allow_policy_override=True` from `SubagentService` and
    `AgentPool._create_isolated_session()`; `AgentPool` and `SubagentService`
    now derive monotonically from `Runtime._authority.narrow(...)` so a child
    or subagent can never widen a `Runtime` or service-level `DENY`/`ASK`.
  - **S4**: Added `_Authority.guardrail_approval_callback` and
    `ToolGateway(..., guardrail_confirmation_callback=...)` so a child's own
    `approval_handler` can never self-approve a parent `Runtime` guardrail's
    `GuardrailAction.REQUIRE_APPROVAL` when the parent scope lacks an approval
    handler.
  - **MCP & tool-swap boundary hardening**: `Runtime.connect_mcp()` now creates
    its `ToolGateway` through `Runtime._build_gateway_from_authority()`, and
    per-session tool swaps (`replace_tools=True` in `AgentPool` / `SubagentService`
    / `ChatSession`) now preserve the parent gateway's sandbox execution
    `backend`, `guardrails`, `idempotency_cache_limit`, and monotonically
    narrowed `permission_policy`.
  - Added a 144-case cross-entry-point differential security test suite
    (`tests/test_v151_security_and_major_fixes.py`) through real `ToolGateway`
    instances asserting that any tool call allowed for a child is also allowed
    for its parent `Runtime`.
- **MCP cross-server tool name collision guard (fixes S5)**:
  `register_mcp_tools()` now rejects a tool whose qualified name collides with
  an existing MCP tool owned by a *different* `server_name` (e.g. server `"a"`
  tool `"b.c"` vs server `"a.b"` tool `"c"`), preventing a read-only tool from
  one server from silently overwriting a write tool from another server.

### Architecture & Governance

- **Constitution v3.8 (Amendment 7 Part 1 ratified)**:
  Formally codified the four-tier stability model (`Stable`, `Stable-Deprecated`,
  `Experimental`, `Internal`) in `CONSTITUTION.md` v3.8 Chapter VI, updated
  Principle 9 status wording, split the unimplemented `ledger` cognitive
  primitive into Draft Amendment 8 (`specs/constitution-amendment-8-task-ledger.md`),
  and updated all 11 stale `v1.5.0` deprecation warnings across `experimental/`,
  `memory/`, and `rag/` to reference Constitution v3.8 (`v1.6.0+`).
- **Principle 6 structured trace evidence for `max_tokens` clamping**:
  Whenever `clamp_config_max_tokens()` lowers caller `max_tokens` (turn loop,
  direct-answer fast path, or structured-output finalizer), an
  `EventType.STATE_CHANGE` trace event (`kind="max_tokens_clamped"`,
  `max_tokens_clamp`, `semantic_downgrades: ["max_tokens_clamped"]`) is
  recorded before the provider call (preserving evidence even if the provider
  raises, without emitting synthetic `EventType.TURN` events), and normal turns
  also include `max_tokens_clamp` in their `EventType.TURN` metadata.
  Compression-call clamping in `context/_llm_summarizer.py` now logs an `INFO`
  diagnostic as well.
- **Whole-repo modularization & permanent architectural guards**:
  Decomposed all 6 remaining oversized modules (`context/compression.py`
  2,170→463 lines, `cli/main.py` 1,873→341 lines, `runtime_core.py`
  1,830→902 lines, `gateway/providers/openai_compatible.py` 1,321→777 lines,
  `runtime/_tool_runner.py` 1,201→774 lines, `eval/gate.py` 1,105→619 lines)
  preserving all Stable public exports and primary internal re-exports, and
  locked a whole-repo `<= 1,150` line ceiling plus automated Redline 3 checks
  in `tests/test_architecture_boundaries.py`.
- **`_RunLog` primary recall source & linear-disk `O(T)` delta checkpoints**:
  - `CognitiveHandler` now attaches the live `_RunLog` directly so `recall`
    reads primarily from `_RunLog` (retaining seeded `_turn_log` fallback for
    `ChatSession(max_history=...)` trimmed history and text-only terminal turns)
    and `pin`/`unpin` append immediately to `_RunLog`.
  - Replaced all 64 direct `agent._*` private-attribute accesses in
    `runtime/_conversation_checkpoint.py` with explicit checkpoint host methods
    via `_CheckpointHostMixin` (locked at 0 in `_conversation_checkpoint.py` by
    an AST guard test).
  - `StateManager` now writes append-only `_arcana_run_log` deltas
    (`entries_delta`) and omits duplicate `state.messages` on delta checkpoints
    across JSONL, SQLite, and in-memory backends — reducing checkpoint disk
    and storage growth from `O(T^2)` to linear `O(T)` while preserving full
    canonical hash verification, fail-closed tamper/corruption detection
    (including failing closed with `HashVerificationError` on torn or corrupt
    terminal checkpoint records and cross-`run_id` mismatches), and backward
    compatibility reading legacy v1.3/v1.4/v1.5.0 checkpoints.
    *(Upgrade/rollback note: v2 delta checkpoints written by this release
    cannot be read by older v1.5.0 readers; rollbacks across mixed-version
    deployments sharing checkpoint storage must account for this one-way format
    upgrade.)*
- **Event bus & ordering documentation**:
  Unified run-level lifecycle emissions (`run_start` / `run_end` / `error`)
  across `Runtime.run()`, `Runtime.resume()`, and `ChatSession.send()` behind
  typed helpers on `_EventBus` alongside turn-level `_EventDispatcher`.
  *(Scope & ordering note: `Runtime.stream()` yields `StreamEvent` items
  directly without emitting `run_start`/`run_end` hooks, and `ChatSession.stream()`
  emits `error` only on failure; since `v1.4.1`, `_EventDispatcher` awaits
  turn/tool observer hooks immediately before yielding the matching
  `StreamEvent`.)*

### Fixed

- **Bedrock & unlisted Claude family pricing (fixes M1)**:
  `get_model_capabilities()` now strips AWS Bedrock / cloud vendor prefixes
  (e.g. `anthropic.`, `us.anthropic.`, `eu.anthropic.`, `global.anthropic.`)
  and adds family-level Claude fallback entries (`claude-opus-`,
  `claude-sonnet-`, `claude-haiku-`, `claude-fable-`, `claude-mythos-`) so
  Bedrock and future numbered Claude variants never silently drop to generic
  `$0.15/$0.60` fallback pricing (fixing ~107× Opus underbilling).
- **Stop tool execution on post-turn budget overshoot in `raise` mode (fixes M2)**:
  When a turn's settled LLM cost already exceeds `max_cost_usd` under
  `on_budget_exceeded="raise"` — or settled `tokens_used` exceeds `max_tokens`
  before dispatching follow-up tools or a structured-output finalizer —
  `ConversationAgent` now skips `_execute_turn_tools()` and finalizer calls
  and raises `BudgetExceededError` immediately after recording billed usage
  and emitting `TURN_END`.
- **Live MCP registry sharing & dynamic guardrail callback revocation**:
  - `build_gateway_from_authority()` now shares `base_gateway.registry` (or
    overlays it via `ToolRegistry(parent=...)` when per-run `extra_tools` are
    supplied) so dynamic MCP `tools/list_changed` reclassifications (e.g.
    READ → WRITE) take effect immediately in active `ChatSession` and scoped
    gateways.
  - `ToolGateway.guardrail_confirmation_callback` now inherits
    `confirmation_callback` dynamically when unset, so revoking
    `gateway.confirmation_callback = None` immediately revokes guardrail
    approval as well; falsey custom execution backends (`__len__() == 0`) are
    no longer replaced by `InProcessBackend`.
  - `get_model_capabilities()` now checks exact caller/built-in registrations
    before stripping Bedrock vendor prefixes and adds Claude 3 / 3.5 family
    fallbacks (`claude-3-opus-`, `claude-3-5-sonnet-`, `claude-3-sonnet-`,
    `claude-3-5-haiku-`, `claude-3-haiku-`).
  - `Runtime.resume()` now syncs final post-resume messages and `_RunLog`
    (including post-resume unpins) before writing the terminal `run_finished`
    checkpoint, and fails closed (denying write confirmations) when resuming a
    run that paused with a per-run `confirmation_handler` so a pre-pause veto
    cannot silently widen to `Runtime`'s handler.
- **`ChatSession` `PinState` rollback on failed turns**:
  `ChatSession` now passes an isolated deep copy of `PinState` into each
  per-turn agent and only commits updated pins on turn success, preventing
  failed `send()` calls from leaking uncommitted pins into session state.
- **Chunked `recall` default page sizing**:
  `CognitiveHandler.handle_recall()` now reserves 2,048 chars of JSON envelope
  headroom below the tool-result char ceiling and caps default page size at
  32,000 chars, preventing default pages from overflowing `max_chars` on tight
  windows or dumping 1M-char pages on 1M-context models.
- **Token estimation & bidirectional calibration**:
  Reduced `estimate_tokens()` overestimation on Hangul, Japanese Kana, CJK
  punctuation/fullwidth (1 tok/char), Emoji (2 tok/char), and CamelCase
  identifiers with 1–2 digits; allowed `calibrate_token_ratio()` (and
  `WorkingSetBuilder` / `compression.py`) to calibrate both upward and downward
  (`[0.25, 2.5]`) once observed provider `prompt_tokens` arrive.
- **`max_tokens` clamp observability & `resume()` calibration determinism**:
  `clamp_config_max_tokens()` now logs an `INFO` diagnostic whenever
  `max_tokens` is reduced; `_observed_token_ratio` is now persisted in
  `_arcana_run_config` checkpoints and restored on `resume()`.

### Notes & Governance Alignment

- **Unified event dispatcher ordering (clarification from `v1.4.1`)**:
  With the internal event dispatcher introduced in `v1.4.1`, `Runtime.on(...)`
  lifecycle observer hooks for `turn_end` run synchronously inside
  `emit_turn_end(...)` immediately before yielding the corresponding
  `StreamEventType.TURN_END` item to `astream()` / `Runtime.stream()`
  consumers.
- **Stability & convergence docs reconciled**:
  Updated `specs/architecture-convergence-plan.md`, `specs/memory-design.md`,
  `specs/v1.0.0-stability.md`, `specs/v2.0.0-stability.md`, `docs/guide/stability.md`,
  `CLAUDE.md`, and `AGENTS.md` to reflect Constitution v3.8 ratification
  (Amendment 7 Part 1 — four-tier stability model; `ledger` split to Draft
  Amendment 8), record stability classification for `Runtime.reset_budget()`,
  `Runtime.register_tool()`, and `Runtime.tool_names`, and align actual
  shipped vs deferred milestones.

## [1.5.0] - 2026-12-24

> **Evidence-driven minor release** — addresses the contract-level and
> production-runtime gaps surfaced by external PyPI dogfooding (`v1.4.1`) and
> production deployments (`roboot` / `messageinfra`). All public API additions
> are SemVer-minor backward-compatible; runtime cost accounting, pre-flight
> budget enforcement, and several defaults changed (see **Changed & Migration
> Notes** below).

### Added

- **Model-aware pricing with cache read/write discounts** (`arcana.utils.models`,
  `arcana.contracts.llm`, `arcana.gateway.budget`):
  - Extended `ModelCapabilities` with optional per-1M USD rate fields
    (`input_cost_per_1m`, `output_cost_per_1m`, `cache_read_cost_per_1m`,
    `cache_write_cost_per_1m`) and populated reference rates for major model
    families (Claude 3/4/4.5/4.6/4.7/5 incl. Opus/Sonnet/Haiku/Fable/Mythos,
    GPT-4o/4.1/5 incl. `-mini`/`-nano`/`-pro`,
    o1/o3/o4 incl. `-pro`, DeepSeek, Gemini 2.0/2.5/3, Kimi, MiniMax). Unlisted
    future/custom models can be registered via `register_model_capabilities()`.
  - Added `estimate_usage_cost()`, `estimate_preflight_cost()`, and
    `TokenUsage.cost_for_model()` / `TokenUsage.cost_breakdown()`, billing
    Anthropic `cache_read_input_tokens` / `cache_creation_input_tokens` and
    OpenAI `cached_tokens` at their discounted/cache rates instead of full
    uncached input price. Unpriced models log a one-time warning and set
    `BudgetTracker.has_estimated_fallback_cost`.
  - Added `BudgetTracker.check_preflight()` (recursively checked across
    hierarchical parent budgets).
- **Pre-flight budget & hard context window enforcement** (`arcana.runtime.conversation`,
  `arcana.runtime._direct_answer`, `arcana.context.compression`,
  `arcana.context.builder`):
  - Main turns, direct answers, and LLM compression calls now perform
    pre-flight budget checks (reserving minimum output headroom, counting
    `tool_calls.arguments` and per-message framing, using byte-aware non-ASCII
    and high-entropy ASCII heuristics for hex/Base64/non-BMP payloads, and
    self-calibrating against observed provider `prompt_tokens`) before invoking
    the provider and clamping per-call `max_tokens` against context window, token
    budget, and USD cost budget.
  - LLM turn usage is now settled into state and `BudgetTracker` immediately
    upon receiving the provider response (before `step_complete` yield or tool
    execution), so early stream `aclose()`, mid-tool cancellation, and
    `Runtime.resume()` failures preserve already-returned billed tokens and cost.
  - Failed/empty LLM compression responses now charge their actual spent tokens
    and USD cost unconditionally before falling back to zero-token keyword
    compression.
  - Added `enforce_hard_window_ceiling()` so post-compression working sets
    respect `max_context_tokens` (and `history_budget`, never widening past
    remaining window) without breaking atomic `tool_use`/`tool_result` pairs or
    dropping pinned system messages.
- **MCP production hardening** (`arcana.contracts.mcp`, `arcana.mcp.client`,
  `arcana.mcp.setup`, `arcana.mcp.transport.stdio`, `arcana.tool_gateway.validators`):
  - Added `validation_alias=AliasChoices("inputSchema", "input_schema")`
    (`populate_by_name=True`) on `MCPToolSpec` so real MCP servers' camelCase
    `tools/list` parameter schemas are preserved, and added JSON Schema union
    type list support (e.g. `["string", "null"]`) in tool argument validation.
  - Wrapped `MCPConnection.connect()`, `MCPClient.connect()` (including
    `list_tools()`), `setup_mcp_tools(..., continue_on_error=False)` multi-server
    rollback, and `StdioTransport.close()` in `BaseException` cleanup so
    failures, timeouts, or cancellation never leak orphan subprocesses; rejected
    duplicate server names and prevented MCP imports from silently overwriting
    existing local tools; replaced hardcoded `clientInfo.version` `"0.1.0"` with
    dynamic package version lookup.
  - Added `setup_mcp_tools(..., continue_on_error: bool = False, read_only_tools: dict[str, set[str]] | None = None)`
    for per-server graceful degradation, per-tool malformed-schema isolation,
    safe `tools/list_changed` refresh handling, and explicit operator read-only
    allowlists (which never override `destructiveHint=True` or
    `readOnlyHint=False`).
- **Chunked / offset `recall(ref, offset, limit)` & decoupled verbatim storage**
  (`arcana.contracts.cognitive`, `arcana.runtime.cognitive`,
  `arcana.runtime._tool_runner`):
  - Added `offset` / `limit` to `RecallRequest` and `total_chars`,
    `stored_chars`, `returned_range`, `truncated`, `next_offset` to
    `RecallResult`, with schema guidance, sibling-output ref compaction in
    turn-level recalls, and strict forward-progress pagination guarantees
    (`next_offset is None or next_offset > offset`).
  - Decoupled spill verbatim storage cap (`max(max_chars - 2048, 200_000)`)
    from small `max_context_tokens` windows so large source files remain fully
    recoverable page-by-page even inside a 12k context window.
- **Unified `run` / `resume` / `chat` result contracts & daemon/tool APIs**
  (`arcana.runtime_core`, `arcana._orchestration`, `arcana._chat_session`,
  `arcana.tool_gateway.gateway`, `docs/guide/stability.md`):
  - Added `Runtime.resume(..., response_format=..., on_parse_error=...)` to
    re-bind Pydantic structured output validation across process restarts
    (failing fast with `ValueError` if a conflicting schema is passed).
  - Added `ChatSession.send(..., response_format=..., on_parse_error=...)` and
    additive `ChatResponse` fields (`run_id`, `parsed`, `stop_reason`,
    `rejected_tools`), rolled `ChatSession.send()` / `stream()` usage up into
    `Runtime.tokens_used` / `Runtime.budget_used_usd`, and standardized
    `CONFIRMATION_REJECTED` error codes in `ToolGateway` and trace metadata.
  - Added synchronous thread-safe `Runtime.reset_budget()` (reporting counters),
    read-only `Runtime.tool_names`, and dynamic `Runtime.register_tool(..., replace: bool = False)`
    with tool-name/reserved-name validation and overwrite protection.

### Changed & Migration Notes

- **Real model pricing increases recorded `cost_usd` on frontier models**:
  `v1.4.x` billed all models at the flat `$0.15/M` input / `$0.60/M` output
  fallback. In `v1.5.0`, recorded costs reflect real model rates (e.g. ~20×
  higher for `claude-sonnet-4`, ~100× for `claude-opus-4`, ~16× for `gpt-4o`,
  with cache-read discounts applied). Review tight `Budget(max_cost_usd=...)`
  limits and downstream billing alerts before upgrading.
- **Pre-flight enforcement, token heuristics & output clamping**: Requests whose
  estimated input plus minimum output headroom (128 tokens for main/direct calls,
  256 tokens for compression; turn-0 token pre-flight is relaxed only for
  synthetic tiny caps `max_tokens < 256`) exceed remaining token or USD budget
  now fail fast (or pause under `on_budget_exceeded="pause"`) before hitting the
  provider. Pre-flight token ceilings rely on calibrated local estimates
  (calibration floor `1.10`) rather than exact server-side tokenization;
  `estimate_tokens()` now prices non-BMP scripts (4 tok/char), BMP CJK
  (~0.67 tok/char), non-CJK 3-byte scripts incl. CJK punctuation (2 tok/char),
  2-byte scripts (1 tok/char), and high-entropy ASCII runs (hex digests, Base64,
  random tokens at ~0.75 tok/char) conservatively, which may trigger context
  compaction earlier on hash/Base64/emoji/CJK-heavy payloads. Per-call
  `max_tokens` is clamped to remaining calibrated context window, token, and USD
  headroom (preserving `response_reserve` on large windows
  `>= 4× response_reserve` when raw input leaves at least `response_reserve`
  room, and falling back to remaining raw headroom when framing pushes
  calibrated input past the window while keeping `raw + max_tokens <= W`).
- **Strict JSON Schema `bool` rejection for numeric tool arguments**:
  `arcana.tool_gateway.validators` now supports JSON Schema union type lists
  (e.g. `["string", "null"]`) and rejects Python `bool` values for `integer` and
  `number` fields (matching JSON Schema semantics).
- **`minimax-m2*` capability defaults**: Added explicit `minimax-m2` capability
  entry (`is_reasoning=True`, `default_max_tokens=16384`, `default_timeout_ms=120000`,
  `supports_json_schema=False`).
- **Guardrail approval rejection error code**: Tool calls rejected by a
  guardrail approval handler now report error code `CONFIRMATION_REJECTED`
  (previously `GUARDRAIL_APPROVAL_REJECTED`), matching spec confirmation and
  `PermissionAction.ASK` denials.
- **Spill verbatim storage floor**: When `tool_result_spill_chars` is enabled,
  off-window verbatim retention uses `max(max_chars - 2048, 200_000)` chars,
  which increases checkpoint payload size proportionally to large spilled tool
  outputs.

## [1.4.2] - 2026-12-14

> **Bugfix patch release** — fixes 2 P0 blockers and 4 High/Medium runtime
> defects uncovered during external PyPI dogfooding (`anthropic==2.20.0`,
> Kimi Code, and MiniMax-M2.5). Zero changes to the stable public API surface.

### Fixed

- **Anthropic multi-system message preservation (`pin` no longer dropped on
  wire)**: `to_anthropic_request()` in
  `arcana.gateway.providers.anthropic` now concatenates all `role="system"`
  messages in order (instead of keeping only the first one), ensuring
  `WorkingSetBuilder` pinned facts and injected system blocks actually reach
  Anthropic and Anthropic-compatible backends.
- **Anthropic Python SDK v2+ (`anthropic>=2.x`) compatibility**: dynamically
  detect whether the installed `anthropic` SDK accepts top-level `temperature`
  on `AsyncMessages.create` / `AsyncMessages.stream` (removed in
  `anthropic==2.20.0`) and filter unsupported top-level kwargs before calling
  the SDK, preventing `TypeError` failures during LLM context summarization
  and explicit-temperature requests.
- **Anthropic `extra_headers` forwarding**: `_provider_setup.setup_providers()`
  now forwards `providers["anthropic"]["extra_headers"]` to
  `AnthropicProvider(..., extra_headers=...)` (`AsyncAnthropic(default_headers=...)`),
  matching the OpenAI-compatible provider setup.
- **Reject empty / thinking-only LLM compression summaries**:
  `compress_with_llm()` now strips leading `<think>...</think>` blocks and
  rejects empty summaries (triggering clean keyword fallback without committing
  a blank `CompactionOp` or falsely reporting `strategy="llm_summarize"`), and
  `build_llm_compression_request()` grants reasoning-safe output headroom
  (`api_max_summary_tokens >= 2048`) while keeping the concise summary prompt
  and post-truncation cap unchanged.
- **Honest truncation disclosure on `recall()`**: `CognitiveHandler.handle_recall()`
  now inspects recalled messages for storage-time truncation markers and
  populates `RecallResult.note` with the retained vs. original character count
  whenever stored verbatim content was capped.
- **Trace privacy consistency for `pin`**: `_EventDispatcher.emit_cognitive_primitive_event()`
  now redacts `args["content"]` on `pin` events (recording `content_chars` and
  `content_redacted: true`) when `trace_include_turn_content=False`, matching
  `recall` redaction defaults.
- **Clear stale pause-time `last_error` on resume & completion**:
  `resume_conversation()` and `ConversationAgent` now clear `state.last_error`
  when resuming to `RUNNING` and when transitioning to `COMPLETED`, preventing
  an earlier pause reason from remaining on a completed checkpoint.

## [1.4.1] - 2026-12-14

> **Internal kernel convergence & bugfix release** — zero changes to the stable
> public `arcana` / `Runtime` / `ChatSession` / `AgentPool` / `RuntimeConfig`
> API surface (opt-in 3D eval gate helpers are scoped to `arcana.eval`) and
> 100% backward compatible with `v1.3`/`v1.4` checkpoints and user code.

### Fixed

- **Monotonic confirmation & permission composition on per-run / per-chat tool
  gateways**: `Runtime._tool_gateway_for_run()` and
  `ChatSession._resolve_tool_gateway()` now compose runtime-level and
  per-run/per-session `confirmation_handler` callbacks via logical AND
  (`_compose_confirmation_callbacks`) and compose `permission_policy` via
  `narrow_permission_policy`, preventing a per-run or per-chat
  `confirmation_handler` from bypassing a runtime-level denial.
- **Guaranteed valid JSON on oversized `recall()` responses**: when a recalled
  payload expands past `max_chars` due to dense JSON escaping (e.g. newlines,
  quotes, and backslashes in large source files), `_fit_recall_json_within_limit()`
  now trims recalled message contents against the actual serialized `json.dumps()`
  length and marks `"truncated": true` instead of slicing JSON mid-payload.
- **Error-signature repetition guard**: `_ToolCallTracker` now detects
  consecutive identical `(tool_name, error_category, error_code)` failures even
  when the LLM mutates arguments between retries, injecting a structured
  `[Runtime observation]` diagnostic note at 3 consecutive failures and
  resetting cleanly on success.
- **Duplicate/case-colliding skill conflict warning**: active skill selection
  emits a structured warning when two loaded skills collide in name.

### Changed (Internal Kernel Refactoring)

- **Internal `_Authority` envelope (`arcana.runtime._authority`)**: unified
  permission policies, monotonic approval gates (with fail-closed parent
  barriers), tool allowlists, hierarchical `BudgetTracker` links, and immutable
  `trace_tags` (`bundle_id` anchor) inside `Runtime`, `AgentPool`, and
  `ChatSession`.
- **Internal `_RunLog` fact ledger (`arcana.runtime._run_log`)**: append-only
  run log with immutable `_RunLogHeader` (`provider`, `model_id`,
  `tools_bound`, `skills_loaded`, `config_digest`) and pure projections
  (`project_messages`, `project_pin_state`, `project_turn_log`,
  `project_compactions`), unifying periodic and pause checkpoint writes into a
  single `sync_checkpoint_working_memory()` path while retaining 100% fallback
  compatibility for legacy `v1.3`/`v1.4` checkpoints.
- **Single structured-output validator & unified event dispatcher**: collapsed
  three duplicated structured-output parsers across `_session.py`,
  `runtime_core.py`, and `conversation.py` into
  `arcana.runtime._structured_output`, and consolidated trace / lifecycle /
  stream fan-out into `arcana.runtime._event_dispatcher`.
- **Three giant files decomposed**:
  - `src/arcana/context/builder.py`: 2,245 → 847 lines (-62.3%; extracted
    `context/compression.py` and `context/skill_injection.py`)
  - `src/arcana/runtime/conversation.py`: 2,206 → 1,100 lines (-50.1%;
    `_run_turn_loop` 694 → 149 lines, -78.5%; extracted `_event_dispatcher.py`,
    `_tool_runner.py`, `_direct_answer.py`)
  - `src/arcana/runtime_core.py`: 2,210 → 1,470 lines (-33.5%; extracted
    `_provider_setup.py` and `_orchestration.py`, locked into AST boundary
    guards)
- **3D differential eval gate (`arcana.eval.gate`)**: added opt-in 3D
  differential gating (`DifferentialGateConfig` / `check_3d` / `compare_3d`)
  evaluating outcome/post-conditions, zero silent policy violations, and
  token/step/cost amplification ratios, plus static AST
  `detect_silent_exception_swallowing()`.

### Testing

- **Constitutional invariant property tests (`hypothesis`)**: added 6
  property-based test suites in `tests/test_constitutional_properties_v15.py`
  plus dedicated internal invariant suites for `_Authority` (3-level nesting),
  `_RunLog` (75-example projection & checkpoint round-trip), context/runtime
  decomposition, error-signature circuit breaker, and 3D eval gating.

## [1.4.0] - 2026-12-09

### Behavior Changes

> **Important**: `v1.4.0` lands several deliberate runtime behavior improvements
> and fixes that may visibly change token usage, resume semantics, or context
> markers. Review each item below before upgrading.

- **Model-aware `context_window` resolution with `max_context_tokens=200_000`
  default guardrail** (`arcana._agent_factory`, `arcana.RuntimeConfig`):
  replaced 5 hardcoded `128_000`-token window fallbacks with
  `resolve_context_window()`: explicit override →
  `get_model_capabilities(model_id).context_window` → `128_000` fallback,
  capped by `RuntimeConfig.max_context_tokens` (default **`200_000`**; can be
  overridden per run via `Runtime.run(..., max_context_tokens=...)`).
  - *Cost impact*: Claude / o-series models now use their full 200k window
    (compression starts around ~100k tokens instead of ~64k); DeepSeek 128k
    models are unchanged; Gemini / GPT-4.1 / GPT-5 / Kimi models cap at 200k
    by default to avoid surprise long-context tier billing.
  - Set `max_context_tokens=None` to explicitly opt into the full model window
    (emits a one-time `UserWarning` if `Budget.max_tokens` is smaller than the
    uncapped window).
- **`Runtime.resume()` restored 6 missing turn-loop behaviors**
  (`arcana.runtime.conversation`, `arcana.runtime._conversation_checkpoint`):
  `resume_conversation()` now executes through the unified `_run_turn_loop()`
  shared with `astream()`, restoring:
  1. Periodic, error, and budget-threshold checkpointing during resumed runs;
  2. `turn_start` / `turn_end` lifecycle hook emission;
  3. `TURN`-level trace persistence;
  4. Cross-pause repeat tool-call (spin-loop) detection and `[Runtime observation]`
     injection;
  5. Tool failure diagnostics (`_diagnose_tool_failure` → `ErrorDiagnosis`);
  6. `state.last_error` population when `assessment.failed` is set.
- **`Runtime.stream()` aligned with `Runtime.run()`**
  (`arcana.runtime_core`, `arcana.contracts.streaming`):
  - `StreamEvent.status` is now populated on `RUN_COMPLETE` with
    `"completed"`, `"failed"`, or `"paused"` (and `error` on failure), fixing
    ambiguous empty `RUN_COMPLETE` events when `max_turns` is exhausted.
  - `Runtime.stream()` now honors `on_budget_exceeded="pause"` (persisting a
    resumable checkpoint and terminating with `RUN_COMPLETE(status="paused")`)
    and final-answer `response_format` (populating `RUN_COMPLETE.content` with
    validated JSON and `metadata["structured_output"]` with the validated dict).
  - `Runtime.chat()` / `create_chat_session()` now emits a one-time
    `UserWarning` when the parent `Runtime` is configured with
    `on_budget_exceeded="pause"` instead of silently ignoring it.
- **Cross-run memory (`RunMemoryStore`) stops storing `answer[:300]` as facts
  and narrows heuristic extraction** (Memory M0, `arcana.memory.run_memory`):
  `extract_from_run()` no longer saves raw model answers under `Result:` (which
  previously turned hallucinations into high-priority facts), scans ONLY the
  user `goal` with narrow name/preference triggers bounded at punctuation,
  lowers auto-extracted importance from `0.7` to `0.5`, and stamps
  `metadata["source"] = "user_stated"`.
- **Tool-result pruning now uses structured `ToolResult.success`** (Memory M0,
  `arcana.context.builder`): Phase 0 pruning checks private
  `Message._tool_success is False` rather than scanning output text for the
  substrings `"error"` / `"failed"`. Successful tool outputs mentioning the
  word `"error"` are now pruned normally, while failed tool results without
  those keywords are protected.
- **Unified `arcana:` addressable compression markers & KV prefix-cache
  preservation** (Memory M1 + DSH-inspired optimizations,
  `arcana.context.builder`, `arcana.gateway.providers.anthropic`,
  `arcana.runtime.conversation`):
  - Compressed, tool-pruned, spilled, and LLM-summarized messages now use
    `[arcana:compressed ...]`, `[arcana:tool-pruned ...]`,
    `[arcana:spilled ...]`, and `[arcana:summary ...]` headers with turn/call
    pointers (`ref=tN` / `ref=tN#cM`). `recall(...)` hints are emitted
    **only** when `recall` is enabled in `cognitive_primitives`.
  - **Cache-friendly Phase 0 pruning** (`ContextStrategy.tool_result_prune_min_utilization=0.35`):
    below 35% context utilization, Phase 0 leaves history untouched so provider
    KV prefix caches stay hot; above 35%, pruning advances in discrete epochs
    instead of mutating the prefix every turn (set `0.0` for legacy immediate
    per-turn pruning).
  - **Committed `CompactionOp` projections & opt-in same-prefix LLM compaction**
    (`ContextStrategy.prefix_cache_compaction=False` by default in `v1.4.0`;
    default-on evaluation slated for `v1.5.0`): once LLM summarization runs,
    the summary replaces `messages[start:end]` via a committed projection
    (persisted in `working_memory["_arcana_compactions"]`, carrying forward
    prior `turns_covered` across consolidated epochs) while raw history stays
    append-only — eliminating redundant per-turn LLM re-summarization and
    keeping prefixes byte-stable across turns. Opting into
    `prefix_cache_compaction=True` replays the warm prefix on text-only
    histories (automatically falling back to standalone summarization when tool
    blocks are present without tool definitions).
  - **Anthropic multi-turn conversation history `cache_control` breakpoint**:
    automatically places `{"type": "ephemeral"}` on the trailing non-thinking
    content block when `len(messages) >= 2` and `prompt_caching` is enabled
    (strictly within Anthropic's 4-breakpoint limit).
  - **Opt-in Inline & Spill on tool arrival**
    (`ContextStrategy.tool_result_spill_chars=None` by default in `v1.4.0`;
    default-on evaluation slated for `v1.5.0`): when configured together with
    `cognitive_primitives=["recall"]` and `mode != "off"`, successful tool
    outputs exceeding the threshold enter active context as compact head+tail
    previews (`[arcana:spilled ref=tN#cM ...]`) while the bounded verbatim
    payload is preserved in `_turn_log` and checkpoints
    (`Message._verbatim_content`) for lossless `recall(ref="tN#cM")`. Failed
    tool outputs and cognitive primitive results are never spilled, and
    `COGNITIVE_PRIMITIVE` trace events redact recalled message bodies unless
    `trace_include_turn_content=True`.

### Added

- **Unified `ConversationAgent` factory & extended checkpoint snapshots**
  (`arcana._agent_factory`): single production instantiation point for all
  `ConversationAgent` paths (`_session.py`, `_chat_session.py`,
  `Runtime.resume`, `Runtime.stream`), locked by AST boundary tests in
  `tests/test_architecture_boundaries.py`. Checkpoints now persist `max_turns`,
  `auto_route`, `skills`, `tools` (warning on resume if a previously bound
  tool is missing), and per-run `max_context_tokens`.
- **Architecture boundary AST guards** (`tests/test_architecture_boundaries.py`):
  enforces zero reverse imports across `contracts/`, `runtime/`, `context/`,
  `tool_gateway/`, `sdk.py`, and `runtime_core.py`, and guarantees single-factory
  `ConversationAgent` construction.
- **Addressable compression & recall references (Memory M1)**:
  - `RecallRequest.ref` (`arcana.contracts.cognitive`): additive optional field
    accepting `"t<N>"` and sub-turn `"t<N>#c<M>"` references with cross-field
    validation against `turn`; `RecallResult.turn` remains `int`.
  - `MessageDecision.ref` (`arcana.contracts.context`): additive optional field
    aligning `CONTEXT_DECISION` trace records with `arcana:` compression markers.
  - `Message._turn` / `_origin_index` persisted across checkpoints and used by
    `resume_conversation()` to rebuild `CognitiveHandler._turn_log`, enabling
    post-resume `recall` of pre-pause turns even when
    `trace_include_prompt_snapshots=False`.
  - LLM summary source-turn citation validation strips hallucinated `(tN)`
    references and records stripped refs in `ContextDecision.explanation`.
- **`AgentPool` multi-agent mechanism sink** (`arcana.multi_agent.agent_pool`,
  `arcana.contracts.permission`, `arcana.gateway.budget`, `arcana.runtime_core`):
  added optional `permission_policy`, `approval_handler`, and `bundle_id` on
  `AgentPool` / `Runtime.collaborate()`, plus per-agent `permission_policy`,
  `approval_handler`, and `budget` on `AgentPool.add()`. Per-agent policies
  monotonically narrow runtime/pool policies (`DENY > ASK > ALLOW`, via
  `CompositePermissionPolicy` / `narrow_permission_policy`), per-agent
  `approval_handler` composes via logical AND with runtime/pool handlers and
  fails closed whenever a parent policy or write tool requires confirmation
  with no parent handler configured, and per-agent `BudgetTracker`s link to
  the pool tracker via `parent=` so an agent can never widen pool permissions
  or escape pool budget caps. `SubagentService` delegates session & budget
  plumbing to `AgentPool`.
- **`TraceEvent.agent_name: str | None`** (`arcana.contracts.trace`): additive
  free-form agent attribution field replacing deprecated `TraceEvent.role`.
- **`StreamEvent.status: str | None`** (`arcana.contracts.streaming`): additive
  terminal status field for `RUN_COMPLETE`.
- **Live 5-provider smoke test matrix** (`tests/live/test_provider_matrix.py`):
  9-scenario release-gate suite across OpenAI, DeepSeek, Anthropic, Gemini 3,
  and Kimi, registered under the `live` pytest marker (`pytest -m live`).
- **Stability docs & Constitution Amendment 7 draft**:
  synced `specs/v1.0.0-stability.md`, `specs/v2.0.0-stability.md`, and
  `docs/guide/stability.md` to the four-tier model, and drafted
  `specs/constitution-amendment-7-stability-tiers-and-ledger.md`.

### Changed

- **Broke all 6 reverse layer dependencies (PR 1.1)**: extracted
  `estimate_tokens`/`_content_text` (`arcana.utils.tokens`),
  `strip_code_fences` (`arcana.utils.text`), `build_content_blocks`
  (`arcana._content`), shared config/result models (`arcana._config`), and
  `_FunctionToolProvider` (`arcana.tool_gateway.function_tool`), keeping full
  re-export compatibility, and removed the empty `arcana.streaming/` shell.
- **Memory M0 multilingual tokenization & pin checkpointing**:
  - `RunMemoryStore._tokenize()` now handles Latin/accented words, Cyrillic
    (Russian), Korean Hangul (words + character bigrams for particles), Chinese
    Hanzi, and Japanese Kanji/Hiragana/Katakana bigrams with zero third-party
    dependencies so non-English cross-run memory retrieval scores accurately.
  - `PinState` is persisted in `working_memory["_arcana_pins"]` on checkpoints,
    explicitly cleared when all pins are removed (preventing unpinned items
    from resurrecting after resume), and restored on `Runtime.resume()`.

### Fixed

- **`Runtime.resume()` MCP auto-connect**:
  `Runtime.resume()` now auto-connects configured MCP servers before checking
  bound tools. `resume()` strictly accepts `PAUSED` checkpoints (crash-checkpoint
  recovery with concurrency locking/leases is planned for `v1.5.0`).
- **Pydantic v2 `json_encoders` deprecation warnings on import**:
  migrated `StateSnapshot`, `AgentState`, and `TraceEvent` from deprecated
  `ConfigDict(json_encoders=...)` to `@field_serializer(..., when_used="json")`
  so bare `import arcana` emits zero warnings even under `python -W error`.
- **`ChatSession` / `AgentPool` monotonic turn numbering & cross-`send()`
  `recall`/`pin`**: turn numbering now continues monotonically across
  `ChatSession.send()` / `stream()` calls and preserves each session's recall
  turn log and `PinState`, preventing `recall(turn=1)` in a later `send()` from
  returning the wrong turn's messages.
- **`Runtime.resume()` dropped runtime configuration**: resumed runs now
  restore `ContextStrategy`, `skill_registry`, `max_skills`,
  `cognitive_primitives`, `pin_budget_fraction`, `trace_include_*`, and
  `tool_calling_hint(s)`.
- **`ChatSession` tool-call trace tagging inside `AgentPool`**:
  `_resolve_tool_gateway()` now receives the pool-tagged trace writer so
  per-session `TOOL_CALL` and permission events inherit `source_agent` and
  `bundle_id`.
- **`graph/LLMNode` budget & trace bypass**: `LLMNode` and
  `Runtime.make_llm_node(budget=...)` now enforce `BudgetTracker` and forward
  `TraceContext` to the gateway.
- **`WorkingSetBuilder._msg_role()` on Python 3.11+ `str, Enum`**: fixed role
  string formatting returning `"MessageRole.USER"` instead of `"user"` in L3
  compression markers and summarizer transcripts.

### Deprecated

All deprecations below emit `DeprecationWarning` starting in `v1.4.0` (bare
`import arcana` remains warning-free):

- **`TraceEvent.role` / `AgentRole`** (non-`SYSTEM` values) — scheduled for
  removal in `v2.0.0`. Use `TraceEvent.agent_name`.
- **`arcana.graph` (`arcana.StateGraph`, `START`, `END`, `append_reducer`,
  `GraphCheckpointer`, `Runtime.graph()`, `make_llm_node()`,
  `make_tool_node()`)** — frozen for new features in `v1.4.0`; extracting to
  standalone `arcana-graph` package in `v2.0.0`.
- **`arcana.contracts.runtime.RuntimeConfig`** (legacy V1 config contract) —
  scheduled for removal in `v2.0.0`. Use top-level `arcana.RuntimeConfig`.
- **`MetricsHook` & `BudgetWarningHook`** (`arcana.observability.hooks`) —
  V1-only hooks scheduled for removal in `v2.0.0`.
- **Experimental / un-wired legacy modules** (scheduled to move out of core
  earliest `v1.5.0` pending Amendment 7 ratification): `arcana.rag.*`,
  `arcana.experimental.subagents.SubagentService` (graduating to
  `AgentPool.delegate()` / `AgentPool.as_tool()` in `v1.5.0`), and legacy
  `arcana.memory.{episodic,long_term,working,manager}` (use
  `Runtime(memory=True)` / `RunMemoryStore`).

### Migration

- **`TraceEvent.role` → `TraceEvent.agent_name`**:
  ```python
  # Before
  TraceEvent(run_id=run_id, event_type=EventType.LLM_CALL, role=AgentRole.PLANNER)
  # After
  TraceEvent(run_id=run_id, event_type=EventType.LLM_CALL, agent_name="planner")
  ```
- **`arcana.contracts.runtime.RuntimeConfig` → `arcana.RuntimeConfig`**:
  ```python
  # Before (V1 policy/reducer config)
  from arcana.contracts.runtime import RuntimeConfig
  # After (V2 conversation Runtime config)
  from arcana import RuntimeConfig
  ```
- **`MetricsHook` → `Runtime.on(...)`**:
  ```python
  # Before (V1 hook)
  hook = MetricsHook()
  # After (V2 lifecycle observer — callbacks receive typed Pydantic events via `event=`)
  from arcana.contracts.lifecycle import LLMResponseEvent, TurnEndEvent

  metrics = {"turns": 0, "llm_calls": 0, "tokens": 0, "cost_usd": 0.0}

  def on_llm_response(*, event: LLMResponseEvent) -> None:
      metrics["llm_calls"] += 1

  def on_turn_end(*, event: TurnEndEvent) -> None:
      metrics["turns"] += 1
      metrics["tokens"] += event.turn_tokens
      metrics["cost_usd"] += event.turn_cost_usd

  runtime.on("llm_response", on_llm_response)
  runtime.on("turn_end", on_turn_end)
  ```
- **`arcana.StateGraph` / `Runtime.graph()`**:
  Migrate linear pipelines to `Runtime.chain([ChainStep(...), ...])` or plain
  Python async control flow, or adopt the standalone `arcana-graph` package
  when released for `v2.0.0`.

## [1.3.1] - 2026-12-04

### Fixed

- **`arcana doctor` crash on core-only installs** (`arcana.cli.dx`): wrapped
  `importlib.util.find_spec()` in `_is_module_installed()` catching
  `ModuleNotFoundError` and `ValueError`. Previously, checking dotted optional
  extras such as `google.genai` crashed with `ModuleNotFoundError: No module
  named 'google'` whenever the `[gemini]` extra was not installed.

## [1.3.0] - 2026-12-04

### Added

- **Constitution v3.7 ratified** (`specs/constitution-amendment-6-self-evolution-boundaries.md`):
  formalizes Arcana's self-evolution boundaries (proposal before mutation,
  evidence before acceptance, human approval for authority surfaces, sandbox
  before merge, rollback evidence, no self-preservation, and Chapter VI
  semver discipline for evolved artifacts).
- **Offline self-evolution pipeline & LLM proposer** (`arcana.eval.evolution`,
  `arcana.eval.proposer`):
  `build_evidence_bundle_from_traces`, `create_proposal`, `evaluate_proposal`,
  `render_review_markdown`, `write_proposal_artifact`,
  `DEFAULT_EVOLUTION_GATE_CONFIG`, `extract_failure_digest`,
  `SkillImprovementDraft`, and `OfflineSkillProposer`. Connects persisted JSONL
  traces -> F5 `TraceSignals` + scoped failure digest -> offline LLM candidate
  `SKILL.md` draft + unified diff -> digest-anchored `EvidenceBundle` ->
  `EvolutionProposal` -> `RegressionGate` + sandbox verification ->
  `PromotionRecord` + reviewable artifact packets without ever mutating live
  files or runtime state. Authority-touching targets (structural or behavioral)
  automatically defer to `AWAITING_HUMAN` unless explicit non-proposer human
  approval and attestation are provided.
- **Zero-dependency persistent `SQLiteStorageBackend`** (`arcana.storage.SQLiteStorageBackend`):
  implements `StorageBackend` (trace events, checkpoints, and namespaced KV) on
  stdlib `sqlite3` with WAL mode, lock serialization, and `asyncio.to_thread`.
  Wired into `StateManager(..., storage=...)` and `Runtime(..., storage=...)` so
  `on_budget_exceeded="pause"` + `Runtime.resume()` persist and resume durably
  across process restarts.
- **Phase 4 DX & ops CLI** (`arcana.cli.dx`, wired into `arcana.cli.main`):
  - `arcana doctor` — diagnoses local providers (env presence only, never prints
    raw secrets), optional extras, trace/checkpoint dirs, and skill integrity.
  - `arcana trace timeline <run_id>` — human-readable per-turn event timeline
    with `--agent`, `--tool`, `--json`, and F5 signal summary.
  - `arcana trace bundle-export <bundle_id> --out bundle.zip` (also via
    `arcana trace bundle <id> --out bundle.zip`) — exports correlated runs +
    manifest + per-run signals with default API-key/token redaction and an
    explicit privacy warning.
  - `arcana skills list` / `arcana skills show <name>` — inspects discovered
    `SKILL.md` capabilities, lifecycle state, token estimate, and integrity digests.
  - `arcana eval signals <run_id>`, `arcana eval propose ...`, and
    `arcana eval evolve --run-id <id> --skill <SKILL.md>` — extracts
    deterministic F5 trace signals, packages manual proposals, or runs
    `OfflineSkillProposer` to draft a unified diff review packet from traces.
- **Isolated `SubprocessBackend`** (`arcana.tool_gateway.SubprocessBackend`):
  implements `ExecutionBackend` to run top-level importable Python tools in a
  child subprocess with OS fd-level stdout isolation (`os.dup(1)`/`os.dup2(2, 1)`
  so neither `print()` nor child commands corrupt the JSON protocol), strict
  timeout + cancellation cleanup (never leaves orphan workers), optional `cwd`
  scoping, and default credential-stripping (`*_API_KEY`, `*_SECRET`,
  `*_TOKEN`, `*_PASSWORD`). Refuses un-isolatable closures without silent
  in-process downgrade unless `allow_in_process_fallback=True` is set.
- **Real-world integration suite & killer examples**:
  added `tests/integration/test_real_scenarios.py` (memory survival, durable
  SQLite pause/resume, live guardrail recovery, live trace-to-skill evolution),
  `examples/19_durable_sqlite_pause_resume.py`, and
  `examples/20_safe_tools_and_skill_evolution.py`.

### Changed

- **Internal modularization of `runtime_core.py` and `runtime/conversation.py`**:
  extracted `ChatSession` / `ChatResponse` / `_PoolTaggedTraceWriter` into
  `arcana._chat_session`, `Session` / `RunResult` into `arcana._session`, and
  `ConversationAgent`'s turn parsing/assessment (`_turn_assessment.py`),
  trace minimization/emission (`_conversation_trace.py`), and checkpoint/resume
  logic (`_conversation_checkpoint.py`) into focused internal modules — cutting
  `runtime_core.py` by ~940 lines and `conversation.py` by ~515 lines while
  preserving 100% backward-compatible imports and stable surface guarantees.
- **README & contributor docs refresh**: removed stale references to the
  v1.0.0-deleted `runtime.team()` API in `README.md`, documented
  `collaborate()`, budget pause/resume, permissions/guardrails,
  `SubprocessBackend`, lazy skills, and the v1.3.0 CLI surface, and synchronized
  `AGENTS.md` / `CLAUDE.md` to Constitution v3.7 and v1.3.0 (including fixing
  a Key Design Pattern 1 phrasing conflict with `CONSTITUTION.md` Chapter IV).

### Fixed

- **Thinking assessment no longer overrides natural completion**
  (`runtime/conversation.py`): verification keywords in extended thinking
  (e.g. `"should check"`, `"let me confirm"`) now lower `TurnAssessment.confidence`
  without flipping `completed=False`, preventing reasoning models from looping
  until `max_turns` with no new input (pinned by
  `TestThinkingNeverOverridesCompletion`).
- **Direct-answer routing no longer silently strips capabilities or modalities**
  (`runtime/conversation.py`): `_can_use_direct_answer()` now refuses the
  direct-answer shortcut whenever multimodal `images` (`initial_user_content`),
  prior history (`initial_messages`), `input_handler` (`ask_user`), opt-in
  cognitive primitives, skills, tools, or `response_format` are present
  (pinned by `TestRoutingNeverSilentlyDowngrades`).
- **Non-idempotent `WRITE` tools no longer auto-retry on retryable errors**
  (`tool_gateway/gateway.py`): `ToolGateway._execute_with_retry` now skips
  automatic retries (`TIMEOUT`, `TRANSPORT`, `RATE_LIMIT`) for `SideEffect.WRITE`
  calls unless `call.idempotency_key` is explicitly set, eliminating
  duplicate-write risk (codified in `CONSTITUTION.md` Prohibition 4 and pinned
  by `TestWriteToolsNeverAutoRetryWithoutIdempotency`).
- **`arcana version` CLI** (`cli/main.py`) now reads `arcana.__version__`
  directly instead of potentially stale installed package metadata.
- **Checkpoint pause/resume now preserves full tool-call message history and run configuration**
  (`runtime/_conversation_checkpoint.py`, `runtime/conversation.py`, `runtime_core.py`):
  checkpoints now serialize complete `Message` objects via
  `model_dump(mode="json", exclude_none=True)`, restore via
  `Message.model_validate(...)`, preserve per-run `provider`/`model`/`system_prompt`/
  `response_format_schema` (raising `ValueError` if the saved provider is not
  registered on the resuming `Runtime`; note per-call `run(tools=...)` and
  `run(max_turns=...)` are not persisted in checkpoints), and mark exhausted
  resumed runs `FAILED` (never leaving `status == "running"`). The resume loop
  also uses async `abuild_conversation_context` (folding compression usage into
  budget) and `_add_tool_messages` for post-resume tool turns.
- **Context compression preserves atomic tool-call pairing** (`context/builder.py`,
  `gateway/providers/openai_compatible.py`): L1/L2 fidelity compression now uses
  `model_copy(update={"content": ...})` with `_cached_tokens = None` so
  `tool_calls` and `tool_call_id` are preserved, `middle`/`tail` splits never
  bisect a tool-call group, and L3 demotion or dropping always acts on an
  entire `assistant(tool_calls) + tool` group atomically. Message-history
  pairing 400s no longer permanently degrade `ProviderProfile.tool_calls`.
- **Anthropic native `tool_use` conversion and consecutive `tool_result` merging**
  (`gateway/providers/anthropic.py`): `_convert_message` now converts
  `assistant.tool_calls` into Anthropic `tool_use` blocks (omitting empty text
  blocks) and `to_anthropic_request` merges consecutive same-role messages so
  parallel tool calls and resumed runs satisfy Anthropic Messages API rules.
- **Streaming token usage & `LLM_CALL` trace emission**
  (`gateway/providers/openai_compatible.py`, `gateway/providers/anthropic.py`,
  `runtime_core.py`): `OpenAICompatibleProvider.stream()` now extracts
  `chunk.usage` even when attached to the final non-empty `choices` chunk
  (DeepSeek format, making `max_cost_usd` enforcement accurate), `Runtime` now
  wires `trace_writer` into all providers, and both `OpenAICompatibleProvider`
  and `AnthropicProvider` emit `EventType.LLM_CALL` trace events on streaming
  and non-streaming calls.
- **`SubprocessBackend` process-group cleanup & bound-method refusal**
  (`tool_gateway/execution_backend.py`): child workers run in their own process
  group (`start_new_session=True`) with non-inheritable protocol fd and
  concurrent stderr draining so background grandchildren never trigger false
  timeouts and are force-killed (`os.killpg`) on exit, timeout, cancellation,
  or `cleanup()`. Bound methods (`obj.method`) are rejected as
  `SUBPROCESS_NOT_ISOLATABLE` unless `allow_in_process_fallback=True`.
- **CLI Rich markup escaping & expanded secret redaction** (`cli/dx.py`):
  dynamic trace/skill/error text is escaped with `rich.markup.escape` (preventing
  crashes on bracketed paths like `[/etc/passwd]` and preserving literal
  `[read]`/`[write]` tags), and `redact_secrets()` now also redacts Gemini
  (`AIza...`), GLM (`<32-hex>.<secret>`), AWS (`AKIA...`), GitHub
  (`gh[pousr]_...` / `github_pat_...`), `x-api-key`, and escaped JSON secrets.
- **`SQLiteStorageBackend` lifecycle discipline** (`storage/sqlite.py`,
  `runtime_core.py`): using a closed `SQLiteStorageBackend` now raises
  `RuntimeError`, and `Runtime.close()` no longer closes caller-owned storage
  passed via `Runtime(storage=...)`.
- **Temperature default `None`, unified `providers` dict, & model capability table**
  (`contracts/llm.py`, `utils/models.py`, `runtime_core.py`, `gateway/providers/`):
  `ModelConfig.temperature` now defaults to `None` (omitted unless configured
  via `RuntimeConfig(default_temperature=...)`, `run(temperature=...)`, or
  `providers={name: {"temperature": ...}}`) so fixed-temperature models
  (`gpt-5`, `o1`/`o3`/`o4`, `kimi-for-coding`) work out of the box. Built-in
  and custom entries in `Runtime(providers={...})` now uniformly honor
  `base_url`, `model`, `temperature`, `max_retries` (SDK default `0`),
  `extra_headers`, and capability flags (`tool_calls`, `json_schema`,
  `json_mode`, `streaming`, `stream_options`). Default models updated
  (`gemini-2.5-flash`, `gpt-4.1-mini`, `kimi-k2-0711-preview`, `glm-4.5-flash`),
  backed by an extensible `ModelCapabilities` registry.
- **Streaming error mapping, SDK `max_retries=0`, & Gemini 3 `thought_signature`**
  (`gateway/providers/openai_compatible.py`, `gateway/registry.py`,
  `runtime/stream_accumulator.py`, `runtime/conversation.py`): `OpenAICompatibleProvider.stream()` now maps
  all OpenAI SDK exceptions to `ProviderError` (restoring retries and fallback
  chains on streaming calls; quota 429s advance immediately to the next fallback
  provider), `AsyncOpenAI`/`AsyncAnthropic` default to `max_retries=0`, and
  Gemini 3 `tool_calls[*].extra_content` (`thought_signature`) is preserved
  losslessly across streaming, non-streaming, the conversation loop's
  assistant tool-call message re-assembly, and checkpoints (previously
  dropped by `ConversationAgent._add_tool_messages`, so every Gemini 2.5 / 3
  tool turn failed with HTTP 400 "missing thought_signature").
- **`ToolExecutionError(retryable=True)` actually retries**
  (`sdk.py`, `tool_gateway/execution_backend.py`): `@arcana.tool` function
  tools previously collapsed every exception into `UNEXPECTED`, so the
  gateway's documented opt-in retry never fired. `ToolExecutionError` now maps
  to `TRANSPORT` (retryable) or `LOGIC` with its `error_code`, both in-process
  and across `SubprocessBackend`; other exceptions remain `UNEXPECTED` and are
  not auto-retried (documented in `docs/guide/api.md`).
- **Anthropic prompt-cache tokens counted in usage**
  (`gateway/providers/anthropic.py`): Anthropic reports cached input outside
  `input_tokens`. `TokenUsage.prompt_tokens` / `total_tokens` now include
  `cache_creation_input_tokens` + `cache_read_input_tokens` (matching OpenAI
  semantics, where cached tokens are a subset of `prompt_tokens`) on both
  non-streaming and streaming paths; streaming previously dropped the cache
  fields entirely, so budgets and cost estimates under-counted every cached
  call (observed live: 303 cache-read input tokens recorded as 0). The cache
  split remains available on the dedicated `TokenUsage` fields.
- **Structured output with tools, repeat-call feedback, & parse-failure status**
  (`gateway/providers/openai_compatible.py`, `runtime/conversation.py`,
  `runtime/_conversation_checkpoint.py`, `_session.py`): whenever user tools
  and `response_format` are both present, ALL providers (including native
  `json_schema` providers such as OpenAI and Gemini 3) now run tool turns
  unconstrained and format the final verified answer on a dedicated
  `tools=None` turn, eliminating Gemini 3/OpenAI tool-JSON deadlock loops;
  copyable dummy placeholder examples are removed; repeated identical tool calls
  (and repeated `ask_user` calls without an `input_handler`) inject a factual
  `[Runtime observation]` so the LLM can break spin loops; parse failures report
  `status="failed"` (matching `success=False`) while preserving `status="paused"`
  on budget-paused runs.
- **`side_effect="write"` confirmation entrypoint & pre-call budget check**
  (`runtime_core.py`, `sdk.py`, `tool_gateway/gateway.py`,
  `runtime/conversation.py`): added sync/async `confirmation_handler` (and
  `permission_policy`) support across `Runtime()`, `run()`, `chat()`,
  `session()`, and `arcana.run()`, and wired `BudgetTracker.can_afford()`
  pre-call input cost/token gating plus post-call `max_cost_usd` enforcement.

### Deprecated

- **V1 Policy/Reducer engine (`engine="adaptive"` and `arcana.runtime.agent.Agent`)**
  is deprecated as of v1.3.0 and scheduled for removal in **v2.0.0** (Constitution
  Chapter VI). Passing `engine="adaptive"` to `arcana.run()`, `Runtime.run()`,
  `Runtime.session()`, or `Session()`, or instantiating `Agent(...)` directly,
  now emits a `DeprecationWarning`.

  **Migration**:

  ```python
  # Old (deprecated in v1.3.0, removed in v2.0.0)
  result = await arcana.run("Solve task", engine="adaptive", api_key="sk-xxx")

  # New (V2 ConversationAgent — default since v0.5.0)
  result = await arcana.run("Solve task", engine="conversation", api_key="sk-xxx")
  # or omit engine entirely:
  result = await arcana.run("Solve task", api_key="sk-xxx")
  ```

## [1.2.0] - 2026-08-17

### Added

- `RuntimeConfig` gained optional `default_timeout_ms` / `default_max_tokens`
  fields (additive; default `None` = the `ModelConfig` defaults of 30000 ms /
  4096 tokens apply unchanged). When set, they flow into every `ModelConfig`
  the runtime resolves — `run` / `chat` / `stream` / `resume` — so
  long-thinking reasoning models no longer need per-call wrappers.
  `arcana.run()` gained matching `timeout_ms` / `max_tokens` parameters, and
  `ConversationAgent` accepts `default_timeout_ms` / `default_max_tokens`
  for the config it resolves internally when no explicit `model_config`
  is passed. When `max_tokens` is not pinned anywhere, reasoning models
  (DeepSeek reasoner/R1, OpenAI o-series, QwQ, GLM-Z1, *-thinking variants)
  now default to 16384 completion tokens instead of 4096 so their thinking
  budget is not starved (`arcana.utils.models.DEFAULT_REASONING_MAX_TOKENS`);
  provider fallback applies the same bump when the swapped-in fallback
  default model is a reasoning model.
- Lifecycle observer events `llm_request` / `llm_response` wrap every
  provider LLM call (main loop, direct-answer fast path, resume loop, and
  the context builder's internal compression call). Frozen payloads carry a
  canonical request digest (never the prompt), token usage incl.
  `cached_tokens`, latency, finish reason, and success/error.
  `ToolStartEvent` gained `arguments`; run-level `run_end` gained a typed
  `stats=` aggregate (`RunEndStats`: total turns/tokens/cost).
- Guardrail matcher scoping: `GuardrailEntry(guardrail=fn, matcher="...")`
  limits a guardrail to matching tool names (`fnmatch`-style); bare
  callables still apply to every tool. Matcher skips never loosen
  permission policy and are named in the `GUARDRAIL_DECISION` trace
  (`details.skipped_guardrails`). `Runtime.on(event, cb, matcher="...")`
  filters tool lifecycle events by the same pattern.
- Budget pause/resume: `Runtime(..., on_budget_exceeded="pause")` (with
  per-run override on `runtime.run()` / `arcana.run()`) turns budget
  exhaustion into a graceful, resumable pause — `RunResult(status="paused")`
  with the best partial answer and a forced `"budget_paused"` checkpoint.
  `Runtime.resume(run_id, additional_budget=...)` verifies the checkpoint,
  seeds limits as `used + additional`, and continues the same run.
  `RunResult` gained an additive `status` field
  (`"completed" | "paused" | "failed"`); the default `"raise"` behavior is
  unchanged.
- `arcana.Budget` gained optional `max_time_ms` / `max_iterations` fields
  (additive; default `None` = no limit), enforced by the same
  `BudgetTracker` everywhere a runtime budget is consumed — runs, chat,
  pools, subagents, and pause/resume. `max_iterations` is a pause-able
  budget constraint, distinct from `max_turns` loop structure.
- Chain/batch pause propagation: `ChainResult` gained `status`,
  `paused_step`, and `paused_run_id` — with `on_budget_exceeded="pause"` a
  budget-paused step (or parallel branch) stops the chain with prior step
  outputs preserved and the resume handle kept; recovery is a manual relay
  via `Runtime.resume`. `BatchResult` gained a `paused` count, and
  raise-mode batch failures now correctly report `status="failed"`.
  Chain budget redistribution now preserves `max_time_ms` / `max_iterations`.

### Fixed

- Provider fallback now sends the fallback provider's own `default_model`
  instead of the primary's `model_id`. Previously a fallback call carried
  the primary's model ID verbatim (e.g. `MiniMax-M3` sent to DeepSeek),
  which the fallback API rejects with a 400, so fallback chains could never
  succeed across providers with different model names. Applies to both
  `generate()` and `stream()`; when the fallback provider exposes no
  `default_model`, the original `model_id` is kept (best effort).
- The `ConversationAgent` resume loop now folds token usage into its budget
  tracker (previously a resumed run never accumulated toward budget limits).
- `ChatSession.send()` now rolls back the appended user message when the
  turn aborts (e.g. budget exhaustion), so the history no longer keeps a
  dangling unanswered user message that a retry would duplicate.
- `ChatSession.stream()` rolls back the same way on mid-stream errors,
  and also when the consumer abandons the generator early
  (`GeneratorExit` / cancellation). The stream path now emits the run-level
  `error` observer event on failure, matching `send()`.
- A budget-paused turn now emits a paired `turn_end` observer event
  (`TurnEndEvent.paused=True`, new additive field) instead of leaving an
  unpaired `turn_start`.

## [1.1.0] - 2026-07-07

### Added

- `RuntimeConfig.trace_include_turn_content` adds an explicit opt-in for
  storing raw V2 turn content in trace events. The default is `False`.
- `arcana.run(..., auto_route=...)` and `Runtime.run(..., auto_route=...)`
  now carry the routing choice all the way into the V2 conversation engine.
- `@arcana.tool` schema inference now handles more Python typing shapes,
  including common generics, `Literal`, `Enum`, and Pydantic model arguments.

### Changed

- V2 `turn` trace events minimize raw content by default. Assistant text,
  thinking, tool arguments, final answers, and provider metadata are omitted
  unless raw turn capture is explicitly enabled; traces keep length metadata
  and stable SHA-256 digests for audit correlation.
- `dev_mode=True` now enables both prompt snapshots and raw turn-content
  capture, making the privacy boundary explicit for local debugging.
- V2 direct-answer routing now requires a confidence threshold before taking
  the direct path, reducing accidental bypass of the conversation engine.

### Migration

- Production users should leave `trace_include_turn_content=False` unless
  they have a controlled retention, privacy, and legal-discovery policy for
  raw agent transcripts.
- Trace consumers that previously read raw fields from
  `turn.metadata["facts"]` or `turn.metadata["assessment"]` should handle
  minimized fields as nullable and use the accompanying digest fields when
  correlating evidence.
- To restore the old raw-turn capture behavior for a controlled run, set
  `RuntimeConfig(trace_include_turn_content=True)` or run with `dev_mode=True`.

### Removed (internal-not-stable surface)

- **`arcana.multi_agent.team.TeamOrchestrator`**, **`arcana.multi_agent.team.RoleConfig`**, and **`arcana.multi_agent.message_bus.MessageBus`** are deleted. All three encoded a framework-prescribed Planner→Executor→Critic topology via the `arcana.contracts.trace.AgentRole` enum, which Constitution Amendment 3 (v3.4, 2026-05-03) names as a Principle 8 violation under the multi-agent OS framing.

  Also removed: the orphaned `arcana.contracts.multi_agent.AgentMessage`, `CollaborationSession`, and `HandoffResult` (only consumers were the deleted classes), and the `tests/test_multi_agent.py` suite (only covered the deleted classes).

  **Migration**: use `runtime.collaborate()` and have your code drive the planner→executor→critic loop directly. Each agent gets a `pool.add(name=..., system=...)` call; turn order, handoffs, and stop conditions live in your loop, not in framework defaults. The migration recipe is in [`docs/guide/multi-agent.md`](docs/guide/multi-agent.md#migration-from-teamorchestrator-and-messagebus). For role-addressed pub/sub, replace `MessageBus` with `arcana.multi_agent.channel.Channel` (name-addressed, same primitive shape).

  **Why the deprecation cycle was zero-window**: `arcana.multi_agent.*` is in the *internal — not stable* tier per [`specs/v1.0.0-stability.md`](specs/v1.0.0-stability.md) §2 — no semver promise was broken. The deprecation `DeprecationWarning` (added earlier in the same release) and the physical removal land together; the deprecated classes were never published to PyPI in any v1.x release, so no user could have observed the warning without also seeing the removal in the same minute. Constitution Chapter VI's "minimum one minor with `DeprecationWarning`" rule applies to *stable* surface; here it would have been ceremony, not protection.

- **`MessageType.PLAN`/`RESULT`/`FEEDBACK`/`HANDOFF`/`ESCALATE`** enum members stay for now — they were tightly coupled to the deleted classes but are part of `arcana.contracts.multi_agent`, which still hosts the live `ChannelMessage`. A future cleanup may reduce the enum, but doing it in this release would touch a contract type the live `Channel` depends on. Not constitutionally interesting; left as housekeeping.

- **`arcana.contracts.trace.AgentRole`** stays. It is reachable through `TraceEvent.role` (a field on the stable `TraceEvent` name; type changes there are stable-surface breaks per `specs/v1.0.0-stability.md` §5). The enum is now documented as vestigial — `PLANNER`/`EXECUTOR`/`CRITIC` are kept only so historical trace files keep parsing — and replacement of the field with a free-form `agent_name: str` is queued for v2.0.

## [1.0.0] - 2026-05-01 — "Stable Public Surface"

The first release with a binding stability promise. From this point on, the names enumerated in [`specs/v1.0.0-stability.md`](specs/v1.0.0-stability.md) §1 follow strict semver; breaks require a major bump and a deprecation cycle (see Constitution Chapter VI and [`docs/guide/stability.md`](docs/guide/stability.md)).

The cut commit also removes the multi-agent surface that the constitution rejected. There is no behavior change for code already on `runtime.collaborate()`.

### BREAKING CHANGES

#### Removed: `Runtime.team()`, `TeamResult`, and the `mode="shared"` / `mode="session"` machinery

`Runtime.team()` was deprecated in v0.8.0 (2026-04-19) with a `DeprecationWarning` and is **physically removed** in v1.0.0 — no shim, no alias from `team` to `collaborate`. The migration recipe lives at [`docs/guide/multi-agent.md` → Migration from `runtime.team()`](docs/guide/multi-agent.md#migration-from-runtimeteam).

**What is gone**:

- `Runtime.team(goal, agents, *, max_rounds, budget, mode)` method
- `TeamResult` Pydantic model + the `arcana.TeamResult` re-export
- The `mode="shared"` and `mode="session"` parameters and their internal round-counter / fixed turn-order scheduler
- `team()`'s framework-level treatment of `[DONE]` as a hard stop signal — i.e. the `if "[done]" in agent_text.lower(): return TeamResult(...)` early-return inside `team()`. The `[DONE]` *convention* (an agent emitting `[DONE]` to mean "I am satisfied") is not removed; it remains a perfectly valid pattern in user-written critic loops, V1 agent output, and eval harnesses. What is gone is the *framework treating it as a control-flow contract* on the user's behalf

**Why physical removal, not a shim**: `team(mode="shared")` baked a framework-prescribed collaboration topology — internal round counter, fixed turn sequence, framework-owned context baton — into the runtime. Under Principle 4 (Strategy Leaps), Principle 6 (OS not Form Engine), and Principle 8 (amended in `specs/constitution-amendment-2-collaboration-means.md`), that shape is not something the framework may prescribe. A shim would either keep the violation reachable behind a thin wrapper or silently change behavior. See `specs/v1.0.0-removals.md` for the full argument.

**Migration**:

```python
# Old (removed in v1.0.0)
result = await runtime.team(
    "Write a blog post about X",
    agents=[
        AgentConfig(name="researcher", prompt="..."),
        AgentConfig(name="writer", prompt="..."),
    ],
    mode="shared",
)

# New
async with runtime.collaborate() as pool:
    researcher = pool.add("researcher", system="...")
    writer = pool.add("writer", system="...")

    findings = await researcher.send("Research X")
    post = await writer.send(f"Write a post using:\n{findings.content}")
```

`AgentConfig` is **kept** on the public surface as a serializable agent description struct (name, prompt, optional model/provider override). It is no longer team-bound — expand it into `pool.add(...)` keyword arguments when collaborating.

### Added — Stability commitments

- Constitution v3.3 Chapter VI (Stability Commitments) — the v1.0.0+ semver and deprecation rules are now binding constitutional commitments alongside the Four Prohibitions and Nine Principles.
- `CONTRIBUTING.md` Stability & Versioning section — the rules a PR author needs (deprecation cycle, removals tracker, CHANGELOG migration entry) at the contributor entry point.

### Notes for maintainers

- `tests/test_stability_surface.py` (14 cases) is the CI guard for the public surface. It still passes after this release. Any future change to a stable name must update this test in lockstep.
- Pending removals for the next major bump are tracked in `specs/vX.0.0-removals.md` (no entries yet).

## [0.10.0] - 2026-04-27 — "Pre-v1.0.0 Stability"

All items in this release are non-breaking and trace back to `specs/v1.0.0-stability.md`. They round out the public surface and migration scaffolding ahead of v1.0.0. No deprecations.

### Added — `ChatSession.seed_history()` (§3.1)

`ChatSession.seed_history(messages)` injects prior conversation
messages into a session at cold start — restoring a chatbot from
external storage without forcing user code through the private
`session._messages` attribute. Replaces the constitutional smell that
the existing `ChatSession.history` is read-only (dict copy) and there
was no public mutator: users were *required* to break encapsulation
to do something every chatbot needs.

- Accepts `Message` instances (canonical) or
  `{"role": str, "content": str}` dicts (convenience). Validates roles
  against `MessageRole`; rejects empty content and unknown types.
- System-role entries in the seed are **skipped** — the session's
  system prompt is owned by the constructor (`system_prompt=...`).
- Does not increment `turn_count` (those count turns *this* session
  executed; seed is pre-existing history).
- Calling twice extends — idempotency is the user's discipline.
- Allowed before *or* after `send()` — but the user owns the timing
  call; mid-stream seeding may collide with active compression state.
- Emits the new **`EventType.HISTORY_SEEDED`** trace event with
  `seed_count`, `role_counts`, `skipped_system`, `content_digest`
  (16-char canonical hash), and `message_count_after`. Auditability
  (Principle 5) is restored — the seed is not invisible.

### Added — `EventType.HISTORY_SEEDED`

New `arcana.contracts.trace.EventType` member for session-lifecycle
audit. Backward compatible: existing event consumers ignore unknown
event types.

### Added — `arcana.Message` / `arcana.MessageRole` top-level (§3.2)

`Message` and `MessageRole` are now re-exported at the top of the
`arcana` package, alongside `Runtime`, `Budget`, `ChatSession`, etc.
The canonical definitions stay in `arcana.contracts.llm`. The
top-level form is the **preferred** user import:

```python
# Preferred:
import arcana
msg = arcana.Message(role=arcana.MessageRole.USER, content="hi")

# Also supported (canonical):
from arcana.contracts.llm import Message, MessageRole

# Discouraged (works in CPython today, no stability promise):
from arcana.runtime.conversation import Message  # internal import
```

### Cleanup — `arcana.runtime.conversation.__all__` (§3.2)

`arcana.runtime.conversation` now declares `__all__ = ["ConversationAgent"]`.
The module's docstring explicitly notes that `Message` / `MessageRole`
are imported there for internal use only and are not part of its
public surface. Explicit imports (`from arcana.runtime.conversation
import Message`) still work for backward compatibility but are no
longer advertised; `from arcana.runtime.conversation import *` will
now only yield `ConversationAgent`.

### Added — `docs/guide/stability.md` (§3.3)

User-facing distillation of `specs/v1.0.0-stability.md` §1–2. Tells
users which Arcana imports are stability-promised and which are not,
includes the asymmetric cases (e.g. `arcana.contracts.*` is stable
under a sub-package; `arcana.runtime.conversation.Message` is *not*
stable even though it works today), summarises the post-v1.0.0
versioning rules, and explains the deprecation policy.

External feedback (Roboot, 2026-04) flagged that "what is stable" was
only knowable by reading source. This guide closes that loop. Linked
in `mkdocs.yml` nav under Guide → API Stability.

### Fixed — `arcana.__version__` drift

`arcana.__version__` was last updated at v0.3.1 and silently drifted
through six releases while `pyproject.toml` was correctly bumped each
time. `import arcana; print(arcana.__version__)` now returns the
current version.

### Fixed — `ChatSession.turn_count` / `max_history` were docs-only

`docs/guide/stability.md` and the `ChatSession.seed_history` docstring
both referenced `session.turn_count` and `session.max_history` as
public surface, but neither was a real attribute — only the private
`_turn_count` / `_max_history` existed. Discovered during a §3.3
post-merge audit (any new feature should round-trip its own docs).
Added both as read-only properties wrapping the existing internal
state. Additive, no user could have been affected.

### Added — Provider tool-calling hints (§3.5a + §3.5b)

A user-controlled slot for "extra prompt scaffolding when this provider
is invoked with tools bound". Implements the constitutional middle
path between "framework auto-rewrites prompts per provider"
(violation: Principle 4 — framework deciding how to talk to the LLM)
and "users re-discover the same workarounds across every project"
(the original feedback's pain).

Decomposed into infrastructure (3.5a, code) and content (3.5b, docs):

#### 3.5a — `RuntimeConfig.tool_calling_hint{,s}` slot

- `RuntimeConfig.tool_calling_hint: str | None = None` — global default
- `RuntimeConfig.tool_calling_hints: dict[str, str] = {}` — per-provider
  override
- Resolution at request time: per-provider value wins over global. If
  neither resolves, no hint is injected.
- The hint is rendered as an **additional** system message, inserted
  after the user's authored system prompt(s) and before user/assistant
  turns. The user's original `system_prompt` is never mutated.
- Only rendered when `active_tools` is non-empty for the request — if
  the LLM is invoked without tools, the hint is a no-op.
- Fully captured in `PromptSnapshot` when trace snapshots are enabled
  (Principle 5: auditable). No new event type added — existing snapshot
  machinery covers it.
- Plumbed from `RuntimeConfig` through `Runtime` / `ChatSession` to
  `ConversationAgent` at all three construction sites
  (run / chat / chain).
- Default empty: zero behaviour change for existing users.

#### 3.5b — `docs/guide/providers.md` "Tool-Calling Hints" section

Per-provider observed quirks plus suggested hint text users can copy
into their `tool_calling_hints`. Updated as docs (not code), so
recommendation changes never become silent runtime behaviour changes.
Explicitly notes that GLM-4-flash benefits from a hint (the original
Roboot feedback case); OpenAI / Anthropic / DeepSeek / Gemini / Kimi
generally do not need one.

#### Constitutional rationale

- Principle 4 (Strategy Leaps): framework provides plumbing (the slot
  + the rendering rule); user owns content. No framework opinion on
  prompt strategy ships in code.
- Principle 5 (Auditability): the injection is visible in
  `PromptSnapshot` — fully traceable.
- Principle 6 (OS not Form Engine): a typed slot for an additional
  system block is OS-shaped, not Form-shaped (no prescribed
  reasoning loop, no compulsory hint).
- Prohibition 1 (No Premature Structuring): default-empty means no
  behaviour change for anyone who doesn't opt in. The slot was added
  in response to a real, observed need (Roboot integration, 2026-04),
  not a speculative one.
- The framework explicitly ships **no per-provider defaults** —
  default values would themselves be a position on prompt strategy
  and would drift silently across versions.

16 new tests in `tests/test_tool_calling_hint.py` cover: no-op cases
(no tools / no hint / wrong provider / empty string), injection
(global / per-provider / both / cross-provider fallback), insertion
order (after leading system blocks / at start when no leading system /
original prompt unchanged), the "no framework default" invariant
across six providers, and the `RuntimeConfig` plumbing path.

### Added — `tests/test_stability_surface.py` (CI guard)

The same import-everything audit that caught `DiagnosticBrief` /
`ContextBudget` and `ChatSession.turn_count` is now a pytest module
with 14 parametrized cases. Every name listed in
`docs/guide/stability.md` round-trips through `hasattr` /
`importlib.import_module`. Includes:

- Top-level `arcana.*` (Runtime / Budget / Message / etc.)
- `arcana.__version__` is set and looks current
- `Runtime` methods (run / chat / chain / collaborate / ...)
- `ChatSession` public surface — **two-directional**: documented
  names must exist AND every public attribute must be documented
  (catches accidental public exposure of internals)
- Each `arcana.contracts.*` module's claimed name set
- §3.2 invariant: `arcana.runtime.conversation.__all__` excludes
  `Message` / `MessageRole`

If anyone removes a stable name or adds public surface without
updating the docs, the test fails before the PR can land.

### Added — PR template "Public Surface Impact" section (§3.4)

Every PR now answers: does it touch a name on the stability list, and
if so is the change additive or breaking? Breaking changes require a
`Migration` section in the CHANGELOG entry per the v0.9.0 precedent.
Non-breaking additive changes are tagged "minor bump candidate" so
the release roll-up captures them. Encodes the practice that started
with v0.9.0's `ToolErrorCategory` migration recipe; no longer relies
on the contributor remembering.
## [0.9.0] - 2026-04-26 — "The Tool Boundary Release"

Two changes that together turn Prohibition 4 (No Mechanical Retry) and
Principle 6 (Runtime is an OS, not a Form Engine) from advisory into
runtime-enforced. The tool error contract no longer lets tools
self-report "is_retryable=True"; the gateway no longer schedules write
tools concurrently.

Both are breaking on user code that imported the old `ErrorType` enum or
read `ToolError.error_type`. Migration recipe is at the bottom of this
section.

### Changed — Tool error contract (BREAKING)
- **`arcana.contracts.tool.ErrorType` → `ToolErrorCategory`** — renamed
  and re-purposed. The old binary `RETRYABLE` / `NON_RETRYABLE` /
  `REQUIRES_HUMAN` axis conflated retry policy with error semantics;
  tools self-reported retry-eligibility and the gateway trusted them.
  The new categories are structural — `TRANSPORT`, `TIMEOUT`,
  `RATE_LIMIT` (the three retry-eligible) plus `VALIDATION`,
  `PERMISSION`, `LOGIC`, `CONFIRMATION_REQUIRED`, `UNEXPECTED`. Retry
  eligibility lives in a single frozenset in `arcana.contracts.tool`,
  not in tool code.
- **`ToolError.error_type` → `ToolError.category`** — field rename.
  `is_retryable` becomes a derived property keyed on the retry-eligible
  frozenset; tools cannot opt themselves into retry.
- **`ToolSpec.max_retries` default `3` → `2`** — one retry buys
  forgiveness for flap; more starts to mask real problems. Pass
  `max_retries=3` explicitly if you depended on the old default.

### Changed — Tool execution dispatch
- **`ToolGateway.call_many_concurrent` now batches by `SideEffect`** —
  read-side tools (`SideEffect.READ` / `SideEffect.PURE`) run
  concurrently as before. Write-side tools (`SideEffect.WRITE` /
  `SideEffect.NETWORK_WRITE`) serialize. The runtime owns dispatch
  semantics at the gateway boundary instead of asking tool authors not
  to race each other.

### Added — Constitutional invariant tests
- **`tests/test_constitutional_invariants.py`** — 13 tests covering the
  side-effect dispatch contract, `ask_user` non-blocking, cognitive-
  primitive opt-in, structured-output / tool coexistence, and the
  No-Mechanical-Retry contract. These are runtime-level enforcement of
  the Prohibition list; if any of them fail, the runtime is no longer
  constitutional.

### Added — Strict typing gate
- **`mypy --strict src/` is now a CI gate** — full strict mode passes.
  Run `uv run mypy src/` locally; CI blocks PRs that introduce `Any`
  leakage or untyped surfaces.

### Docs
- `docs/architecture.md` rewritten for V2 `ConversationAgent`. The V1-
  centric narrative is archived under `docs/legacy/`.
- `CONSTITUTION.md` v3.2 — corrects principle count (8 → 9 after v3.0
  added Principle 9) and tightens cognitive-primitive scope language.
- `.github/pull_request_template.md` — per-PR constitutional checklist.
- `docs/guide/api-tiers.md` — overview of the run / chat / chain /
  collaborate / batch tier.

### Migration
- `from arcana.contracts.tool import ErrorType` →
  `from arcana.contracts.tool import ToolErrorCategory`
- `tool_error.error_type` → `tool_error.category`
- `ToolError(error_type=ErrorType.RETRYABLE)` → pick a real category,
  most likely `ToolErrorCategory.TRANSPORT` or `ToolErrorCategory.TIMEOUT`.
- If you relied on `ToolSpec.max_retries=3` default, pass it explicitly.

## [0.8.2] - 2026-04-25 — "Bounded caches for long-running runtimes"

Two memory leaks for long-running runtimes. v0.8.1 caught the first
class of leak in `Channel`; v0.8.2 closes the same shape in `MessageBus`
and a separate leak in `ToolGateway`'s idempotency cache.

### Bounded `MessageBus` history + queue drain

`TeamOrchestrator` owns a single `MessageBus` instance that is reused
across every `run()` call. The orchestrator never calls `subscribe()`,
so published messages accumulated in per-role `asyncio.Queue`s forever
on top of the unbounded history. v0.8.2 bounds the history and drains
the queues at the end of every run. `HandoffResult.messages` is already
a detached `list(...)` copy taken before `reset()` fires, so callers
that retain the result see exactly what they saw before.

- **`MessageBus(history_limit=N)`** mirrors `Channel(history_limit=N)`.
  `None` (default) keeps unbounded history — matches pre-v0.8.2
  behaviour. `int >= 0` retains at most `N` past messages per session;
  `0` disables history retention entirely. Negative values raise
  `ValueError`. Implemented as a per-session
  `collections.deque(maxlen=...)`; `history()` still returns a plain
  `list` copy.
- **`MessageBus.reset()`** clears all history and drains every per-role
  queue via non-blocking `get_nowait()`. Required for owners that reuse
  a single bus across independent runs (e.g. `TeamOrchestrator`).
- **`TeamOrchestrator.run()` now calls `self._bus.reset()` in
  `finally`** — bus state no longer accumulates across runs.
- **`TeamOrchestrator(history_limit=N)`** — keyword-only; forwarded to
  the owned `MessageBus`.

Per-agent delivery queues in `arcana.multi_agent.channel` are
intentionally not bounded here — they are driven by the consumer's
`receive()` calls and an agent registered but never drained is a
consumer bug, not a retention bug.

### Bounded `ToolGateway` idempotency cache

`ToolGateway._idempotency_cache` grew unboundedly for the lifetime of
the owning `Runtime` and was never cleared on teardown. Any long-running
service that reuses a `Runtime` across `run()` calls with
`idempotency_key` (retries, dedupe, streaming pipelines) leaked memory
proportional to unique-key-count × `ToolResult.output` size — and
`ToolResult.output` is exactly the place large payloads land: stdout,
HTTP bodies, file contents.

- **`ToolGateway(idempotency_cache_limit=N)`** — keyword-only, defaults
  to `1024`. `None` keeps unbounded retention (the explicit opt-in for
  callers that need it). `int >= 0` caps at that size via LRU eviction;
  cache hits refresh MRU via `move_to_end`. `0` disables dedup entirely.
  Negative values raise `ValueError`. Backed by
  `collections.OrderedDict`.
- **`ToolGateway.close()` now clears `_idempotency_cache`** after
  `backend.cleanup()`, releasing all retained `ToolResult` references on
  `Runtime` teardown.

The `1024` default is the behaviour change: a caller with more than
1024 *live* keys will see LRU eviction where previously it saw unbounded
retention. Pass `idempotency_cache_limit=None` to restore the old
behaviour — but note that was always a leak in long-running processes.

## [0.8.1] - 2026-04-22 — "Trace You Can Actually Debug With"

Principle 5 (auditability) has always been Arcana's load-bearing promise.
v0.8.1 turns the trace from a dump of events into a first-class debugging
surface: one command per question, causal links between events, and a
single dev-mode switch that makes every turn fully replayable offline.

Also includes a previously-staged memory-leak fix for long-running pools
(bounded channel history).

### Added — Trace debugging

- **`arcana trace explain <run_id> --turn N`** — single-turn full story.
  One screen that joins *what went in* (curated messages, prompt
  snapshot, context decision, pinned items) with *what the LLM said*
  (thinking, assistant text, tool calls) and *what the runtime did with
  it* (tool results, `TurnAssessment`, error events). This is the
  "why did this turn do that?" command. `--json` for machine-readable
  output. Degrades gracefully when prompt snapshots are disabled.
- **`arcana trace flow <run_id>`** — ASCII DAG of the run.
  `Turn 1 → [tool_a ✓, tool_b ✗] → Turn 2 (completed)`. Follows
  `TraceEvent.parent_step_id` links to stitch the causal chain. Compact
  enough to eyeball in most terminals; `--json` for tooling.
- **`arcana trace show --errors --explain`** — the error triage shortcut.
  Lists error events as before, then auto-unfolds `trace explain` for
  the turn each error belongs to. Deduplicates turns that fired multiple
  errors.
- **`RuntimeConfig.dev_mode: bool = False`** — single switch that implies
  `trace_include_prompt_snapshots=True`. The idea: `dev_mode=True` in
  development gives you everything `explain` needs offline, without
  forcing ops-facing users to opt into PII-bearing snapshots. Explicit
  per-flag overrides still take precedence when already True.

### Added — Trace schema (backward compatible)
- **`TraceEvent.parent_step_id: str | None = None`** — causal link. For
  a single LLM turn, `CONTEXT_DECISION` / `PROMPT_SNAPSHOT` /
  `COGNITIVE_PRIMITIVE` / `TOOL_CALL` events all share the turn's
  `step_id` as their `parent_step_id`; the `TURN` event's
  `parent_step_id` points back to the previous turn (the spine). Legacy
  trace files (written before this release) parse unchanged — the field
  is optional and defaults to `None`.
- **`ToolCall.parent_step_id: str | None`** — threads the turn's
  `step_id` through to the `ToolGateway` so `TOOL_CALL` events can
  record it.
- **`TraceReader.collect_turn(run_id, turn)`** — bundles every event
  attached to one turn (turn event, context decision, prompt snapshot,
  tool calls, cognitive primitives, errors) via the parent link. The
  primitive behind `trace explain`; usable directly from Python.

### Added — Bounded channel history (memory leak fix)

Long-running `AgentPool`s retained every `Channel` message forever, which
turned the pool into a slow memory leak for daemon-style usage. v0.8.1
adds an opt-in bound.

- **`Channel(history_limit=N)`** in `arcana.multi_agent.channel`. ``None``
  (default) keeps unbounded history — pre-v0.8.1 behaviour. ``int >= 0``
  retains at most ``N`` past messages; ``0`` disables history retention
  entirely. Negative values raise ``ValueError``. Implemented as a
  ``collections.deque(maxlen=...)`` — ``Channel.history`` still returns a
  plain ``list`` copy, so readers are unaffected.
- **`AgentPool(channel_history_limit=N)`** and
  **`runtime.collaborate(channel_history_limit=N)`** — plumb the new knob
  through so users can set it at the entry point they actually use.

**Scope — what is *not* bounded:**
- Per-agent delivery queues (``asyncio.Queue`` per registered agent) are
  driven by the consumer's ``receive()`` calls. An agent that is
  registered but never receives will still grow its queue; that is a
  consumer problem, not a history-retention problem, and stays the
  user's responsibility.
- ``SharedContext`` is a user-written key-value store; its size is the
  user's to bound.

### Governance
- **Constitution v3.0 → v3.1** (2026-04-21) — Amend Principle 8: "can see
  what others have said" → "is given the means to see what others have
  said"; expand agents' role to include addressing and reading decisions.
  Clarifies that the framework's multi-agent obligation is to provide
  communication infrastructure, not to guarantee message reception.
  Resolves the v0.8.0 constitutional audit's only open finding; v0.8.0's
  `AgentPool` channel-plus-shared design is now the canonical
  implementation of Principle 8, not a compromise against it. No code
  change. See `specs/constitution-amendment-2-collaboration-means.md`.
- **v1.0.0 removals tracking** — `specs/v1.0.0-removals.md` records the
  policy (physical removal, no compatibility shims by default) and the
  first scheduled entry: `Runtime.team()` + `TeamSession` + `TeamMode`
  machinery. Rationale is tied to the amended Principle 8 — `team(mode=
  "shared")`'s rounds counter and fixed turn order are the exact topology
  the amendment rules out, so a shim would keep the violation alive.

## [0.8.0] - 2026-04-19 — "The Collaborative Cognition Release"

Multi-agent pools where each member is an independent cognitive instance.
Extends v0.7.0 primitives to pool settings without adding orchestration —
Principle 8 still holds, there is no graph DSL, no turn scheduler, no role
hierarchy. See the user guide at `docs/guide/multi-agent.md` and the spec
at `specs/v0.8.0-collaborative-cognition.md`.

### Added — Multi-agent infrastructure
- **`runtime.collaborate(budget?, cognitive_primitives?)`** — returns an
  `AgentPool`. Sync factory; the pool itself is an async context manager
  (`async with runtime.collaborate() as pool`). No `await` on the factory.
- **`AgentPool.add(name, *, system?, tools?, provider?, model?,
  max_history?, cognitive_primitives?)`** — registers a named
  `ChatSession` that shares the pool's `BudgetTracker`, `Channel`, and
  `SharedContext` but keeps its own prompt, tools, history, and
  cognitive state.
- **`AgentPool.channel`** — name-addressed `Channel` with point-to-point
  and broadcast delivery.
- **`AgentPool.shared`** — thread-safe `SharedContext` key-value store.
- **`AgentPool.agents`** — read-only snapshot of registered sessions.
- **`AgentPool` is an async context manager** — `__aexit__` releases
  sessions, drains the channel, and clears shared state. No orchestration
  actions (no auto-summaries, no strategy decisions).

### Added — Per-agent cognitive primitives
- **Per-agent `cognitive_primitives` override** on both
  `runtime.collaborate(...)` (pool default) and `pool.add(...)`
  (per-agent override). Resolution: per-agent explicit → pool default →
  `RuntimeConfig.cognitive_primitives`. Explicit `[]` opts an agent out
  even when a higher level opts in.
- **Isolated state per pool member** — each agent owns its own
  `CognitiveHandler`, `PinState`, and recall log. Pins made by agent A
  are never visible to agent B. `pin_budget_fraction` is evaluated
  against each agent's own context window.
- **Tool-name / primitive collision raises `ValueError`** at
  `pool.add(...)` time — a user tool named `recall`, `pin`, or `unpin`
  that collides with an active cognitive primitive is rejected instead
  of silently shadowed (Principle 5).

### Added — Pool-aware trace + CLI
- **`metadata["source_agent"]`** — every `TraceEvent` emitted during a
  pool run carries the originating agent's name in the existing
  `metadata` dict. The `TraceEvent` schema itself is unchanged, so
  v0.6.0/v0.7.0 trace consumers keep working.
- **`arcana trace pool-replay <run_id>`** — summary table listing each
  pool agent, their event count, and replayable turn list.
- **`arcana trace pool-replay <run_id> --agent <name> --turn <N>`** —
  per-agent prompt-composition replay scoped to one pool member.
- **`arcana trace show <run_id> --agent <name>`** and
  **`arcana trace replay <run_id> --agent <name> --turn N`** — agent
  scoping on the existing subcommands.
- **`arcana trace show`** annotates each event line with its
  `[source_agent]` tag when present; makes interleaved pool traces
  readable at a glance.

### Added — Contracts
- New `arcana.contracts.multi_agent.ChannelMessage` — immutable
  (`model_config = ConfigDict(frozen=True)`) so the single instance
  `Channel.send` fans out to all recipients cannot be mutated in place
  by one receiver at the others' expense. Use `model_copy(update=...)`
  to derive a modified message.
- `MessageType.CHAT` — added for default `ChannelMessage` classification.

### Changed — Deprecations
- **`runtime.team()` is deprecated** (emits `DeprecationWarning`). Use
  `runtime.collaborate()` instead. See the migration recipe at the bottom
  of `docs/guide/multi-agent.md`. Scheduled for removal in v1.0.0.

### Fixed — Pre-release bug fixes (from uncommitted v0.7.x pool work)
- **Bug: `Runtime.collaborate()` was `async def`** — the documented
  `async with runtime.collaborate() as pool` pattern failed with
  `TypeError: 'coroutine' object does not support the asynchronous
  context manager protocol`. Now a sync factory returning an
  `AgentPool` whose own `__aenter__/__aexit__` handle the context
  manager protocol (matches `runtime.chat()`).
- **Bug: `Channel.send` broadcast shared one mutable `ChannelMessage`**
  across all recipients plus `history`, so a mutation by any receiver
  bled across the others. `ChannelMessage` is now frozen; the shared
  instance is safe to fan out. Regression tests cover both bugs.

### Constitutional guard (explicitly NOT done)
- No graph DSL, no `StateGraph`-equivalent for multi-agent flows.
- No turn scheduler. Who talks when is user code (`async for` / `if` /
  `await`).
- No role hierarchy. Roles live in system prompts, not framework types.
- No auto stop conditions. Stop when user code decides to stop.
- No cross-agent cognitive inheritance. Pool agent A's pins never
  populate agent B's state; explicit `pool.shared.set(...)` remains the
  only intentional hand-off.

## [0.7.0] - 2026-04-18 — "The Cognitive Primitives Release"

Runtime services for the LLM's own reasoning state. The LLM can now invoke
two intercepted tools — `recall` and `pin` (with companion `unpin`) — to
work around the lossiness of working-set compression. See the user guide at
`docs/guide/cognitive-primitives.md` and Principle 9 in `CONSTITUTION.md`.

### Added — Cognitive primitives
- **`recall(turn, include?)`** — retrieve an earlier turn's messages at
  full fidelity, bypassing any working-set compression. Supports
  `include="all"` (default) / `"assistant_only"` / `"tool_calls"` filters.
  Delegates to the live conversation log, falls back to the trace reader.
  Out-of-range / invalid turns return structured `RecallResult` with
  `found=False` and an actionable `note` — never exceptions (Principle 5).
- **`pin(content, label?, until_turn?)`** — protect specific content from
  compression in future working sets. Returns a `pin_id` the LLM uses with
  `unpin`. Idempotent by SHA-256 of content (duplicate pin returns the
  existing id). Budget-capped at
  `RuntimeConfig.pin_budget_fraction * total_window` (default 50%) —
  over-cap requests are rejected with a structured diagnosis that includes
  current usage, requested size, cap, and a remediation suggestion. The
  framework never auto-unpins or truncates existing pins.
- **`unpin(pin_id)`** — remove an earlier pin; always returns a structured
  result whether or not the id existed.
- **Pinned blocks render inside the Working layer** as independent
  `ContextBlock(pinned=True)` entries, excluded from
  `_compress_with_relevance` / `_aggressive_truncate`, and surfaced in
  `ContextDecision.decisions` with `outcome="kept"` and `reason="pinned"`.
  Principle 2's four-layer structure (Identity/Task/Working/External) is
  unchanged — no new layer.
- **`RuntimeConfig.cognitive_primitives: list[str] = []`** and
  **`RuntimeConfig.pin_budget_fraction: float = 0.5`** — opt-in per
  runtime; empty default means no behavioural change.
- **`EventType.COGNITIVE_PRIMITIVE`** — every primitive invocation emits
  a trace event with `{primitive, args, result}` metadata.

### Added — Contracts
- New module `arcana.contracts.cognitive` — `RecallRequest/Result`,
  `PinRequest/Result`, `UnpinRequest/Result`, `PinEntry`, `PinState`.
- `ContextBlock.pinned: bool = False` — per-block flag.

### Added — Runtime
- `arcana.runtime.cognitive.CognitiveHandler` — session-local handler
  that owns `PinState` and services interception, wired into
  `ConversationAgent._execute_tools` via the same mechanism as `ask_user`.
- `WorkingSetBuilder.set_pin_state(pin_state)` — attaches the session's
  pin state so active pins are rendered as independent messages in every
  working set build.

### Added — CLI
- `arcana trace show <run_id> --cognitive` — filter to
  `COGNITIVE_PRIMITIVE` events with human-readable formatting per primitive.
- `arcana trace show <run_id> --context` — pinned entries are now flagged
  with a `[PIN]` prefix in the per-message decisions view.
- `arcana trace replay <run_id> --turn N` — appends an *Active pins at
  turn N* section reconstructed from the run's cognitive events.

### Added — Documentation
- New user guide: `docs/guide/cognitive-primitives.md`.
- `CONSTITUTION.md` v3.0 — Principle 9 (Cognitive Primitives as Services)
  and two Chapter IV entries.

### Constitutional guard (explicitly NOT done)
- Framework does not call a primitive on the LLM's behalf; every
  invocation is an explicit LLM tool call with a `tool_call_id` and trace
  record.
- No system-prompt hints such as *"consider using recall here"*.
- No auto-unpin, no pin truncation, no eviction on budget pressure — the
  LLM decides how to free budget when rejected.
- Default-off: empty `cognitive_primitives` list means zero behavioural
  change over v0.6.0.

### Stats
- 1368 tests passing (+31 new): `test_cognitive_recall.py` (11) +
  `test_cognitive_pin.py` (19) + `test_context_decision_evidence.py` (+1
  pinned-block case).

## [0.6.0] - 2026-04-17 — "The Explainability Release"

### Added — Context Explainability
- **`MessageDecision` contract**: Structured per-message evidence for every context composition. Records index / role / outcome (kept / compressed / dropped / summarized) / fidelity level (L0–L3) / relevance score / token counts before/after / reason. One entry per input message.
- **`ContextDecision.decisions`**: Authoritative list of `MessageDecision` replacing the free-text-only explanation. Covers all 5 strategy paths (passthrough, tail_preserve head/tail/middle, aggressive_truncate, LLM summarize, no-summary-budget).
- **Stale tool result pruning visibility**: `_prune_stale_tool_results` now returns `pruning_info` mapping pruned indices to original token counts. Phase 0 pruning is visible in `decisions` with `reason="stale_tool_result"` (or merged with the downstream strategy reason).
- **`CONTEXT_DECISION` trace event**: metadata now carries the full `ContextDecision.model_dump()` and `ContextReport.model_dump()` — consumers can losslessly reconstruct either.

### Added — Prompt Snapshots & Replay
- **`PromptSnapshot` contract**: Captures the exact `LLMRequest` (messages, tools, model, response_format, budget snapshot) sent to the provider for a single turn.
- **`EventType.PROMPT_SNAPSHOT`**: Emitted before each `gateway.generate()` / `gateway.stream()` when opted in.
- **`RuntimeConfig.trace_include_prompt_snapshots: bool = False`**: Opt-in flag. Default off to avoid PII/secret leakage and trace bloat.
- **`TraceReader.list_turns(run_id)`**: Enumerate turn numbers that have replay evidence.
- **`TraceReader.replay_prompt(run_id, turn)`**: Reconstruct `PromptReplay` for a single turn (prompt snapshot + context decision + context report + budget snapshot).
- **`arcana trace replay <run_id> --turn N`**: CLI subcommand for human-readable or JSON replay output. Supports `--prompt-only` / `--decision-only` / `--json` modes.

### Constitutional guard (explicitly NOT done)
- Framework does not inject `MessageDecision` or relevance scores into the LLM prompt itself (would violate Prohibition 1 / P4)
- No automatic recovery, retry, or tool expansion based on decisions (decisions are retrospective evidence, not an input channel)
- Existing strategy selection / compression thresholds / fidelity logic unchanged (pure transparency layer)
- Prompt snapshots default off (anti context/trace hoarding, anti PII leakage)

### Stats
- 1337 tests passing (+13 new): `test_context_decision_evidence.py` (5) + `test_trace_replay.py` (8)

## [0.5.0] - 2026-04-12 — "The Resilience Release"

> Note: v0.5.0 was authored in CHANGELOG and shipped as part of the v0.6.0 release cycle but never received its own git tag. The 2026-04-12 date is the commit date of `feat: v0.5.0 resilience improvements` (e208799). Entries below describe what landed under the v0.5.0 banner.

### Added — Runtime OS Reliability
- **Phase 0 tool result pruning**: zero-cost compression stage before strategy-level compression. Old tool results (outside `tool_result_staleness_turns * 3` recent messages) replaced with summary placeholders. Error/failure results never pruned.
- **Iteration budget sharing**: `BudgetTracker.max_iterations` / `iterations_used`; `Budget.max_iterations` propagates to shared tracker; team agents share a global iteration cap.
- **MCP dynamic tool discovery**: `MCPConnection` listens for `notifications/tools/list_changed`; `MCPToolProvider` refreshes the registry on change.

### Constitutional review decisions (from specs/v050-upgrade.md)
- **Rejected**: Parallel tool conflict detection — tool authors should self-protect (over-engineering, framework overreach)
- **Rejected**: Diagnosis → recovery loop — framework crossing into LLM strategy territory (violates Principle 6 boundary)
- **Rejected**: ChatSession persistence — application-layer concern, not Runtime OS

## [0.4.0] - 2026-04-11

### Added — Execution Isolation Architecture
- **`ExecutionBackend` protocol**: Pluggable abstraction for WHERE tools execute. Decouples tool logic from execution environment. Ships with `InProcessBackend` (default, zero overhead). Framework extension point for subprocess/container/remote backends
- **`ExecutionChannel` protocol**: Pluggable abstraction for HOW the agent loop communicates with tool execution. Enables future physical separation of Brain (reasoning) and Hands (tool execution). Ships with `LocalChannel` (wraps ToolGateway, zero overhead)
- **`ToolGateway.close()`**: Lifecycle method that invokes `backend.cleanup()`, ensuring non-default backends (socket, container, etc.) release resources properly
- **`Runtime.close()` chains to `ToolGateway.close()`**: Full resource cleanup cascade from Runtime → ToolGateway → ExecutionBackend
- **`ConversationAgent` channel routing**: `_execute_tools()` prefers `ExecutionChannel` when provided, falls back to `ToolGateway` otherwise. `ask_user` always bypasses the channel

### Stats
- All 1227 tests passing, 0 failures (+25 new tests)

## [0.3.3] - 2026-04-06

### Fixed — Provider Compatibility
- **Intent router bypasses structured output**: When `response_format` is set, the intent router no longer short-circuits to `direct_answer` (which didn't pass the format to the LLM). Structured output now always goes through the full ConversationAgent loop
- **Intent router ignores available tools**: `classify()` now receives `available_tools` from the tool registry, so "What is X? Use the calc tool" correctly routes to the agent loop instead of direct_answer
- **Structured output code fence stripping**: Providers that return JSON wrapped in markdown code fences (` ```json ... ``` `) are now auto-stripped before parsing. Fixes GLM and MiniMax structured output
- **Structured output schema prompt strengthened**: `json_object` fallback mode now includes exact field names, a concrete example, and "do not rename or omit" instruction. Fixes Kimi/GLM/MiniMax returning wrong field names
- **MiniMax auto-degraded to prompt-based tools**: MiniMax rejects native `tool_calls` with 400; `ProviderProfile` auto-degrades on first failure, subsequent calls use prompt-based fallback seamlessly

### Verified Providers
Real API verification for all accessible providers:
- **DeepSeek**: direct answer ✓, tool calling ✓, structured output ✓
- **OpenAI**: direct answer ✓, tool calling ✓, structured output ✓
- **Anthropic**: direct answer ✓, structured output ✓ (previously verified)
- **Kimi (Moonshot)**: direct answer ✓, tool calling ✓, structured output ✓ ← NEW
- **GLM (Zhipu)**: direct answer ✓, tool calling ✓, structured output ✓ ← NEW
- **MiniMax**: direct answer ✓, tool calling ✓ (auto-degraded), structured output ✓ ← NEW
- Gemini: blocked by region restriction (API key valid)
- Ollama: not tested (requires local deployment)

### Stats
- All 1202 tests passing, 0 failures (+18 new tests)

## [0.3.2] - 2026-04-06

### Changed — Architecture
- **ChatSession delegates to ConversationAgent**: `ChatSession.send()` now runs the full `ConversationAgent` turn loop internally, gaining all V2 features automatically (ask_user, lazy tools, diagnostics, fidelity compression, thinking assessment, streaming events). Removes ~300 lines of duplicated LLM/tool dispatch logic
- **Memory injection moved to first user message**: Memory context is now injected into the first user message instead of the system prompt, keeping the system prompt stable for provider prompt caching

### Added — Context Intelligence
- **Fidelity-graded compression**: Context compression now uses 4 fidelity levels instead of binary keep/compress:
  - **L0** (score ≥ 0.7): Original message preserved verbatim
  - **L1** (score ≥ 0.4): Condensed to key content
  - **L2** (score < 0.4): Single summary line
  - **L3**: Dropped entirely
  - `ContextReport.fidelity_distribution` tracks the distribution per turn
- **`StreamAccumulator`**: New utility class (`runtime/stream_accumulator.py`) for assembling streaming chunks into a complete `LLMResponse` — single state-management point for text, thinking, tool calls, and usage
- **`LazyToolRegistry.tool_token_estimate`**: Cached token estimate for current working set tools, auto-invalidated on expansion/reset
- **`Message.token_count` caching**: Token estimation now uses cached property on `Message` instead of re-computing from content text each call

### Fixed
- **Recall tool budgeting**: Fixed budget accounting for recall tool invocations
- **Zero-budget page table eviction**: Fixed edge case where zero remaining budget caused incorrect eviction behavior in context compression

### Removed
- **Virtual memory subsystem**: Added in Context OS commit, removed after evaluation — the fidelity spectrum approach achieves the same goals with less complexity

### Stats
- All 1184 tests passing, 0 failures

## [0.3.1] - 2026-04-05

### Added — Provider Compatibility
- **`ProviderProfile`**: Unified capability system per provider. Tracks `tool_calls`, `json_schema`, `json_mode`, `streaming`, `stream_options`. Known providers get pre-configured profiles; custom providers get conservative defaults
- **Auto-degradation**: When a provider returns 400 for tool_calls, the profile is updated automatically — subsequent calls skip native tools and use prompt-based fallback. Only fails once per capability
- **Custom provider registration**: `providers={"siliconflow": {"api_key": "...", "base_url": "...", "model": "...", "tool_calls": False}}` — any OpenAI-compatible API with explicit capability overrides
- **`ChatSession.send(message, images=[...])`**: Multimodal messages in chat sessions
- **`runtime.create_chat_session()`**: Returns ChatSession directly without requiring `async with`, for use across HTTP requests
- **`arcana.RuntimeConfig`**: Now exported from the top-level package

### Stats
- All 1173 tests passing, 0 failures

## [0.3.0] - 2026-04-04 — "The Context Release"

### Added — Context Transparency

- **`ContextReport`**: Every LLM call now produces a detailed report of how the context window was composed. Shows token allocation across layers (identity, task, tools, history, memory), compression metrics, and window utilization. Available on `RunResult.context_report` and `ChatResponse.context_report`
- **`ContextStrategy`**: Adaptive compression strategy system replaces one-size-fits-all compression. Four tiers:
  - **passthrough** (< 50% utilization): No compression, zero overhead
  - **tail_preserve** (50-75%): Compress middle history, keep recent turns verbatim
  - **llm_summarize** (75-90%): Use cheap LLM call for semantic summarization
  - **aggressive_truncate** (> 90%): Keep only system + last 2 turns
  - Configurable via `Runtime(context_strategy=ContextStrategy(...))` or shorthand `"off"` / `"always_compress"`
- **Structured stream events**: `runtime.stream()` and `ChatSession.stream()` now emit:
  - `TOOL_START` — tool name and arguments before execution
  - `TOOL_END` — tool result and duration after execution
  - `TURN_END` — token count and cost at end of each turn
  - `CONTEXT_REPORT` — full context composition report per turn
- **`StreamEventType` exported**: `arcana.StreamEventType` for `match` statements on stream events

### Stats
- Tests: 1142 → 1173 (+31 new tests for context features)
- All 1173 tests passing, 0 failures

## [0.2.2] - 2026-04-04

### Fixed — Core Reliability
- **asyncio.Lock replaces threading.Lock**: `Runtime._totals_lock` was a `threading.Lock` blocking the event loop in async code. Now uses `asyncio.Lock` for proper async concurrency
- **Tool gateway idempotency race**: Fixed TOCTOU race where two concurrent calls with the same idempotency key could both execute. Lock now covers the entire check→execute→cache window
- **Budget boundary off-by-one**: `BudgetTracker.check_budget()` used `>=` (triggers at exact limit), now uses `>` (allows using exactly the allocated budget). Same fix applied to `BudgetScope`
- **Provider close() isolation**: `ModelGatewayRegistry.close()` now catches exceptions per-provider — one failing provider no longer blocks cleanup of others
- **MCP reconnect serialization**: Added `asyncio.Lock` to `MCPConnection._reconnect()` preventing concurrent reconnect attempts from corrupting transport state
- **MCP disconnect_all resilience**: Individual server disconnect failures no longer abort the cleanup loop
- **Graph checkpointer blocking I/O**: `GraphCheckpointer.save()/load()/delete()` were fake-async (blocking file I/O). Now uses `asyncio.to_thread()` + atomic write (temp file + rename) to prevent corruption on crash
- **Trace reader token/cost accounting**: `TraceReader.summarize()` used `max()` instead of `+=` for tokens/cost, reporting peak values instead of totals
- **SSE line terminator**: MCP Streamable HTTP transport now handles `\r\n` and `\r` per SSE spec, not just `\n`
- **Silent hook/callback failures**: Bare `except: pass` in agent hooks and `on_parse_error` callback now logs to `logger.debug` for debuggability

### Added
- **`Runtime` as async context manager**: `async with Runtime(...) as rt:` ensures `close()` is called, preventing HTTP connection leaks
- **`BudgetTracker.can_afford(estimated_tokens, estimated_cost)`**: Now checks cost budget in addition to token budget

### Removed — Dead Code Cleanup
- **`orchestrator/`**: Entire module (Orchestrator, TaskScheduler, TaskGraph, ExecutorPool) — never used by runtime
- **`gateway/router.py`**: ModelRouter — never imported
- **`gateway/capabilities.py`**: CapabilityRegistry — never queried
- **`streaming/sse.py`**: SSE formatter — never called
- **`runtime/replay.py`**: ReplayEngine — never wired up
- **`tool_gateway/adapters/langchain.py`**: LangChain bridge — never loaded
- **`storage/postgres.py`**, **`storage/chroma.py`**: Production storage backends removed. Arcana provides the `StorageBackend`/`VectorStore` interfaces; users implement for their infrastructure
- Removed `chromadb` dev dependency

### Stats
- Tests: 1234 → 1142 (removed 92 tests for deleted dead code)
- All 1142 tests passing, 0 failures
- mypy strict: 8 errors (all pre-existing)

## [0.2.1] - 2026-03-28

### Fixed — Production High Availability
- **Provider connection leak**: `Runtime.close()` now cascades to all provider HTTP clients (AsyncOpenAI, AsyncAnthropic). Previously only closed MCP connections, leaking connection pools in long-running apps
- **Budget race condition**: `Runtime._total_tokens_used` and `_total_cost_usd` now protected by `threading.Lock`. Concurrent `run()` calls no longer corrupt cumulative budget counters
- **timeout_ms actually wired**: `ModelConfig.timeout_ms` now passed to provider SDK `create()` calls as per-request timeout. Previously the config existed but was silently ignored (SDK defaulted to 600s)
- **Cancellation safety**: `asyncio.CancelledError` and `KeyboardInterrupt` in `Runtime.run()` and `ConversationAgent` now record partial budget and leave state consistent before re-raising

### Added — Developer Experience
- **`arcana init`**: CLI scaffold command generates `main.py` + `.env.example` + `agent.yaml` for 30-second quickstart
- **`Runtime.on()` / `Runtime.off()`**: Event hook API for runtime lifecycle events (`run_start`, `run_end`, `error`). Supports sync and async callbacks, chainable
- **`ChatSession(max_history=N)`**: Sliding window on message history to prevent OOM in long conversations. System messages always preserved. `runtime.chat(max_history=100)`
- **LangChain adapter test suite**: 18 tests covering spec extraction, execution, error handling, protocol compliance
- **SECURITY.md**: Honest security model documentation — what Arcana secures and what it doesn't
- **CI coverage reporting**: pytest-cov + Codecov upload in GitHub Actions
- **Dynamic README badges**: PyPI version, CI status, coverage — no more stale static badges

### Changed
- Example 13 rewritten to use `runtime.chat()` / `ChatSession.send()` instead of manual LLM message management

### Stats
- Tests: 1164 → 1234 (+70 new tests)
- All 1234 tests passing, 0 failures

## [0.2.0] - 2026-03-27

### Fixed — Structured Output Reliability
- **`result.parsed` always returns `BaseModel | None`**: Fixed bug where `parsed` could be a raw `dict` when provider degrades to `json_object` mode. Now handles dict inputs, validates `on_parse_error` callback returns, and guarantees type consistency
- **Anthropic structured output**: `AnthropicProvider` now supports `response_format` — injects JSON schema into system prompt (same fallback strategy as DeepSeek/Ollama/Kimi). Works with and without tools

### Added — Batch API & Budget Granularity
- **`Runtime.run_batch(tasks, concurrency=5)`**: Run multiple independent tasks concurrently with `asyncio.Semaphore`. Individual failures don't crash the batch. Returns `BatchResult` with results, succeeded/failed counts, total tokens/cost
- **Provider-level `batch_generate()`**: `OpenAICompatibleProvider.batch_generate(requests, config, concurrency=5)` for concurrent LLM calls. Registry-level fallback when provider doesn't implement batch
- **`ChainStep.budget`**: Per-step budget in `chain()` pipelines. Each step can have its own budget cap, always capped by chain-level remaining budget. Steps without budget share the chain pool

### Stats
- Tests: 1164, all passing

## [0.1.0-beta.8] - 2026-03-27

### Added — Team Dual Mode
- **`runtime.team(mode="shared"|"session")`**: Two collaboration modes. `"shared"` (default) — all agents share one conversation history. `"session"` — each agent has an independent context; other agents' messages arrive as user messages

### Stats
- Tests: 1135, all passing

## [0.1.0-beta.7] - 2026-03-27

### Fixed — Provider Compatibility
- **Cost estimation**: `TokenUsage.cost_estimate` now uses realistic mid-range pricing ($0.15/M input, $0.60/M output) instead of placeholder values
- **Zero-token warning**: When a provider reports 0 tokens, the runtime estimates from response length and logs a warning instead of silently tracking $0
- **Structured output + json_schema auto-downgrade**: Providers that don't support `json_schema` response format (DeepSeek, Ollama, Kimi, GLM, MiniMax) automatically fall back to `json_object` with schema instructions injected into system prompt
- **Provider model config**: `providers` dict now accepts `{"provider": {"api_key": "...", "model": "..."}}` to override default model per provider
- **Tool call logging**: Debug-level logs for all tool calls and results (name, arguments, output)

## [0.1.0-beta.6] - 2026-03-26

### Added — Pipeline & Budget Control
- **Parallel chain branches**: `runtime.chain()` now accepts nested lists for parallel execution — `[ChainStep, [ChainStep, ChainStep], ChainStep]` runs the inner list concurrently with `asyncio.gather`
- **Per-run provider/model selection**: `runtime.run(provider="openai", model="gpt-4o")` overrides default provider/model for a single run. Also available on `runtime.stream()` and `ChainStep`
- **Budget scoping**: `async with runtime.budget_scope(max_cost_usd=0.50) as scoped:` isolates budget for a subset of runs
- **`on_parse_error` callback**: `runtime.run(response_format=MyModel, on_parse_error=fix_fn)` — fires on `json.JSONDecodeError` or `pydantic.ValidationError`, NOT on provider-level format rejection
- **`result.parsed` field**: `RunResult.parsed` holds the validated Pydantic model (separate from `result.output` for backward compatibility)
- **`Tool` class**: Non-decorator tool registration — `Tool(fn=my_func, when_to_use="...")` for when `@arcana.tool` is not practical

### Changed
- `ChainStep` now supports `provider`, `model`, and `on_parse_error` fields
- Tools and structured output coexist — agent uses tools during reasoning and returns structured output on the final turn
- `BudgetScope` exported from `arcana` package

## [0.1.0-beta.5] - 2026-03-25

### Fixed
- 8 user-reported issues: SDK `system` and `context` parameters, fallback chain logging, budget tracking across runs, `runtime.fallback_order` property, provider `get_fallback_chain()` method, Tool wrapper support in registry

### Added
- **`arcana.run(system=..., context=...)`**: System prompt and context injection available at SDK level
- **`runtime.budget_remaining_usd`** / **`runtime.tokens_used`**: Runtime-level cumulative budget tracking properties
- **Auto fallback chain**: Multiple providers automatically form a fallback chain based on registration order

## [0.1.0-beta.4] - 2026-03-24

### Fixed
- 14 mypy strict errors regressed after beta.3
- `ChatSession.send()` now uses `generate()` instead of `stream()` for reliable usage tracking
- CI lint errors (unused imports, import sorting, bare except)

### Added
- Automated PyPI publish workflow (CI)
- Integration verification tests for b7 features

## [0.1.0-beta.3] - 2026-03-24

### Added — LLM Capability Amplification
- **Parallel Tool Execution**: Multiple tool calls in a single turn now run concurrently via `asyncio.gather`, with order-preserving results and individual failure isolation
- **Prompt Caching**: Anthropic system prompt + tool schemas automatically tagged with `cache_control`; OpenAI `cached_tokens` tracked. Up to 90% input token savings on multi-turn runs
- **Thinking-Informed Assessment**: `_assess_turn` now analyzes extended thinking blocks for uncertainty, verification intent, and incomplete information signals. Adjusts confidence and completion accordingly
- **Structured Output**: `arcana.run(response_format=MyModel)` returns validated Pydantic instances. Provider-level `json_schema` mode for OpenAI-compatible APIs
- **Multimodal Input**: `arcana.run(images=[...])` accepts URLs, file paths, and data URIs. OpenAI ↔ Anthropic content block format auto-conversion
- **LLM-Driven Context Compression**: `WorkingSetBuilder` can use a cheap LLM to produce semantic summaries instead of keyword-based truncation. Async `abuild_conversation_context()` with graceful fallback

### Added — Interactive Capabilities
- **`ask_user` Built-in Tool**: LLM can ask clarifying questions mid-execution. Intercepted at runtime level (bypasses ToolGateway). Sync/async `input_handler` callback. Graceful fallback when no handler provided
- **`runtime.chat()`**: Multi-turn conversational sessions with persistent history, shared budget, context compression, and streaming support. `ChatSession.send()` / `ChatSession.stream()`
- **CLI `arcana chat`**: Interactive terminal chat with Rich formatting, per-turn token/cost stats, budget enforcement
- **Examples 13-14**: Interactive chat and ask_user demonstrations

### Changed — Constitution v2
- **Principle 2** expanded: context is modality-agnostic (text, images, structured data)
- **Principle 4** corollary: thinking is signal, not contract — runtime may listen but never constrain
- **Principle 8** added: agent autonomy in collaboration — framework provides coordination, never hierarchy
- **Chapter IV** expanded: User role defined (intent, information, judgment). Two new inviolable rules: user never forced to interact; LLM asks but never blocks
- **Contributor Compact**: Questions 8-9 added (agent autonomy, user optionality)

### Added — Documentation
- `docs/guide/quickstart.md` — Installation → Deployment guide
- `docs/guide/configuration.md` — Full configuration reference (16 sections)
- `docs/guide/providers.md` — 8 provider setup guides with fallback chains
- `docs/guide/api.md` — Public API reference (881 lines)

### Stats
- Tests: 878 → 1045 (+167 new tests)
- All 1045 tests passing, 0 failures
- 9 new features, 4 documentation files

## [0.1.0-beta.1] - 2026-03-18

### Added
- **Runtime + Session**: Long-lived resource container, create once use everywhere
- **Runtime.team()**: Multi-agent collaboration (constitutional — Runtime provides comm, agents decide strategy)
- **Runtime.stream()**: Async generator for streaming
- **Runtime.graph()**: StateGraph factory
- **Memory v2**: Relevance-based retrieval (keyword + recency + importance + token budget)
- **MCP Client**: stdio transport, MCPToolProvider → ToolGateway bridge
- **CLI**: `arcana run/trace/providers/version`
- **ConversationAgent (V2)**: TurnFacts/TurnAssessment separation, 51% token savings
- **108 new tests**: All user-facing modules now covered (713 total)
- **Actionable error messages**: 8 files improved
- **Intent Router**: Default on in ConversationAgent
- **Diagnostic Recovery**: Structured diagnosis in V2

### Changed
- `arcana.run()` delegates to Runtime, accepts `api_key` param
- Default engine is V2 ConversationAgent
- Hardcoded model IDs removed — user explicit > provider default > error
- README → "Agent Runtime for Production"

### Fixed
- AdaptivePolicy execution closure
- Memory injection through direct_answer fast path
- Tool results use native OpenAI format
- single_tool argument generation

## [0.1.0-alpha.2] - 2026-03-18

### Changed
- `arcana.run()` now accepts `api_key` parameter — no .env file needed
- Default engine switched to ConversationAgent (V2)
- `max_steps` renamed to `max_turns` in `arcana.run()`
- `engine="conversation"` (default) or `engine="adaptive"` (V1)

### Fixed
- SDK no longer forces environment variables for API keys
- OpenAI and Anthropic providers now work in `arcana.run()`
- Clear error message when no API key provided

## [0.1.0-alpha.1] - 2026-03-18

### Added

#### V2 Execution Engine
- **ConversationAgent**: LLM-native execution model with TurnFacts/TurnAssessment separation
- **TurnFacts**: Raw provider output, zero interpretation
- **TurnAssessment**: Runtime completion/failure judgment, separate from facts
- 13-step turn contract with 7 invariants
- Streaming via `ConversationAgent.astream()`

#### V2 Architecture
- **CONSTITUTION.md**: 7 design principles, 4 prohibitions
- **Intent Router**: Rule-based + LLM + Hybrid classifiers, 4 execution paths
- **Adaptive Policy**: 6 strategy types (direct_answer, single_tool, sequential, parallel, plan_and_execute, pivot)
- **Lazy Tool Loading**: Keyword-based tool selection, affordance fields on ToolSpec
- **Diagnostic Recovery**: 7 error categories, structured feedback, RecoveryTracker
- **Multi-Model Routing**: 5 model roles, complexity-based selection
- **Working Set Builder**: 4-layer context management (identity/task/working/external)

#### Provider Infrastructure
- **BaseProvider Protocol**: Replaces ABC, maps to Rust trait
- **AnthropicProvider**: Native Claude support with extended thinking
- **Chinese Providers**: Kimi (Moonshot), GLM (Zhipu), MiniMax factory functions
- **Capability Registry**: 22 capabilities across 8 providers
- **Error Hierarchy**: RateLimitError, AuthenticationError, ModelNotFoundError, ContentFilterError, ContextLengthError
- **StreamChunk**: Unified streaming data model

#### SDK
- `arcana.run()`: Zero-config entry point
- `@arcana.tool`: Decorator with affordance fields (when_to_use, what_to_expect, failure_meaning)
- `RunResult`: Structured result with output, steps, tokens, cost
- Budget tracking wired into SDK

#### Evaluation
- EvalMetrics: first_attempt_success, goal_achievement_rate, cost_per_success
- RuleJudge + LLMJudge + HybridJudge
- EvalRunnerV2 with suite reporting

#### Code Quality
- 605 tests, 0 failures
- Verified with real APIs: DeepSeek, OpenAI (gpt-4o-mini), Anthropic (claude-sonnet-4)
- AgentState immutable pattern
- ToolProvider ABC → Protocol
- asyncio.Lock replaces threading.Lock

### V1 (Preserved)
- Agent + AdaptivePolicy + StepExecutor + Reducer pipeline
- ReAct and PlanExecute policies
- Graph engine (StateGraph, CompiledGraph)
- Multi-agent orchestration (TeamOrchestrator)
- JSONL Trace system
- Budget tracking
- Checkpoint/Resume
