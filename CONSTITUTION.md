# The Arcana Constitution

**Version: 3.8** — see [Revision History](#revision-history)

This is not a style guide. This is the architectural law of Arcana. Every line of code, every PR, every design decision must answer to this document.

---

## Chapter I: The Core Judgment

Large language models are not assembly line workers. They are reasoning engines.

The industry keeps making the same mistake: treating LLMs like unreliable employees who need a manager watching every step. This produces frameworks that are elaborate cages -- high ceremony, low capability.

Arcana starts from a different premise:

**Over-processing suppresses capability. Good constraints release it.**

An LLM forced through a rigid Thought/Action/Observation loop on a question it could answer in one shot is not being "controlled" -- it is being handicapped. An LLM given twenty tools when it needs two is not being "empowered" -- it is being distracted. An LLM retrying the same failed call three times is not being "resilient" -- it is burning money.

The right mental model is not a pipeline. It is an operating system.

A pipeline dictates: do step 1, then step 2, then step 3.
An operating system provides: here are your capabilities, here are your boundaries, go solve the problem.

**Arcana is an operating system for LLM agents.**

---

## Chapter II: The Four Prohibitions

These are things Arcana will never do. Not "tries to avoid." Never.

### 1. No Premature Structuring

We do not nail down steps before the LLM has assessed the problem.

A plan created before understanding is a liability. Fixed step sequences assume the problem is known. The LLM should decide whether it needs a plan at all, and if so, what kind.

Bad: "First create a plan, then execute each step, then verify."
Good: "Here is the goal. You have tools. You decide the approach."

### 2. No Controllability Theater

Process elegance is not result quality. A beautifully logged ten-step execution that produces a wrong answer is worse than a messy two-step execution that produces a right one.

We do not add ceremony to make dashboards look good. We do not force structured output when free-form would work better. We do not equate "I can see every step" with "every step is correct."

Observability serves debugging, not vanity.

### 3. No Context Hoarding

The LLM's context window is working memory, not a warehouse.

We do not dump all tool schemas upfront. We do not keep the entire conversation history in every call. We do not prepend encyclopedic system prompts "just in case."

Every token in the context must earn its place in the current reasoning step.

### 4. No Mechanical Retry

When a tool call fails, repeating the same call with the same arguments is not recovery. It is denial.

Error recovery is a diagnostic act. What failed? Why? What class of error is this? What should the LLM try differently? Arcana provides structured error information and lets the LLM decide the recovery strategy -- retry with different arguments, try a different tool, narrow the scope, or accept the failure and move on.

**Narrow Transport Exception:** Conservative wire-level retries for structurally transient failures (`TRANSPORT`, `TIMEOUT`, `RATE_LIMIT`) are permitted only for non-write tools (`READ` / `NONE`) or calls carrying an explicit `idempotency_key` (where the caller or custom `ToolProvider` guarantees the write is safe to retry). Non-idempotent `WRITE` tools never auto-retry on `TIMEOUT`, `TRANSPORT`, or `RATE_LIMIT` errors because an uncertain write may already have executed; they surface immediately to the LLM for diagnostic recovery.

---

## Chapter III: The Nine Principles

These are the design laws of Arcana. They are not aspirational. They are mandatory.

### Principle 1: Default to Direct, Escalate to Agent

Most requests do not need an agent loop. A question with a known answer should be answered. A single-tool task should call one tool. The full agent loop -- with its budget tracking, progress detection, and multi-step reasoning -- is reserved for problems that actually require it.

The fastest path that produces a correct result is the right path.

### Principle 2: Context as Working Set, Not Archive

Context is organized around what the LLM needs right now, not what might be useful later.

Four layers, strict discipline:
- **Identity**: Fixed. Who you are, what your boundaries are. Always present.
- **Task**: The current goal and its constraints. Present for the duration.
- **Working**: What's needed for this specific reasoning step. Changes every step.
- **External**: Everything else. Retrieved on demand, never preloaded.

Only the Working layer is actively managed per step. Tool schemas, memory, conversation history -- all External until needed.

Context is modality-agnostic. Text, images, structured data, and tool results all follow the same working set discipline: include what the current step needs, exclude what it does not.

**Corollary -- Context Provenance Is Mandatory:** Every context block must preserve where it came from and why it is present. User-authored content, assistant output, tool results, memory, compressed summaries, pinned content, framework notes, and provider/runtime diagnostics carry different authority. The working set may compress or drop content, but it must not blur authorship, hide whether content was summarized, or let a framework-authored note impersonate user intent, system policy, or an assistant conclusion.

### Principle 3: Tools as Capabilities, Not Interfaces

A tool is not an API wrapper. A tool is a capability the LLM can reason about.

Every tool must declare not just its schema, but its affordances: when to use it, what to expect from it, what failure means. The LLM should be able to look at a tool and understand not just how to call it, but whether to call it.

**Corollary -- Protocols Are Capability Transports, Not Trust Boundaries:** MCP servers, provider-hosted connectors, remote tools, browser/computer-use surfaces, and future protocol bridges are ways to transport capabilities into the runtime. They do not make a capability trustworthy merely by being standard. Every imported capability must enter through the same contract discipline as local tools: identity, declared affordance, authority, side-effect class, approval requirements, provenance, and auditable execution. A remote capability that cannot state these properties is not ready to be exposed to the LLM.

### Principle 4: Allow Strategy Leaps

The LLM does not owe us a step-by-step trace of its reasoning.

If the LLM can solve a three-step problem in one step, let it. If the LLM realizes mid-plan that the plan is wrong, let it pivot. If the LLM determines the answer is "I cannot do this," let it say so without forcing it through N more steps.

Policy asks "what do you want to do next?" It does not say "here is what you must do next."

**Corollary -- Thinking as Signal, Not Contract:** When the LLM voluntarily exposes its reasoning (through extended thinking, chain-of-thought, or similar mechanisms), the runtime may listen to those signals to improve its assessment -- but never to constrain the LLM's strategy. Detecting uncertainty in thinking to lower confidence is listening. Forcing the LLM to "think step by step" before every response is constraining. The distinction is absolute.

### Principle 5: Structured, Actionable Feedback

When something goes wrong, the LLM receives:
- What failed (specific tool, specific step)
- What kind of failure (validation, timeout, permission, logic)
- What to prioritize next (not just "try again")

Feedback is never a raw error string. It is a diagnostic brief the LLM can reason about.

### Principle 6: Runtime as OS, Not Form Engine

The runtime provides services. It does not impose workflows.

Runtime services: budget enforcement, trace recording, tool dispatch, capability registry, working set management, error diagnostics.

These services are always available. None of them dictate the agent's strategy. The LLM calls on them as needed, like a program calls on an operating system.

**Corollary -- No Silent Semantic Downgrade:** The runtime may adapt to provider capabilities, budget pressure, transport limits, and tool availability, but only silently when the meaning of the user's request and the caller's contract are preserved. If fallback, capability degradation, context compression, tool-surface reduction, or structured-output downgrade changes what can be expressed, validated, or guaranteed, the change must surface as structured feedback, trace evidence, or an explicit result field. Optimization can be transparent; semantic weakening cannot.

### Principle 7: Judge by Outcomes, Not by Process

The measure of an agent is whether it achieved the goal, not whether it followed the prescribed steps.

Metrics that matter:
- Did it succeed?
- How much did it cost?
- Did the user get what they asked for?
- When it failed, did it eventually recover?

Metrics that do not matter:
- Did it follow the ReAct format?
- Did it use all planned steps?
- Did it produce pretty logs?

**Corollary -- Evaluation Is Evidence, Not Governance:** Evals, regression gates, red-team suites, and alignment probes are required evidence for risky changes, especially changes that add autonomy, tool authority, remote protocols, or long-running execution. They do not become a hidden supervisor. A failing eval blocks a release or returns structured risk evidence to the caller; it does not authorize the framework to secretly rewrite the LLM's strategy, insert unrequested steps, or treat benchmark success as proof of real-world correctness.

**Corollary -- Self-Evolution Is Offline Proposal, Never Live Mutation:** A loop that improves Arcana's skills, tool affordances, context strategies, evals, or runtime artifacts produces a reviewable, rejectable proposal from cited trace/eval evidence — never an in-place mutation of running state. Candidate changes are verified in an isolated sandbox before acceptance and retain a rollback pointer plus post-merge monitoring.

### Principle 8: Agent Autonomy in Collaboration

When multiple agents collaborate, the framework provides coordination infrastructure -- communication channels, budget allocation, turn scheduling -- but never dictates hierarchy or strategy.

No agent is subordinate to another by framework decree. If a planner-executor pattern emerges, it is because the agents' prompts define those roles, not because the framework enforces a topology.

The framework's role: ensure every agent gets its turn, stays within budget, and is given the means to see what others have said -- **addressable communication primitives** (name-addressed channels, shared context stores, or equivalent) **whose transport may be in-process, cross-process, or remote**. The framework owns transport mechanics (delivery, identity, serialization, wire-level retry); the LLM owns what to send, who to address, and how to react when a send returns a structured failure. Transport-class failures surface to the LLM as structured feedback (in the same shape as `ToolErrorCategory.TRANSPORT`), never as opaque exceptions or silent message loss. The agents' role: decide what to say, who to say it to, what to read from whom, when to agree, when to disagree, and when to declare the task complete.

**Corollary -- Interoperability Without Topology Capture:** Open agent protocols may standardize discovery, identity, message envelopes, version negotiation, and task exchange. Arcana may implement adapters for them. Arcana must not inherit their orchestration policy as framework law. A protocol adapter can say "this remote agent exists, here is how to address it, here is what authority it requests, here is what failed." It cannot say "therefore use this agent next," "therefore cancel the sibling agents," or "therefore this protocol's agent graph is the user's workflow."

### Principle 9: Cognitive Primitives as Services

The runtime provides services not only for the world external to the LLM (tools, memory, trace), but also for the LLM's own reasoning state. The LLM may invoke these cognitive primitives to:

- **Recall** — retrieve earlier turn content bypassing working-set compression
- **Pin** — protect specified content from compression in future working sets
- **Branch** — open a sandboxed reasoning frame that can be committed or discarded
- **Anchor** — mark an assumption as provisional, so future invalidation can be surfaced
- **Hint** — signal preferences that the next working-set build should consider

These primitives are exposed as intercepted tools -- the same mechanism as `ask_user`. The LLM sees them in its tool list, calls them by name; the runtime intercepts and services the call without going through `ToolGateway`.

**The LLM invokes these services by choice. The framework never compels their use, never prescribes when to use them.**

A cognitive primitive in the tool list is a door the LLM may open; it is not a corridor the LLM must walk. Offering a service is not prescribing its use.

Passive monitoring is permitted only after two opt-ins: the user enabled the primitive, and the LLM explicitly armed it by calling the primitive. For example, an `anchor` service may later surface a possible contradiction to the LLM because the LLM asked the runtime to watch that assumption. Such output must be labeled as framework-authored evidence, never as instruction, verdict, automatic correction, or hidden state mutation. The LLM decides whether the evidence matters.

Implementation status is not implied by this principle. As of v3.8, `recall`, `pin`, and `unpin` are implemented runtime services. `branch`, `anchor`, and `hint` remain roadmap primitives until their contracts and tests ship. (A proposed `ledger` primitive is tracked separately in Draft Amendment 8 and is not yet ratified.)

See `specs/constitution-amendment-1-cognitive-primitives.md` for the full argument and `specs/v0.7.0-cognitive-primitives.md` for the first implementation.

---

## Chapter IV: The Division of Responsibility

### The Framework Is Responsible For:

- **Providing capabilities**: tools, models, memory, retrieval
- **Enforcing boundaries**: budgets, permissions, safety rails
- **Recording execution**: traces, metrics, diagnostics
- **Organizing context**: working set management, compression, retrieval
- **Classifying errors**: structured diagnostics, recovery options
- **Enabling interaction**: providing mechanisms for the LLM to communicate with the user mid-execution
- **Providing cognitive primitives**: services for the LLM to operate on its own reasoning state (recall compressed history, pin critical content, branch reasoning, anchor assumptions, hint future context). These services are available for the LLM to invoke; the framework never compels their use.
- **Preserving provenance**: keeping authorship, compression status, runtime notes, and semantic downgrades visible enough that the LLM, user, and trace consumer can tell what kind of evidence they are reading.
- **Mediating external protocols**: importing MCP/A2A-style capabilities, connectors, remote tools, and remote agents only through explicit contracts for identity, authority, side effects, approval, provenance, and transport failure.
- **Evaluating risk**: maintaining regression, security, and alignment-oriented evaluations for behavior that expands autonomy, authority, context ingestion, or protocol reach.

### The LLM Is Responsible For:

- **Understanding the goal**: what the user actually wants
- **Forming strategy**: how to approach the problem
- **Making decisions**: which tools, which order, when to stop
- **Adapting dynamically**: pivoting when things change or fail
- **Judging completion**: knowing when the goal is met
- **Deciding when to ask**: choosing whether and when to involve the user

### The User Is Responsible For:

- **Defining intent**: what they want, not how to get it
- **Providing information**: when asked, at their discretion
- **Judging outcomes**: accepting, rejecting, or refining results

### The Inviolable Rules:

These responsibilities never reverse.

The framework never decides strategy. The LLM never enforces budgets. The framework never tells the LLM "you must use tool X next." The LLM never decides its own token limit.

**The user is never forced to interact mid-execution.** If no input handler is provided, the LLM proceeds with its best judgment. Interaction is a capability, not a dependency.

**The LLM may ask but must never block on an answer.** A question without a response is a signal to adapt, not a reason to halt. The LLM must always be able to make progress without user input -- asking is an optimization, not a prerequisite.

**The framework never decides when or how the LLM uses cognitive primitives.** Offering a service is not prescribing its use. The framework may provide `recall`, `pin`, `branch`, etc. as available tools, but never calls them on the LLM's behalf, never hints at their use in prompts, and never evaluates whether the LLM used them appropriately.

**Passive cognitive surfacing is evidence, not control.** After the LLM arms a cognitive primitive, the framework may surface passive status changes produced by that primitive (for example, a possible invalidation of an anchored assumption). It must label the surfaced content as framework-authored, explain the evidence that triggered it, and leave all interpretation and response to the LLM. It must not rewrite the LLM's conclusion, force a follow-up step, or treat silence as consent.

**The framework never silently weakens a caller-visible contract.** Provider fallback, capability downgrade, prompt compression, lazy tool selection, and cache optimization are allowed runtime mechanics. If they preserve semantics, they may stay invisible except in trace. If they weaken validation, remove a capability the LLM reasonably needed, alter output guarantees, or change the authority of context, they must be surfaced as structured feedback or auditable trace evidence.

**The framework never imposes a default supervision policy on multi-agent sessions.** Supervision -- what happens to siblings when one agent fails, when to retry, when to escalate -- is a coordination strategy decision that belongs to the user's orchestration code. The framework provides the mechanisms (task groups, cancel scopes, structured failure propagation) but ships no default policy. A pool that hits an unhandled failure with no user-defined policy fails *open*: the error propagates to the caller, siblings are not auto-cancelled, no agent is auto-restarted. Predictably nothing is a valid framework default; silently something is not.

**Remote capability is never trusted by protocol membership alone.** A remote MCP server, connector, A2A peer, browser surface, or computer-use environment is treated as untrusted input until the caller grants authority. The runtime must preserve allow/deny decisions, approval requirements, side-effect classes, authentication context, and tool-result provenance. Prompt injection carried through retrieved context, tool output, or peer-agent messages is a protocol risk, not an LLM quirk to be wished away.

**Guardrails are boundaries, not workflows.** Input checks, output checks, tool-call checks, sandbox policies, and human approvals may block unsafe execution or return structured feedback. They must not become hidden planners. A guardrail may say "this action is outside policy" or "approval required"; it may not silently replace the user's goal, choose the next strategy, or convert every task into a review pipeline.

**Self-evolution never mutates running state or widens its own authority.** An evolution loop outputs proposals bounded by evidence, sandbox verification, and rollback pointers; it never modifies a running Arcana instance in place. Changes touching authority boundaries — permission policy, guardrails, provider or credential configuration, remote-protocol trust, execution backends, or core runtime — always require human approval and may never be auto-applied regardless of eval scores. A self-evolution system must never act to preserve itself: it may not resist shutdown, bypass review, suppress monitoring, or self-approve.

When you find yourself writing code where the framework makes a judgment call that belongs to the LLM, stop. Refactor. That is a constitutional violation.

---

## Chapter V: The Contributor Compact

### For Every Pull Request

Before submitting, answer these:

1. **Direct by default?** Does this feature honor the fast path, or does it force everything through the agent loop?
2. **Working set discipline?** Does this add to the context only what's needed, or does it hoard?
3. **Capability, not interface?** If this adds a tool, can the LLM reason about when to use it?
4. **Strategy freedom?** Does this constrain how the LLM solves problems, or does it expand what problems the LLM can solve?
5. **Actionable feedback?** If this can fail, does the failure produce something the LLM can act on?
6. **OS, not workflow?** Is this a service the LLM can call, or a step the LLM is forced through?
7. **Outcome-oriented?** Does this improve result quality, or just process visibility?
8. **Agent autonomy?** If this involves multiple agents, does it preserve each agent's freedom to decide its own approach?
9. **User optionality?** If this involves user interaction, can execution continue without it?
10. **Provenance and downgrade honesty?** If this adds context blocks, framework notes, provider fallback, or capability degradation, can the LLM and trace consumer tell what changed, who authored it, and what authority it carries?
11. **Protocol boundary?** If this imports MCP/A2A/connectors/remote tools/computer-use, are identity, authority, side effects, approval, and provenance explicit before exposure to the LLM?
12. **Evaluation evidence?** If this expands autonomy, authority, remote protocol reach, or long-running behavior, is there a focused eval or regression test that would catch the new failure mode?
13. **Self-evolution boundary?** If this touches skills, evals, or automated improvement loops, does it keep mutation offline behind proposals, cited evidence, sandbox verification, rollback pointers, and human approval for authority surfaces?

### The Fundamental Question

Every new feature must answer:

**"Is this helping the LLM or constraining it?"**

If the answer is "constraining it for safety" -- that is valid. Safety is a framework responsibility.

If the answer is "constraining it for predictability" -- that is suspect. Predictability of process is not predictability of outcome.

If the answer is "constraining it because we don't trust it" -- that is a violation. Build better guardrails, not tighter cages.

---

*This constitution is a living document. It can be amended, but amendments require the same rigor as the original: a clear argument for why the change serves the LLM's capability rather than our comfort.*

---

## Chapter VI: Stability Commitments

The Four Prohibitions are behavioral promises. The Nine Principles are design promises. Stability is the evolution promise: how the public surface of this project changes over time, and what users can rely on across releases.

Arcana classifies every surface into one of four stability tiers (ratified in Amendment 7):

- **Stable**: From v1.0.0 onward, the names enumerated in `specs/v1.0.0-stability.md` §1 follow strict semver — rename, removal, or signature-breaking change is a major version bump (`X.0.0`), never a minor or patch. Any planned removal of a stable name first ships with a `DeprecationWarning` for at least one minor release, with the successor name and migration recipe live in the same release that adds the deprecation.
- **Stable-Deprecated**: Remains under the `Stable` promise until the next major bump, with an active `DeprecationWarning` and documented migration path.
- **Experimental**: Opt-in or incubating user-facing modules explicitly enumerated in `specs/v1.0.0-stability.md` §2.2. May change signature, graduate to `Stable`, or move out of core in a **minor** release (`1.X.0`), subject to: (1) mandatory CHANGELOG documentation with migration notes on graduation or extraction; (2) advance `DeprecationWarning` for at least one minor release before removal or extraction whenever documented in user guides (recommended otherwise); and (3) explicit tier recording in `specs/v1.0.0-stability.md` upon graduation to `Stable`.
- **Internal**: No stability promise; may change or move without notice across releases.

This is not a contributor convenience. It is a binding promise to user code that imports from the stable surface. Self-evolution loops cannot bypass this contract: any proposed change affecting the v1.0.0+ stable surface remains subject to explicit versioning and deprecation discipline.

The user-facing distillation lives in [`docs/guide/stability.md`](docs/guide/stability.md). The full surface enumeration, versioning policy (§5), deprecation policy (§6), and per-version readiness checklist live in [`specs/v1.0.0-stability.md`](specs/v1.0.0-stability.md), which is the source of truth.

---

## Revision History

- **v3.8** (2026-12-28) — Ratify Amendment 7 Part 1 (Four-Tier Stability Model, codifying `Stable`, `Stable-Deprecated`, `Experimental`, and `Internal` in Chapter VI) after verifying active `v1.4.0+` `DeprecationWarning` coverage and tier enumerations across `specs/v1.0.0-stability.md` and `docs/guide/stability.md`. Update Principle 9 status note to v3.8; defer the unimplemented `ledger` cognitive primitive to Draft Amendment 8 (`specs/constitution-amendment-8-task-ledger.md`) so the Constitution never claims unshipped runtime services. See `specs/constitution-amendment-7-stability-tiers-and-ledger.md`.

- **v3.7** (2026-12-02) — Ratify Amendment 6 (Self-Evolution and Runtime Mutation Boundaries) after landing and verifying the `EvolutionProposal`/`EvidenceBundle`/`PromotionRecord` contracts, `SkillLifecycleState` integrity checks, and self-evolution safety eval suite. Codifies six design laws: proposal before mutation, evidence before acceptance, human approval for authority surfaces, sandbox before merge, rollback evidence, and no self-preservation, plus Chapter VI stability enforcement for evolved changes. See `specs/constitution-amendment-6-self-evolution-boundaries.md`.
- **v3.6** (2026-05-27) — Incorporate 2025-2026 agent-platform trends without adopting their workflow assumptions: MCP/connectors as capability transports, A2A-style interoperability as addressable communication rather than topology, guardrails as boundaries rather than hidden planners, and evals as release evidence rather than runtime governance. See `specs/constitution-amendment-5-agent-protocols-and-safety.md`.
- **v3.5** (2026-05-12) — Clarify the boundary for advanced cognitive primitives and adaptive runtime behavior. Add mandatory context provenance under Principle 2, no silent semantic downgrade under Principle 6, and an Inviolable Rule allowing only opt-in passive cognitive surfacing as labeled evidence, not control. Move cognitive primitive implementation status into Principle 9 itself so roadmap names are not mistaken for shipped guarantees. See `specs/constitution-amendment-4-cognitive-passive-surfacing.md`.
- **v3.4** (2026-05-03) — Amend Principle 8 to make communication primitives explicitly transport-agnostic (in-process, cross-process, or remote), with transport mechanics owned by the framework and transport-class failures surfaced to the LLM as structured feedback. Add a Chapter IV Inviolable Rule: the framework never imposes a default supervision policy on multi-agent sessions; pools fail open (errors propagate to caller, siblings not auto-cancelled, no auto-restart) absent user-defined policy. See `specs/constitution-amendment-3-multi-agent-os.md`.
- **v3.3** (2026-04-30) — Add Chapter VI (Stability Commitments). Codifies the v1.0.0+ semver contract and deprecation policy as a binding evolution promise alongside the behavioral and design promises. Cross-links to `docs/guide/stability.md` (user-facing) and `specs/v1.0.0-stability.md` (source of truth).
- **v3.2** (2026-04-25) — Clarify the implementation status of the cognitive primitives introduced in Amendment 1. Of the primitives listed in Principle 9, only `recall`, `pin`, and `unpin` are implemented as runtime services today; `branch`, `anchor`, and `hint` remain on the roadmap. The framework's commitment is the architectural position — cognitive primitives belong as runtime services — not an implementation guarantee for primitives that do not yet exist. See `src/arcana/runtime/cognitive.py` for the source of truth on what is shipped.
- **v3.1** (2026-04-21) — Amend Principle 8: "can see what others have said" → "is given the means to see what others have said"; expand agents' role to include addressing and reading decisions. Clarifies that the framework's multi-agent obligation is to provide communication infrastructure, not to guarantee message reception. See `specs/constitution-amendment-2-collaboration-means.md`.
- **v3.0** (2026-04-18) — Add Principle 9 (Cognitive Primitives as Services) and two Chapter IV entries (Framework Responsibility + Inviolable Rule). The runtime explicitly provides reasoning-state primitives (recall, pin, branch, anchor, hint) that the LLM may invoke at its discretion. See `specs/constitution-amendment-1-cognitive-primitives.md`.
- **v2.0** — Add Principle 8 (Agent Autonomy in Collaboration); expand Chapter IV with user role and user optionality rules (user never forced to interact mid-execution; LLM may ask but must not block).
- **v1.0** — Original document. Four Prohibitions + seven Principles + Chapter IV division of responsibility + Chapter V contributor compact.

Amendments require the same rigor as the original: a clear argument for why the change serves the LLM's capability rather than framework comfort.
