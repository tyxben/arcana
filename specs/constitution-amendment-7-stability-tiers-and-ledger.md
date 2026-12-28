# Constitution Amendment 7 — Experimental Stability Tier and Task Ledger Primitive

**Status**: Ratified (Part 1 — Four-Tier Stability Model merged into `CONSTITUTION.md` v3.8 on 2026-12-28). Part 2 (`ledger` cognitive primitive) was split out and deferred to Draft Amendment 8 (`specs/constitution-amendment-8-task-ledger.md`) pending M3 implementation and verification.
**Modifies**:
- `CONSTITUTION.md` — Chapter VI (Stability Commitments)
- `specs/v1.0.0-stability.md` — §2.2, §5 (Versioning policy), and §6 (Deprecation policy)
**Cross-references**:
- `specs/architecture-convergence-plan.md` (Rev 4.2, §5 Step 2 & Appendix A)
- `specs/constitution-amendment-8-task-ledger.md` (Draft — deferred `ledger` primitive)
- `specs/memory-design.md` (§4.3 M3 Task Ledger)

---

## 1. Motivation

Two structural gaps emerged during the v1.4.0 architecture convergence audit:

1. **Missing middle stability tier (`Experimental`)**:
   `specs/v1.0.0-stability.md` §5–§6 currently recognizes only two tiers:
   `Stable` (breaking changes strictly major-only, minimum one minor release
   with `DeprecationWarning`) and `Internal` (zero promise). In practice,
   several incubated user-facing modules (`arcana.experimental.*`,
   `arcana.rag.*`, and `Runtime(memory=...)` / `RunMemoryStore`) sit between
   the two: silently breaking them like `Internal` surprises adopters, while
   locking them into `Stable` freezes immature abstractions until `v2.0.0`.
   Per `specs/v2.0.0-stability.md` §1, revising §5–§6 requires a constitutional
   amendment.

2. **Model-authored task ledger (`ledger`) under Principle 9**:
   Long-horizon tasks lose multi-step plans, verified facts, and open
   blockers when earlier turns are compressed. Having the framework
   automatically extract or overwrite task state violates Principle 4
   (*Strategy Leaps*) and Principle 6 (*OS, not Form Engine*). Providing an
   opt-in `ledger` cognitive primitive — where **the model decides when and
   what to write**, while **the framework hosts, persists in checkpoints,
   keeps in L0 working memory, and traces every mutation** — serves the LLM's
   capability without imposing workflow control.

---

## 2. Proposed Constitutional Changes

### 2.1 Chapter VI — Four-Tier Stability Model (`Experimental` tier)

Add the `Experimental` tier alongside `Stable`, `Stable-Deprecated`, and
`Internal`:

- **Stable**: unchanged — strict semver; breaking changes require a major
  bump (`X.0.0`) preceded by at least one minor release with
  `DeprecationWarning`, a live replacement path, and a CHANGELOG `Migration`
  recipe.
- **Stable-Deprecated**: remains under the `Stable` promise until the next
  major bump, with active `DeprecationWarning` and migration path.
- **Experimental** *(new)*: opt-in or incubating user-facing modules
  explicitly listed under `specs/v1.0.0-stability.md` §2.2. May change
  signature, graduate to `Stable`, or move out of core in a **minor**
  release (`0.X.0`), subject to:
  1. Mandatory CHANGELOG documentation (with migration notes when graduated
     or extracted).
  2. Recommended one-minor advance `DeprecationWarning` before removal or
     extraction (mandatory if documented in user guides).
  3. Graduation to `Stable` is explicitly recorded in `specs/v1.0.0-stability.md`.
- **Internal**: unchanged — no stability promise.

### 2.2 Principle 9 — Add `ledger` to Cognitive Primitives as Services

Extend Principle 9's list of reasoning-state services to include `ledger`
alongside `recall`, `pin`, `unpin` (shipped) and `branch`, `anchor`, `hint`
(roadmap):

- **Shipped (v1.4.0)**: `recall`, `pin`, `unpin`
- **Planned (v1.5.0, M3 — initially `Experimental`)**: `ledger` — structured,
  model-authored task ledger (goals, verified facts, open items, decisions)
  hosted by the runtime, kept in L0, persisted in checkpoints, and traced on
  every update.
- **Roadmap**: `branch`, `anchor`, `hint`

**Inviolable boundary preserved**: The framework never auto-populates,
rewrites, or mandates the `ledger`. Offering `ledger` is an OS-level scratch
service; whether to invoke it and what to record remains strictly the LLM's
decision.

---

## 3. Ratification Record (2026-12-28)

1. **Part 1 (Four-Tier Stability Model) — RATIFIED into `CONSTITUTION.md` v3.8**:
   - All `v1.4.0+` `DeprecationWarning`s for `arcana.rag.*`, `arcana.experimental.subagents`, and legacy `arcana.memory` submodules are live and tested (`tests/test_deprecations_and_graph_v14.py`).
   - `Runtime(memory=...)` / `RunMemoryStore`, `arcana.experimental.*`, and `arcana.rag.*` are explicitly enumerated in `specs/v1.0.0-stability.md` §2.2 and `docs/guide/stability.md`.
2. **Part 2 (`ledger` Cognitive Primitive) — DEFERRED to Draft Amendment 8**:
   - Following Arcana's ratification discipline (same standard applied to Amendment 6), `ledger` is not ratified into Principle 9 until its contracts, checkpoint persistence, L0 rendering, trace events, and constitutional invariant tests actually land. Tracked in `specs/constitution-amendment-8-task-ledger.md`.
