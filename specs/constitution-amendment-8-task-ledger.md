# Constitution Amendment 8 — Model-Authored Task Ledger Primitive

**Status**: Draft (2026-12-28 — split from Amendment 7 upon v3.8 ratification; awaiting M3 implementation and verification)
**Modifies**:
- `CONSTITUTION.md` — Principle 9 (Cognitive Primitives as Services)
**Cross-references**:
- `specs/constitution-amendment-7-stability-tiers-and-ledger.md` (Ratified Part 1: Four-Tier Stability Model)
- `specs/memory-design.md` (§4.3 M3 Task Ledger)

---

## 1. Motivation

Long-horizon tasks lose multi-step goals, verified facts, decisions, and open
blockers when earlier turns are compressed. Having the framework automatically
extract or overwrite task state violates Principle 4 (*Allow Strategy Leaps*)
and Principle 6 (*Runtime as OS, Not Form Engine*).

Providing an opt-in `ledger` cognitive primitive — where **the model decides
when and what to record**, while **the framework hosts, persists in checkpoints,
keeps in L0 working memory, and traces every mutation** — serves the LLM's
capability without imposing workflow control.

---

## 2. Proposed Constitutional Change (Principle 9)

Extend Principle 9's list of reasoning-state services to include `ledger`
alongside `recall`, `pin`, and `unpin`:

- **Shipped (v1.4.0+)**: `recall`, `pin`, `unpin`
- **Proposed (M3 — initially `Experimental` under Chapter VI)**: `ledger` —
  structured, model-authored task ledger (goals, verified facts, open items,
  decisions) hosted by the runtime, kept in L0, persisted in checkpoints, and
  traced on every update.
- **Roadmap**: `branch`, `anchor`, `hint`

**Inviolable boundary preserved**: The framework never auto-populates,
rewrites, or mandates the `ledger`. Offering `ledger` is an OS-level scratch
service; whether to invoke it and what to record remains strictly the LLM's
decision.

---

## 3. Ratification Criteria

Following the same discipline established by Amendment 6, this amendment may be
merged into `CONSTITUTION.md` only after:

1. `ledger` contracts (`arcana.contracts.cognitive`), `CognitiveHandler`
   interception, L0 working-set rendering, checkpoint persistence, and trace
   evidence land and pass tests.
2. Constitutional invariant tests verify opt-in behavior, L0 fidelity under
   compression, provenance labeling (model-authored), and zero framework
   auto-mutation.
