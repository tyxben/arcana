"""Internal append-only ``_RunLog`` fact ledger & pure projections (v1.4.1).

Provides the single canonical run-state and checkpoint representation inside
``ConversationAgent`` with zero new public APIs and 100% backward compatibility
with legacy v1.3/v1.4 checkpoints.

Design invariants:
- **Append-only**: ``_entries`` only grows via ``append_*`` / ``sync_*``;
  existing entries are never mutated in place.
- **Pure projections**: ``project_messages()``, ``project_pin_state()``,
  ``project_turn_log()``, and ``project_compactions()`` are pure, deterministic
  folds over ``_entries`` that never mutate the ledger or leak internal refs.
- **No resurrected unpins**: ``project_pin_state()`` folds ``pin`` / ``unpin``
  entries strictly in monotonic ``seq`` order.
- **Honest provenance**: ``_RunLogHeader`` records ``run_id``, ``provider``,
  ``model_id``, ``tools_bound``, ``skills_loaded``, and ``config_digest``.

Layering: L1 (``arcana.runtime``) — imports only L0 (``arcana.contracts``,
``arcana.utils``); never imports ``runtime_core``, ``_session``,
``_chat_session``, ``sdk``, or ``eval``.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Any, Literal, TypeGuard

from arcana.contracts.cognitive import PinEntry, PinState
from arcana.contracts.llm import Message, MessageRole
from arcana.contracts.state import AgentState
from arcana.utils.hashing import canonical_hash

_RunEntryKind = Literal["message", "pin", "unpin", "compaction"]

_PRIVATE_MESSAGE_KEYS: frozenset[str] = frozenset(
    {"_tool_success", "_turn", "_origin_index", "_verbatim_content"}
)

_ROLE_TO_PROVENANCE: dict[MessageRole, str] = {
    MessageRole.SYSTEM: "system",
    MessageRole.USER: "user",
    MessageRole.ASSISTANT: "assistant",
    MessageRole.TOOL: "tool",
}


def compute_config_digest(
    *,
    system_prompt: str = "",
    strategy_mode: str = "adaptive",
    cognitive_primitives: Iterable[str] = (),
    response_format_schema: dict[str, Any] | None = None,
) -> str:
    """Compute a deterministic short SHA-256 hex digest of run configuration."""
    payload: dict[str, Any] = {
        "system_prompt": system_prompt,
        "strategy_mode": strategy_mode,
        "cognitive_primitives": sorted({p for p in cognitive_primitives if isinstance(p, str)}),
        "response_format_schema": response_format_schema,
    }
    return canonical_hash(payload, length=16)


def serialize_single_message(msg: Message) -> dict[str, Any]:
    """Serialize one ``Message`` losslessly, preserving private runtime metadata."""
    d: dict[str, Any] = msg.model_dump(mode="json", exclude_none=True)
    if msg._tool_success is not None:
        d["_tool_success"] = msg._tool_success
    if msg._turn is not None:
        d["_turn"] = msg._turn
    if msg._origin_index is not None:
        d["_origin_index"] = msg._origin_index
    if msg._verbatim_content is not None:
        d["_verbatim_content"] = msg._verbatim_content
    return d


def deserialize_single_message(raw: Any) -> Message:
    """Restore one ``Message`` losslessly from a serialized dict (or copy a ``Message``)."""
    if isinstance(raw, Message):
        msg = raw.model_copy(deep=True)
        msg._tool_success = raw._tool_success
        msg._turn = raw._turn
        msg._origin_index = raw._origin_index
        msg._verbatim_content = raw._verbatim_content
        return msg
    if isinstance(raw, dict):
        tool_success = raw.get("_tool_success")
        turn_num = raw.get("_turn")
        origin_idx = raw.get("_origin_index")
        verbatim = raw.get("_verbatim_content")
        payload = {k: v for k, v in raw.items() if k not in _PRIVATE_MESSAGE_KEYS}
        try:
            msg = Message.model_validate(payload)
        except ValueError:
            role_str = str(payload.get("role", "user"))
            content = payload.get("content", "")
            role = (
                MessageRole(role_str)
                if role_str in MessageRole.__members__.values()
                else MessageRole.USER
            )
            msg = Message(role=role, content=content)
        if isinstance(tool_success, bool):
            msg._tool_success = tool_success
        if isinstance(turn_num, int) and not isinstance(turn_num, bool):
            msg._turn = turn_num
        if isinstance(origin_idx, int) and not isinstance(origin_idx, bool):
            msg._origin_index = origin_idx
        if isinstance(verbatim, str):
            msg._verbatim_content = verbatim
        return msg
    return Message(role=MessageRole.USER, content=str(raw))


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_empty_compaction(state: dict[str, Any] | None) -> bool:
    if not isinstance(state, dict):
        return True
    ops = state.get("ops")
    boundary = state.get("committed_prune_boundary", 0)
    return not ops and not boundary


@dataclass(frozen=True)
class _RunLogHeader:
    """Immutable run provenance metadata persisted at the head of ``_RunLog``."""

    run_id: str
    provider: str = ""
    model_id: str = ""
    tools_bound: tuple[str, ...] = ()
    skills_loaded: tuple[str, ...] = ()
    config_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "provider": self.provider,
            "model_id": self.model_id,
            "tools_bound": list(self.tools_bound),
            "skills_loaded": list(self.skills_loaded),
            "config_digest": self.config_digest,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _RunLogHeader:
        raw_tools = data.get("tools_bound")
        tools_bound = (
            tuple(t for t in raw_tools if isinstance(t, str))
            if isinstance(raw_tools, (list, tuple))
            else ()
        )
        raw_skills = data.get("skills_loaded")
        skills_loaded = (
            tuple(s for s in raw_skills if isinstance(s, str))
            if isinstance(raw_skills, (list, tuple))
            else ()
        )
        return cls(
            run_id=str(data.get("run_id", "")),
            provider=str(data.get("provider", "")),
            model_id=str(data.get("model_id", "")),
            tools_bound=tools_bound,
            skills_loaded=skills_loaded,
            config_digest=str(data.get("config_digest", "")),
        )


@dataclass(frozen=True)
class _RunEntry:
    """One immutable, append-only fact recorded in ``_RunLog``."""

    seq: int
    address: str
    kind: _RunEntryKind
    turn: int | None = None
    origin_index: int | None = None
    provenance: str = ""
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "seq": self.seq,
            "address": self.address,
            "kind": self.kind,
            "provenance": self.provenance,
            "payload": copy.deepcopy(self.payload),
        }
        if self.turn is not None:
            d["turn"] = self.turn
        if self.origin_index is not None:
            d["origin_index"] = self.origin_index
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _RunEntry:
        raw_kind = data.get("kind", "message")
        kind: _RunEntryKind
        if raw_kind == "message":
            kind = "message"
        elif raw_kind == "pin":
            kind = "pin"
        elif raw_kind == "unpin":
            kind = "unpin"
        elif raw_kind == "compaction":
            kind = "compaction"
        else:
            kind = "message"
        raw_seq = data.get("seq", 0)
        seq = raw_seq if _is_int(raw_seq) else 0
        raw_turn = data.get("turn")
        turn = raw_turn if _is_int(raw_turn) else None
        raw_origin = data.get("origin_index")
        origin_index = raw_origin if _is_int(raw_origin) else None
        raw_payload = data.get("payload")
        payload = copy.deepcopy(raw_payload) if isinstance(raw_payload, dict) else {}
        return cls(
            seq=seq,
            address=str(data.get("address", "")),
            kind=kind,
            turn=turn,
            origin_index=origin_index,
            provenance=str(data.get("provenance", "")),
            payload=payload,
        )


class _RunLog:
    """Internal append-only fact ledger backing ``ConversationAgent`` state & checkpoints."""

    def __init__(
        self,
        header: _RunLogHeader,
        entries: list[_RunEntry] | None = None,
    ) -> None:
        self._header: _RunLogHeader = header
        self._entries: list[_RunEntry] = list(entries) if entries is not None else []

    # ------------------------------------------------------------------
    # Read-only properties
    # ------------------------------------------------------------------

    @property
    def header(self) -> _RunLogHeader:
        return self._header

    @property
    def cursor(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> tuple[_RunEntry, ...]:
        return tuple(self._entries)

    def with_skills_loaded(self, skills: Iterable[str]) -> None:
        """Monotonically record active skills on the frozen header."""
        incoming = {s for s in skills if isinstance(s, str) and s}
        if not incoming:
            return
        merged = tuple(sorted(set(self._header.skills_loaded) | incoming))
        if merged != self._header.skills_loaded:
            self._header = replace(self._header, skills_loaded=merged)

    # ------------------------------------------------------------------
    # Append operations (strictly append-only)
    # ------------------------------------------------------------------

    def _next_tool_call_index(self, turn: int | None) -> int:
        count = 0
        for e in self._entries:
            if (
                e.kind == "message"
                and e.turn == turn
                and e.payload.get("role") == MessageRole.TOOL.value
            ):
                count += 1
        return count + 1

    def _message_address(
        self,
        *,
        role: MessageRole,
        turn: int | None,
        call_index: int | None,
        seq: int,
    ) -> str:
        if role == MessageRole.SYSTEM and turn is None:
            return "sys"
        if role == MessageRole.TOOL:
            idx = call_index if call_index is not None else self._next_tool_call_index(turn)
            if turn is not None:
                return f"t{turn}#c{idx}"
            return f"c{idx}"
        if turn is not None:
            return f"t{turn}"
        if role == MessageRole.USER:
            return "user"
        return f"m{seq}"

    def append_message(
        self,
        msg: Message,
        *,
        turn: int | None = None,
        call_index: int | None = None,
        origin_index: int | None = None,
    ) -> _RunEntry:
        """Append one ``Message`` fact losslessly into the ledger."""
        seq = len(self._entries)
        eff_turn = turn if turn is not None else msg._turn
        eff_origin = origin_index if origin_index is not None else msg._origin_index

        payload = serialize_single_message(msg)
        if eff_turn is not None and "_turn" not in payload:
            payload["_turn"] = eff_turn
        if eff_origin is not None and "_origin_index" not in payload:
            payload["_origin_index"] = eff_origin

        address = self._message_address(
            role=msg.role,
            turn=eff_turn,
            call_index=call_index,
            seq=seq,
        )
        entry = _RunEntry(
            seq=seq,
            address=address,
            kind="message",
            turn=eff_turn,
            origin_index=eff_origin,
            provenance=_ROLE_TO_PROVENANCE.get(msg.role, str(msg.role.value)),
            payload=copy.deepcopy(payload),
        )
        self._entries.append(entry)
        return entry

    def append_pin(
        self,
        entry_dict: dict[str, Any],
        *,
        turn: int | None = None,
    ) -> _RunEntry:
        """Append a cognitive ``pin`` fact into the ledger."""
        seq = len(self._entries)
        payload = copy.deepcopy(entry_dict)
        pin_id = str(payload.get("pin_id", ""))
        eff_turn = turn
        if eff_turn is None:
            created_turn = payload.get("created_turn")
            if _is_int(created_turn) and created_turn >= 1:
                eff_turn = created_turn
        address = f"pin:{pin_id}" if pin_id else f"pin:seq{seq}"
        entry = _RunEntry(
            seq=seq,
            address=address,
            kind="pin",
            turn=eff_turn,
            origin_index=None,
            provenance="cognitive",
            payload=payload,
        )
        self._entries.append(entry)
        return entry

    def append_unpin(
        self,
        pin_id: str,
        *,
        turn: int | None = None,
    ) -> _RunEntry:
        """Append a cognitive ``unpin`` fact into the ledger."""
        seq = len(self._entries)
        entry = _RunEntry(
            seq=seq,
            address=f"unpin:{pin_id}",
            kind="unpin",
            turn=turn,
            origin_index=None,
            provenance="cognitive",
            payload={"pin_id": pin_id},
        )
        self._entries.append(entry)
        return entry

    def append_compaction(
        self,
        compactions_state: dict[str, Any],
        *,
        turn: int | None = None,
    ) -> _RunEntry:
        """Append a committed compaction state snapshot into the ledger."""
        seq = len(self._entries)
        address = f"compact:t{turn}" if turn is not None else f"compact:seq{seq}"
        entry = _RunEntry(
            seq=seq,
            address=address,
            kind="compaction",
            turn=turn,
            origin_index=None,
            provenance="runtime",
            payload=copy.deepcopy(compactions_state),
        )
        self._entries.append(entry)
        return entry

    def sync_from_messages(self, messages: list[Message]) -> int:
        """Idempotently append any messages beyond already-logged message count."""
        already_logged = sum(1 for e in self._entries if e.kind == "message")
        if len(messages) <= already_logged:
            return 0
        added = 0
        for idx in range(already_logged, len(messages)):
            msg = messages[idx]
            self.append_message(
                msg,
                turn=msg._turn,
                origin_index=msg._origin_index,
            )
            added += 1
        return added

    def sync_pin_state(
        self,
        pin_state: PinState,
        *,
        turn: int | None = None,
    ) -> int:
        """Idempotently reconcile ``pin_state`` delta into append-only pin/unpin entries."""
        projected = self.project_pin_state()
        current_ids = {e.pin_id for e in pin_state.entries}
        projected_ids = {e.pin_id for e in projected.entries}
        added = 0
        for p in projected.entries:
            if p.pin_id not in current_ids:
                self.append_unpin(p.pin_id, turn=turn)
                added += 1
        for c in pin_state.entries:
            if c.pin_id not in projected_ids:
                self.append_pin(c.model_dump(mode="json"), turn=turn)
                added += 1
        return added

    def sync_compactions(
        self,
        compactions_state: dict[str, Any],
        *,
        turn: int | None = None,
    ) -> bool:
        """Idempotently record a compaction state change into the ledger."""
        projected = self.project_compactions()
        if _is_empty_compaction(projected) and _is_empty_compaction(compactions_state):
            return False
        if projected == compactions_state:
            return False
        self.append_compaction(compactions_state, turn=turn)
        return True

    # ------------------------------------------------------------------
    # Pure projections (NEVER mutate self._entries)
    # ------------------------------------------------------------------

    def project_messages(self) -> list[Message]:
        """Reconstruct exact ``Message`` list with private metadata preserved."""
        out: list[Message] = []
        for entry in self._entries:
            if entry.kind != "message":
                continue
            msg = deserialize_single_message(entry.payload)
            if msg._turn is None and entry.turn is not None:
                msg._turn = entry.turn
            if msg._origin_index is None and entry.origin_index is not None:
                msg._origin_index = entry.origin_index
            out.append(msg)
        return out

    def project_pin_state(self) -> PinState:
        """Fold ``pin`` and ``unpin`` entries strictly in append order."""
        state = PinState()
        for entry in self._entries:
            if entry.kind == "pin":
                try:
                    pin_entry = PinEntry.model_validate(entry.payload)
                except ValueError:
                    continue
                if (
                    state.find_by_id(pin_entry.pin_id) is None
                    and state.find_by_hash(pin_entry.content_hash) is None
                ):
                    state.add(pin_entry)
            elif entry.kind == "unpin":
                pin_id = entry.payload.get("pin_id")
                if isinstance(pin_id, str) and pin_id:
                    state.remove(pin_id)
        return state

    def project_turn_log(self) -> dict[int, list[dict[str, Any]]]:
        """Derive per-turn recall message dicts, substituting ``_verbatim_content``."""
        turns: dict[int, list[dict[str, Any]]] = {}
        for entry in self._entries:
            if entry.kind != "message":
                continue
            raw_turn = entry.turn if entry.turn is not None else entry.payload.get("_turn")
            if not (_is_int(raw_turn) and raw_turn >= 1):
                continue
            msg = deserialize_single_message(entry.payload)
            d: dict[str, Any] = msg.model_dump(mode="json")
            if msg._verbatim_content is not None:
                d["content"] = msg._verbatim_content
            turns.setdefault(raw_turn, []).append(d)
        return turns

    def max_turn(self) -> int:
        """Return the highest 1-indexed turn number recorded on any message entry (0 if none)."""
        highest = 0
        for entry in self._entries:
            if entry.kind != "message":
                continue
            raw_turn = entry.turn if entry.turn is not None else entry.payload.get("_turn")
            if _is_int(raw_turn) and raw_turn > highest:
                highest = raw_turn
        return highest

    def project_turn_messages(self, turn: int) -> list[dict[str, Any]]:
        """Derive recall message dicts for a single 1-indexed ``turn`` directly from the ledger."""
        if turn < 1:
            return []
        out: list[dict[str, Any]] = []
        for entry in self._entries:
            if entry.kind != "message":
                continue
            raw_turn = entry.turn if entry.turn is not None else entry.payload.get("_turn")
            if raw_turn != turn:
                continue
            msg = deserialize_single_message(entry.payload)
            d: dict[str, Any] = msg.model_dump(mode="json")
            if msg._verbatim_content is not None:
                d["content"] = msg._verbatim_content
            out.append(d)
        return out

    def projected_serialized_messages(self) -> list[dict[str, Any]]:
        """Return lossless serialized message dicts matching ``serialize_messages(project_messages())``."""
        return [serialize_single_message(m) for m in self.project_messages()]

    def project_compactions(self) -> dict[str, Any] | None:
        """Return a deep copy of the latest ``compaction`` entry payload, or ``None``."""
        for entry in reversed(self._entries):
            if entry.kind == "compaction":
                return copy.deepcopy(entry.payload)
        return None

    # ------------------------------------------------------------------
    # Checkpoint serialization & legacy compatibility
    # ------------------------------------------------------------------

    def to_checkpoint_dict(self) -> dict[str, Any]:
        """Serialize the complete ledger to a JSON-safe checkpoint dict."""
        return {
            "version": 1,
            "header": self._header.to_dict(),
            "cursor": len(self._entries),
            "entries": [e.to_dict() for e in self._entries],
        }

    @classmethod
    def from_checkpoint_dict(cls, data: dict[str, Any]) -> _RunLog:
        """Reconstruct a ``_RunLog`` from ``to_checkpoint_dict()`` output."""
        raw_header = data.get("header")
        header = (
            _RunLogHeader.from_dict(raw_header)
            if isinstance(raw_header, dict)
            else _RunLogHeader(run_id="")
        )
        raw_entries = data.get("entries")
        entries: list[_RunEntry] = []
        if isinstance(raw_entries, list):
            for item in raw_entries:
                if isinstance(item, dict):
                    entries.append(_RunEntry.from_dict(item))
        return cls(header=header, entries=entries)

    @classmethod
    def from_legacy_state(cls, saved_state: AgentState) -> _RunLog:
        """Reconstruct a valid ``_RunLog`` from a v1.3/v1.4 checkpoint without ``_arcana_run_log``."""
        wm = saved_state.working_memory if isinstance(saved_state.working_memory, dict) else {}
        raw_cfg = wm.get("_arcana_run_config")
        cfg = raw_cfg if isinstance(raw_cfg, dict) else {}

        raw_tools = cfg.get("tools")
        tools_bound = (
            tuple(sorted(t for t in raw_tools if isinstance(t, str)))
            if isinstance(raw_tools, (list, tuple))
            else ()
        )
        raw_skills = cfg.get("skills")
        skills_loaded = (
            tuple(sorted(s for s in raw_skills if isinstance(s, str)))
            if isinstance(raw_skills, (list, tuple))
            else ()
        )
        sys_prompt = cfg.get("system_prompt")
        resp_schema = cfg.get("response_format_schema")
        digest = (
            compute_config_digest(
                system_prompt=sys_prompt if isinstance(sys_prompt, str) else "",
                response_format_schema=resp_schema if isinstance(resp_schema, dict) else None,
            )
            if cfg
            else ""
        )

        header = _RunLogHeader(
            run_id=saved_state.run_id,
            provider=str(cfg.get("provider", "")),
            model_id=str(cfg.get("model_id", "")),
            tools_bound=tools_bound,
            skills_loaded=skills_loaded,
            config_digest=digest,
        )
        log = cls(header=header)

        # 1. Messages (preserving _turn, _origin_index, _tool_success, _verbatim_content)
        messages = [deserialize_single_message(m) for m in saved_state.messages]
        log.sync_from_messages(messages)

        # 2. Legacy PinState
        raw_pins = wm.get("_arcana_pins")
        if isinstance(raw_pins, dict):
            try:
                pin_state = PinState.model_validate(raw_pins)
            except ValueError:
                pin_state = PinState()
            for pin_entry in pin_state.entries:
                log.append_pin(
                    pin_entry.model_dump(mode="json"),
                    turn=pin_entry.created_turn if pin_entry.created_turn >= 1 else None,
                )

        # 3. Legacy CompactionOp state
        raw_compactions = wm.get("_arcana_compactions")
        if isinstance(raw_compactions, dict) and not _is_empty_compaction(raw_compactions):
            log.append_compaction(
                raw_compactions,
                turn=saved_state.current_step if saved_state.current_step >= 1 else None,
            )

        return log
