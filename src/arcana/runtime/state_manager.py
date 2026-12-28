"""StateManager - state transitions and checkpointing."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from arcana.contracts.state import AgentState, ExecutionStatus, StateSnapshot
from arcana.contracts.trace import EventType, TraceEvent
from arcana.runtime._run_log import _RunLog
from arcana.runtime.exceptions import HashVerificationError, StateTransitionError
from arcana.utils.hashing import canonical_hash, verify_hash

if TYPE_CHECKING:
    from arcana.contracts.runtime import RuntimeConfig
    from arcana.contracts.trace import TraceContext
    from arcana.storage.base import StorageBackend
    from arcana.trace.writer import TraceWriter


# Valid state transitions
VALID_TRANSITIONS: dict[ExecutionStatus, set[ExecutionStatus]] = {
    ExecutionStatus.PENDING: {ExecutionStatus.RUNNING},
    ExecutionStatus.RUNNING: {
        ExecutionStatus.PAUSED,
        ExecutionStatus.COMPLETED,
        ExecutionStatus.FAILED,
        ExecutionStatus.CANCELLED,
    },
    ExecutionStatus.PAUSED: {ExecutionStatus.RUNNING, ExecutionStatus.CANCELLED},
    ExecutionStatus.COMPLETED: set(),
    ExecutionStatus.FAILED: set(),
    ExecutionStatus.CANCELLED: set(),
}


class StateManager:
    """
    Manages agent state transitions and checkpointing.

    Responsibilities:
    - Validate and apply state transitions
    - Create and verify state snapshots
    - Persist checkpoints to storage
    """

    def __init__(
        self,
        *,
        trace_writer: TraceWriter | None = None,
        config: RuntimeConfig | None = None,
        checkpoint_dir: str | Path = "./checkpoints",
        storage: StorageBackend | None = None,
    ) -> None:
        """
        Initialize the state manager.

        Args:
            trace_writer: Optional trace writer for logging
            config: Runtime configuration
            checkpoint_dir: Directory for JSONL checkpoint storage (used when
                ``storage`` is None)
            storage: Optional :class:`StorageBackend` (e.g.
                :class:`SQLiteStorageBackend`) for durable checkpoint storage
        """
        self.trace_writer = trace_writer
        self.config = config
        self.checkpoint_dir = Path(checkpoint_dir)
        self.storage = storage
        # Per-run persisted _RunLog entries prefix for linear O(T) delta checkpointing.
        # Kept per StateManager instance so a fresh instance after restart always
        # begins with a self-contained base snapshot before emitting deltas.
        self._persisted_log_entries: dict[str, list[dict[str, Any]]] = {}

    def transition(
        self,
        state: AgentState,
        new_status: ExecutionStatus,
    ) -> AgentState:
        """
        Transition state to a new status.

        Args:
            state: Current state
            new_status: Target status

        Returns:
            Updated state

        Raises:
            StateTransitionError: If transition is invalid
        """
        valid_next = VALID_TRANSITIONS.get(state.status, set())
        if new_status not in valid_next:
            raise StateTransitionError(state.status.value, new_status.value)

        state.status = new_status
        return state

    async def checkpoint(
        self,
        state: AgentState,
        trace_ctx: TraceContext,
        reason: str = "step_complete",
    ) -> StateSnapshot:
        """
        Create a checkpoint of current state.

        Args:
            state: State to checkpoint
            trace_ctx: Trace context
            reason: Reason for checkpoint

        Returns:
            Created snapshot
        """
        # Compute state hash (excluding volatile fields)
        serializable = state.model_dump(exclude={"start_time", "elapsed_ms"})
        state_hash = canonical_hash(serializable)

        # Capture plan progress from working memory if present
        plan_progress: dict[str, object] = {}
        plan_data = state.working_memory.get("plan")
        if plan_data and isinstance(plan_data, dict):
            plan_progress = dict(plan_data)

        # Create snapshot
        snapshot = StateSnapshot(
            run_id=state.run_id,
            step_id=trace_ctx.new_step_id(),
            state_hash=state_hash,
            state=state,
            checkpoint_reason=reason,
            plan_progress=plan_progress,
            is_resumable=state.status
            in {
                ExecutionStatus.RUNNING,
                ExecutionStatus.PAUSED,
            },
        )

        # Persist to storage
        await self._persist_snapshot(snapshot)

        # Log checkpoint event
        if self.trace_writer:
            event = TraceEvent(
                run_id=state.run_id,
                task_id=state.task_id,
                step_id=snapshot.step_id,
                agent_name="state_manager",
                event_type=EventType.CHECKPOINT,
                state_after_hash=state_hash,
                metadata={"checkpoint_reason": reason},
            )
            self.trace_writer.write(event)

        return snapshot

    async def load_snapshot(
        self,
        run_id: str,
        step_id: str | None = None,
    ) -> StateSnapshot | None:
        """
        Load a snapshot from storage.

        Args:
            run_id: Run ID
            step_id: Optional specific step ID (latest if None)

        Returns:
            Loaded snapshot or None if not found
        """
        if self.storage is not None:
            list_ckpts = getattr(self.storage, "list_checkpoints", None)
            if step_id is not None:
                if hasattr(self.storage, "get_checkpoint"):
                    raw = await self.storage.get_checkpoint(run_id, step_id)
                    if raw is None:
                        return None
                    if self._record_needs_chain(raw) and callable(list_ckpts):
                        raws = await list_ckpts(run_id)
                        return self._decode_target_record(
                            raws, step_id=step_id, expected_run_id=run_id
                        )
                    return self._decode_single_record(raw, expected_run_id=run_id)
                if callable(list_ckpts):
                    raws = await list_ckpts(run_id)
                    return self._decode_target_record(
                        raws, step_id=step_id, expected_run_id=run_id
                    )
                return None
            raw_latest = await self.storage.get_latest_checkpoint(run_id)
            if raw_latest is None:
                return None
            if self._record_needs_chain(raw_latest) and callable(list_ckpts):
                raws = await list_ckpts(run_id)
                return self._decode_target_record(
                    raws, step_id=None, expected_run_id=run_id
                )
            return self._decode_single_record(raw_latest, expected_run_id=run_id)

        checkpoint_file = self._get_checkpoint_file(run_id)
        if not checkpoint_file.exists():
            return None

        raw_records = self._read_raw_jsonl_records(checkpoint_file)
        if not raw_records:
            return None
        return self._decode_target_record(
            raw_records, step_id=step_id, expected_run_id=run_id
        )

    async def list_checkpoints(self, run_id: str) -> list[StateSnapshot]:
        """
        List all checkpoints for a run.

        Args:
            run_id: Run ID to list checkpoints for

        Returns:
            List of snapshots ordered by creation time
        """
        if self.storage is not None:
            if hasattr(self.storage, "list_checkpoints"):
                raws = await self.storage.list_checkpoints(run_id)
                return self._decode_snapshot_records(raws)
            latest = await self.storage.get_latest_checkpoint(run_id)
            return [self._decode_single_record(latest)] if latest is not None else []

        checkpoint_file = self._get_checkpoint_file(run_id)
        if not checkpoint_file.exists():
            return []

        return self._read_checkpoints(checkpoint_file)

    def verify_snapshot(self, snapshot: StateSnapshot) -> bool:
        """
        Verify snapshot integrity.

        Args:
            snapshot: Snapshot to verify

        Returns:
            True if valid

        Raises:
            HashVerificationError: If verification fails
        """
        serializable = snapshot.state.model_dump(exclude={"start_time", "elapsed_ms"})
        if not verify_hash(serializable, snapshot.state_hash):
            actual = canonical_hash(serializable)
            raise HashVerificationError(
                expected=snapshot.state_hash,
                actual=actual,
                run_id=snapshot.run_id,
            )
        return True

    def _supports_delta_persistence(self) -> bool:
        return self.storage is None or hasattr(self.storage, "list_checkpoints")

    def _encode_snapshot_for_storage(
        self, snapshot: StateSnapshot
    ) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
        """Encode ``snapshot`` for storage without mutating persisted cache yet.

        Returns ``(encoded_record, entries_to_commit_on_success)`` so a failed
        storage write never advances ``_persisted_log_entries``.
        """
        record: dict[str, Any] = snapshot.model_dump(mode="json")
        state_dict = record.get("state")
        if not isinstance(state_dict, dict):
            return record, None
        wm = state_dict.get("working_memory")
        if not isinstance(wm, dict):
            return record, None
        raw_log = wm.get("_arcana_run_log")
        if not (
            isinstance(raw_log, dict)
            and isinstance(raw_log.get("entries"), list)
        ):
            return record, None

        encoding: dict[str, Any] = {"version": 2}
        entries: list[dict[str, Any]] = raw_log["entries"]
        # Snapshot fresh entries list for post-write commit (model_dump already
        # produced freshly allocated dicts — no extra deepcopy needed).
        entries_for_cache: list[dict[str, Any]] | None = None

        if self._supports_delta_persistence():
            entries_for_cache = list(entries)
            prev_entries = self._persisted_log_entries.get(snapshot.run_id)
            if (
                prev_entries is not None
                and len(entries) >= len(prev_entries)
                and entries[: len(prev_entries)] == prev_entries
            ):
                base_cursor = len(prev_entries)
                delta_entries = entries[base_cursor:]
                run_log = _RunLog.from_checkpoint_dict(raw_log)
                raw_msgs = state_dict.get("messages")
                if isinstance(raw_msgs, list) and raw_msgs == run_log.projected_serialized_messages():
                    state_dict["messages"] = []
                    encoding["messages_from_run_log"] = True
                wm["_arcana_run_log"] = {
                    "version": 2,
                    "delta": True,
                    "base_cursor": base_cursor,
                    "cursor": len(entries),
                    "header": raw_log.get("header", {}),
                    "entries_delta": delta_entries,
                }
                encoding["run_log_delta"] = True

        if len(encoding) > 1:
            record["_arcana_checkpoint_encoding"] = encoding
        return record, entries_for_cache

    @staticmethod
    def _record_needs_chain(raw: dict[str, Any]) -> bool:
        enc = raw.get("_arcana_checkpoint_encoding")
        if isinstance(enc, dict) and enc.get("run_log_delta"):
            return True
        state_dict = raw.get("state")
        if isinstance(state_dict, dict):
            wm = state_dict.get("working_memory")
            if isinstance(wm, dict):
                raw_log = wm.get("_arcana_run_log")
                if isinstance(raw_log, dict) and raw_log.get("delta") is True:
                    return True
        return False

    @classmethod
    def _decode_single_record(
        cls, raw: dict[str, Any], *, expected_run_id: str | None = None
    ) -> StateSnapshot:
        snap = cls._decode_target_record(
            [raw], step_id=None, expected_run_id=expected_run_id
        )
        if snap is None:
            snap = StateSnapshot.model_validate(raw)
        return snap

    @staticmethod
    def _apply_record_to_accumulator(
        raw: dict[str, Any],
        accumulated_entries: list[dict[str, Any]] | None,
        *,
        materialize_item: bool,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]] | None, bool]:
        """Advance ``accumulated_entries`` in-place across ``raw``; optionally materialize full dict.

        Returns ``(materialized_dict_or_None, next_accumulated_entries, delta_broken)``.
        """
        enc = raw.get("_arcana_checkpoint_encoding")
        enc_dict = enc if isinstance(enc, dict) else {}
        state_dict = raw.get("state")
        raw_log = (
            state_dict.get("working_memory", {}).get("_arcana_run_log")
            if isinstance(state_dict, dict)
            and isinstance(state_dict.get("working_memory"), dict)
            else None
        )

        delta_broken = False
        next_entries = accumulated_entries

        if isinstance(raw_log, dict):
            if raw_log.get("delta") is True:
                base_cursor = raw_log.get("base_cursor", 0)
                delta_entries = raw_log.get("entries_delta")
                if (
                    accumulated_entries is not None
                    and isinstance(base_cursor, int)
                    and not isinstance(base_cursor, bool)
                    and 0 <= base_cursor <= len(accumulated_entries)
                    and isinstance(delta_entries, list)
                ):
                    if base_cursor == len(accumulated_entries):
                        accumulated_entries.extend(delta_entries)
                        next_entries = accumulated_entries
                    else:
                        del accumulated_entries[base_cursor:]
                        accumulated_entries.extend(delta_entries)
                        next_entries = accumulated_entries
                else:
                    delta_broken = True
            elif isinstance(raw_log.get("entries"), list):
                next_entries = list(raw_log["entries"])

        if not materialize_item:
            return None, next_entries, delta_broken

        item = copy.deepcopy(raw)
        item.pop("_arcana_checkpoint_encoding", None)
        item_state = item.get("state")
        if isinstance(item_state, dict):
            item_wm = item_state.get("working_memory")
            if isinstance(item_wm, dict):
                item_log = item_wm.get("_arcana_run_log")
                if isinstance(item_log, dict) and item_log.get("delta") is True:
                    if not delta_broken and next_entries is not None:
                        item_wm["_arcana_run_log"] = {
                            "version": 1,
                            "header": item_log.get("header", {}),
                            "cursor": len(next_entries),
                            "entries": copy.deepcopy(next_entries),
                        }
                reconstructed_log = item_wm.get("_arcana_run_log")
                if (
                    enc_dict.get("messages_from_run_log")
                    and isinstance(reconstructed_log, dict)
                    and isinstance(reconstructed_log.get("entries"), list)
                ):
                    log_obj = _RunLog.from_checkpoint_dict(reconstructed_log)
                    item_state["messages"] = log_obj.projected_serialized_messages()
        return item, next_entries, delta_broken

    @classmethod
    def _decode_target_record(
        cls,
        records: list[dict[str, Any]],
        *,
        step_id: str | None,
        expected_run_id: str | None = None,
    ) -> StateSnapshot | None:
        """Linear O(T) reconstruction validating ONLY the requested target snapshot."""
        if not records:
            return None
        target_idx: int | None = None
        if step_id is None:
            target_idx = len(records) - 1
        else:
            for idx, rec in enumerate(records):
                if isinstance(rec, dict) and rec.get("step_id") == step_id:
                    target_idx = idx
                    break
        if target_idx is None:
            return None

        accumulated: list[dict[str, Any]] | None = None
        for idx in range(target_idx + 1):
            rec = records[idx]
            is_target = idx == target_idx
            if not isinstance(rec, dict) or rec.get("_corrupt_record") is True:
                if is_target:
                    raise HashVerificationError(
                        expected="valid_checkpoint_record",
                        actual="corrupt_terminal_record",
                        run_id=expected_run_id or "",
                    )
                continue
            item, accumulated, delta_broken = cls._apply_record_to_accumulator(
                rec,
                accumulated,
                materialize_item=is_target,
            )
            if is_target:
                assert item is not None
                if delta_broken:
                    raise HashVerificationError(
                        expected=str(rec.get("state_hash", "")),
                        actual="broken_delta_chain",
                        run_id=expected_run_id or str(rec.get("run_id", "")),
                    )
                try:
                    snap = StateSnapshot.model_validate(item)
                except ValueError as exc:
                    raise HashVerificationError(
                        expected=str(rec.get("state_hash", "")),
                        actual="invalid_snapshot_record",
                        run_id=expected_run_id or str(rec.get("run_id", "")),
                    ) from exc
                if expected_run_id is not None and (
                    snap.run_id != expected_run_id or snap.state.run_id != expected_run_id
                ):
                    raise HashVerificationError(
                        expected=expected_run_id,
                        actual=f"run_id_mismatch:{snap.run_id}/{snap.state.run_id}",
                        run_id=expected_run_id,
                    )
                return snap
        return None

    @classmethod
    def _decode_snapshot_records(
        cls,
        records: list[dict[str, Any]],
        *,
        strict_last: bool = False,
    ) -> list[StateSnapshot]:
        """Materialize all ``StateSnapshot`` objects from base + delta records."""
        snapshots: list[StateSnapshot] = []
        accumulated: list[dict[str, Any]] | None = None
        last_idx = len(records) - 1

        for idx, raw in enumerate(records):
            if not isinstance(raw, dict):
                continue
            item, accumulated, delta_broken = cls._apply_record_to_accumulator(
                raw,
                accumulated,
                materialize_item=True,
            )
            assert item is not None
            if delta_broken:
                if strict_last and idx == last_idx:
                    raise HashVerificationError(
                        expected=str(raw.get("state_hash", "")),
                        actual="broken_delta_chain",
                        run_id=str(raw.get("run_id", "")),
                    )
                continue
            try:
                snapshots.append(StateSnapshot.model_validate(item))
            except ValueError as exc:
                if strict_last and idx == last_idx:
                    raise HashVerificationError(
                        expected=str(raw.get("state_hash", "")),
                        actual=f"invalid_snapshot:{exc}",
                        run_id=str(raw.get("run_id", "")),
                    ) from exc
                continue

        return snapshots

    async def _persist_snapshot(self, snapshot: StateSnapshot) -> None:
        """Persist snapshot to storage; commit delta prefix cache ONLY after write succeeds."""
        encoded, entries_for_cache = self._encode_snapshot_for_storage(snapshot)
        if self.storage is not None:
            await self.storage.store_checkpoint(
                snapshot.run_id,
                snapshot.step_id,
                encoded,
            )
            if entries_for_cache is not None:
                self._persisted_log_entries[snapshot.run_id] = entries_for_cache
            return

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_file = self._get_checkpoint_file(snapshot.run_id)

        # Ensure clean newline separation even if an earlier write was torn mid-line.
        prefix = ""
        if checkpoint_file.exists() and checkpoint_file.stat().st_size > 0:
            with open(checkpoint_file, "rb") as rf:
                rf.seek(-1, 2)
                if rf.read(1) != b"\n":
                    prefix = "\n"

        # Append compact JSONL record (base or delta)
        with open(checkpoint_file, "a", encoding="utf-8") as f:
            f.write(prefix + json.dumps(encoded, ensure_ascii=False, default=str) + "\n")

        if entries_for_cache is not None:
            self._persisted_log_entries[snapshot.run_id] = entries_for_cache

    def _get_checkpoint_file(self, run_id: str) -> Path:
        """Get checkpoint file path for a run."""
        return self.checkpoint_dir / f"{run_id}.checkpoints.jsonl"

    @staticmethod
    def _read_raw_jsonl_records(path: Path) -> list[dict[str, Any]]:
        """Read JSONL checkpoint lines tolerating UTF-8 corruption on non-terminal lines."""
        raw_records: list[dict[str, Any]] = []
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = [line.strip() for line in f if line.strip()]
        for idx, line in enumerate(lines):
            try:
                data = json.loads(line)
                if isinstance(data, dict):
                    raw_records.append(data)
                elif idx == len(lines) - 1:
                    raw_records.append({"_corrupt_record": True})
            except (json.JSONDecodeError, ValueError):
                if idx == len(lines) - 1 and raw_records:
                    # Preserve a malformed sentinel so load_snapshot fails closed
                    # rather than silently rolling back to an earlier PAUSED state.
                    raw_records.append({"_corrupt_record": True})
                continue
        return raw_records

    def _read_checkpoints(self, path: Path) -> list[StateSnapshot]:
        """Read and materialize all checkpoints from JSONL file."""
        return self._decode_snapshot_records(self._read_raw_jsonl_records(path))
