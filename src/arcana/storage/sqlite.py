"""SQLite-backed persistent storage backend (zero external dependencies).

Uses Python's built-in ``sqlite3`` module with WAL journal mode and a
``threading.Lock`` + ``asyncio.to_thread`` bridge so async runtimes can persist
traces, checkpoints, and key-value state across process restarts without
requiring external database drivers.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from arcana.storage.base import StorageBackend

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS trace_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    event_type TEXT,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_trace_events_run
    ON trace_events (run_id, id);
CREATE INDEX IF NOT EXISTS idx_trace_events_run_type
    ON trace_events (run_id, event_type, id);

CREATE TABLE IF NOT EXISTS checkpoints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_checkpoints_run
    ON checkpoints (run_id, id);
CREATE INDEX IF NOT EXISTS idx_checkpoints_run_step
    ON checkpoints (run_id, step_id, id);

CREATE TABLE IF NOT EXISTS kv_store (
    namespace TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    PRIMARY KEY (namespace, key)
);
"""


class SQLiteStorageBackend(StorageBackend):
    """Persistent :class:`StorageBackend` backed by a local SQLite database.

    Supports both file paths (durable across restarts) and ``":memory:"``.
    All SQLite operations run serialized behind a lock inside worker threads
    via :func:`asyncio.to_thread`, keeping the event loop non-blocking.
    """

    def __init__(self, db_path: str | Path = "./arcana.db") -> None:
        self._db_path = str(db_path)
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._closed: bool = False

    @property
    def db_path(self) -> str:
        return self._db_path

    def _ensure_conn_sync(self) -> sqlite3.Connection:
        if self._closed:
            raise RuntimeError("SQLiteStorageBackend is closed.")
        if self._conn is None:
            if self._db_path != ":memory:":
                Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self._db_path, check_same_thread=False)
            if self._db_path != ":memory:":
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
            conn.executescript(_SCHEMA_SQL)
            conn.commit()
            self._conn = conn
        return self._conn

    async def initialize(self) -> None:
        """Open the SQLite database and create tables if missing."""

        def _init() -> None:
            with self._lock:
                self._ensure_conn_sync()

        await asyncio.to_thread(_init)

    async def close(self) -> None:
        """Close the underlying SQLite connection."""

        def _close() -> None:
            with self._lock:
                self._closed = True
                if self._conn is not None:
                    self._conn.close()
                    self._conn = None

        await asyncio.to_thread(_close)

    async def __aenter__(self) -> SQLiteStorageBackend:
        await self.initialize()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.close()

    # ── Trace Events ─────────────────────────────────────────

    async def store_trace_event(self, run_id: str, event: dict[str, Any]) -> None:
        event_type = event.get("event_type")
        event_type_str = str(event_type) if event_type is not None else None
        payload = json.dumps(event, ensure_ascii=False, default=str)

        def _insert() -> None:
            with self._lock:
                conn = self._ensure_conn_sync()
                conn.execute(
                    "INSERT INTO trace_events (run_id, event_type, payload) VALUES (?, ?, ?)",
                    (run_id, event_type_str, payload),
                )
                conn.commit()

        await asyncio.to_thread(_insert)

    async def get_trace_events(
        self,
        run_id: str,
        *,
        event_type: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        def _query() -> list[dict[str, Any]]:
            with self._lock:
                conn = self._ensure_conn_sync()
                sql = "SELECT payload FROM trace_events WHERE run_id = ?"
                params: list[Any] = [run_id]
                if event_type is not None:
                    sql += " AND event_type = ?"
                    params.append(event_type)
                sql += " ORDER BY id ASC"
                if limit is not None:
                    sql += " LIMIT ?"
                    params.append(limit)
                rows = conn.execute(sql, params).fetchall()
                return [json.loads(row[0]) for row in rows]

        return await asyncio.to_thread(_query)

    # ── Checkpoints ──────────────────────────────────────────

    async def store_checkpoint(
        self, run_id: str, step_id: str, state: dict[str, Any]
    ) -> None:
        payload = json.dumps(state, ensure_ascii=False, default=str)

        def _insert() -> None:
            with self._lock:
                conn = self._ensure_conn_sync()
                conn.execute(
                    "INSERT INTO checkpoints (run_id, step_id, payload) VALUES (?, ?, ?)",
                    (run_id, step_id, payload),
                )
                conn.commit()

        await asyncio.to_thread(_insert)

    async def get_latest_checkpoint(self, run_id: str) -> dict[str, Any] | None:
        def _query() -> dict[str, Any] | None:
            with self._lock:
                conn = self._ensure_conn_sync()
                row = conn.execute(
                    "SELECT step_id, payload FROM checkpoints WHERE run_id = ? "
                    "ORDER BY id DESC LIMIT 1",
                    (run_id,),
                ).fetchone()
                if row is None:
                    return None
                step_id, raw = row
                state: dict[str, Any] = json.loads(raw)
                return {"step_id": step_id, **state}

        return await asyncio.to_thread(_query)

    async def get_checkpoint(
        self, run_id: str, step_id: str
    ) -> dict[str, Any] | None:
        """Retrieve a specific checkpoint by ``(run_id, step_id)``."""

        def _query() -> dict[str, Any] | None:
            with self._lock:
                conn = self._ensure_conn_sync()
                row = conn.execute(
                    "SELECT step_id, payload FROM checkpoints "
                    "WHERE run_id = ? AND step_id = ? ORDER BY id DESC LIMIT 1",
                    (run_id, step_id),
                ).fetchone()
                if row is None:
                    return None
                found_step, raw = row
                state: dict[str, Any] = json.loads(raw)
                return {"step_id": found_step, **state}

        return await asyncio.to_thread(_query)

    async def list_checkpoints(self, run_id: str) -> list[dict[str, Any]]:
        """List all persisted checkpoints for ``run_id`` in chronological order."""

        def _query() -> list[dict[str, Any]]:
            with self._lock:
                conn = self._ensure_conn_sync()
                rows = conn.execute(
                    "SELECT step_id, payload FROM checkpoints WHERE run_id = ? "
                    "ORDER BY id ASC",
                    (run_id,),
                ).fetchall()
                return [
                    {"step_id": step_id, **json.loads(raw)} for step_id, raw in rows
                ]

        return await asyncio.to_thread(_query)

    # ── Key-Value ────────────────────────────────────────────

    async def put(self, namespace: str, key: str, value: Any) -> None:
        serialized = json.dumps(value, ensure_ascii=False, default=str)

        def _upsert() -> None:
            with self._lock:
                conn = self._ensure_conn_sync()
                conn.execute(
                    "INSERT INTO kv_store (namespace, key, value) VALUES (?, ?, ?) "
                    "ON CONFLICT(namespace, key) DO UPDATE SET value = excluded.value",
                    (namespace, key, serialized),
                )
                conn.commit()

        await asyncio.to_thread(_upsert)

    async def get(self, namespace: str, key: str) -> Any | None:
        def _query() -> Any | None:
            with self._lock:
                conn = self._ensure_conn_sync()
                row = conn.execute(
                    "SELECT value FROM kv_store WHERE namespace = ? AND key = ?",
                    (namespace, key),
                ).fetchone()
                if row is None:
                    return None
                return json.loads(row[0])

        return await asyncio.to_thread(_query)

    async def delete(self, namespace: str, key: str) -> bool:
        def _delete() -> bool:
            with self._lock:
                conn = self._ensure_conn_sync()
                cur = conn.execute(
                    "DELETE FROM kv_store WHERE namespace = ? AND key = ?",
                    (namespace, key),
                )
                conn.commit()
                return cur.rowcount > 0

        return await asyncio.to_thread(_delete)
