"""Pytest configuration and fixtures for Arcana tests."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture(autouse=True)
def _isolate_default_persistence_dirs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redirect default ``./checkpoints`` and ``./traces`` writes into ``tmp_path``.

    Tests that pass an explicit directory keep their custom path; tests that
    rely on the default relative path (e.g. legacy ``Agent()`` or ``StateManager()``)
    are isolated so running pytest never pollutes the repository working tree.
    """
    from arcana.runtime.state_manager import StateManager
    from arcana.trace.writer import TraceWriter

    orig_sm_init = StateManager.__init__
    orig_tw_init = TraceWriter.__init__

    def _isolated_sm_init(
        self: StateManager,
        *,
        trace_writer: Any = None,
        config: Any = None,
        checkpoint_dir: str | Path = "./checkpoints",
        storage: Any = None,
    ) -> None:
        resolved: str | Path = (
            tmp_path / "checkpoints"
            if str(checkpoint_dir) in ("./checkpoints", "checkpoints")
            else checkpoint_dir
        )
        orig_sm_init(
            self,
            trace_writer=trace_writer,
            config=config,
            checkpoint_dir=resolved,
            storage=storage,
        )

    def _isolated_tw_init(
        self: TraceWriter,
        trace_dir: str | Path = "./traces",
        *args: Any,
        **kwargs: Any,
    ) -> None:
        resolved: str | Path = (
            tmp_path / "traces"
            if str(trace_dir) in ("./traces", "traces")
            else trace_dir
        )
        orig_tw_init(self, resolved, *args, **kwargs)

    monkeypatch.setattr(StateManager, "__init__", _isolated_sm_init)
    monkeypatch.setattr(TraceWriter, "__init__", _isolated_tw_init)


@pytest.fixture
def temp_trace_dir() -> Iterator[Path]:
    """Create a temporary directory for trace files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_run_id() -> str:
    """Provide a sample run ID for testing."""
    return "test-run-001"
