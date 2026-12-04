"""Tests for Constitution Chapter VI V1 engine deprecation and test isolation."""

from __future__ import annotations

import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

import arcana
from arcana.gateway.registry import ModelGatewayRegistry
from arcana.runtime.agent import Agent
from arcana.runtime.policies.adaptive import AdaptivePolicy
from arcana.runtime.reducers.default import DefaultReducer
from arcana.runtime.state_manager import StateManager
from arcana.runtime_core import Session


def test_session_adaptive_engine_emits_deprecation_warning() -> None:
    rt = arcana.Runtime(
        providers={"ollama": ""},
        config=arcana.RuntimeConfig(default_provider="ollama"),
    )
    with pytest.warns(DeprecationWarning, match="engine='conversation'"):
        Session(runtime=rt, engine="adaptive")


def test_v1_agent_emits_deprecation_warning() -> None:
    with pytest.warns(DeprecationWarning, match="ConversationAgent"):
        Agent(
            policy=AdaptivePolicy(),
            reducer=DefaultReducer(),
            gateway=ModelGatewayRegistry(),
        )


def test_v2_conversation_session_emits_no_deprecation_warning() -> None:
    rt = arcana.Runtime(
        providers={"ollama": ""},
        config=arcana.RuntimeConfig(default_provider="ollama"),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        Session(runtime=rt, engine="conversation")
    v1_warnings = [
        w for w in caught if "engine=" in str(w.message) or "V1 Agent" in str(w.message)
    ]
    assert not v1_warnings


def test_default_state_manager_isolated_from_repo_checkpoints(tmp_path: Path) -> None:
    """conftest.py must isolate default StateManager() away from ./checkpoints."""
    sm = StateManager()
    assert sm.checkpoint_dir.resolve() != Path("./checkpoints").resolve()
    assert str(tmp_path.resolve()) in str(sm.checkpoint_dir.resolve())


def test_v1_deprecation_warning_visible_by_default_in_user_main_script() -> None:
    """Python's default warning filter (no -W flags) MUST show the warning to __main__."""
    script = (
        "import asyncio, arcana\n"
        "rt = arcana.Runtime(\n"
        "    providers={'ollama': ''},\n"
        "    config=arcana.RuntimeConfig(default_provider='ollama'),\n"
        ")\n"
        "async def main():\n"
        "    async with rt.session(engine='adaptive'):\n"
        "        pass\n"
        "asyncio.run(main())\n"
    )
    env = dict(os.environ)
    env.pop("PYTHONWARNINGS", None)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "DeprecationWarning" in proc.stderr, f"stderr was: {proc.stderr!r}"
    assert "engine='conversation'" in proc.stderr
    assert "v2.0.0" in proc.stderr
