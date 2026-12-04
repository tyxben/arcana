"""Tests for Phase 4 DX & offline evolution CLI commands (v1.3.0)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from typer.testing import CliRunner

from arcana.cli.main import app
from arcana.contracts.trace import EventType, ToolCallRecord, TraceEvent
from arcana.trace.writer import TraceWriter

runner = CliRunner()


def _seed_trace(trace_dir: Path, run_id: str, *, bundle_id: str | None = None, secret: bool = False) -> None:
    writer = TraceWriter(trace_dir=trace_dir)
    base_meta = {"bundle_id": bundle_id, "source_agent": "worker"} if bundle_id else {}
    writer.write(
        TraceEvent(
            run_id=run_id,
            step_id="t1",
            event_type=EventType.TURN,
            metadata={**base_meta, "step": 1},
        )
    )
    llm_meta = {**base_meta, "provider": "deepseek"}
    if secret:
        llm_meta["debug_header"] = "Bearer secret_token_1234567890abcdef"
        llm_meta["api_key"] = "sk-proj-supersecretkey123456789"
    writer.write(
        TraceEvent(
            run_id=run_id,
            step_id="s1",
            parent_step_id="t1",
            event_type=EventType.LLM_CALL,
            model="deepseek-chat",
            metadata=llm_meta,
        )
    )
    writer.write(
        TraceEvent(
            run_id=run_id,
            step_id="s2",
            parent_step_id="t1",
            event_type=EventType.TOOL_CALL,
            tool_call=ToolCallRecord(
                name="read_file",
                args_digest="abc123",
                side_effect="read",
            ),
            metadata=base_meta,
        )
    )


def test_doctor_json_never_leaks_api_key_values(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-NEVERPRINTTHISVALUE123456")
    result = runner.invoke(
        app,
        ["doctor", "--dir", str(tmp_path / "traces"), "--json"],
    )
    assert result.exit_code == 0, result.output
    assert "NEVERPRINTTHISVALUE" not in result.output
    data = json.loads(result.output)
    assert data["providers"]["openai"] is True
    assert "arcana_version" in data


def test_doctor_handles_missing_parent_namespace_for_dotted_extra(
    tmp_path: Path, monkeypatch
) -> None:
    """importlib.util.find_spec('google.genai') raises ModuleNotFoundError when 'google' is absent."""
    import importlib.util

    def _fake_find_spec(name: str, package: str | None = None):
        if "." in name:
            parent = name.split(".", 1)[0]
            raise ModuleNotFoundError(f"No module named {parent!r}", name=parent)
        return None

    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)
    result = runner.invoke(
        app,
        ["doctor", "--dir", str(tmp_path / "traces"), "--json"],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["optional_extras"]["gemini (google-genai)"] is False
    assert all(installed is False for installed in data["optional_extras"].values())


def test_trace_timeline_json_and_filter(tmp_path: Path) -> None:
    trace_dir = tmp_path / "traces"
    _seed_trace(trace_dir, "run-tl-1", bundle_id="b-1")

    res = runner.invoke(
        app,
        ["trace", "timeline", "run-tl-1", "--dir", str(trace_dir), "--json"],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["run_id"] == "run-tl-1"
    assert payload["event_count"] == 3
    assert payload["signals"]["llm_calls"] == 1
    assert payload["signals"]["tool_calls"] == 1

    filtered = runner.invoke(
        app,
        [
            "trace",
            "timeline",
            "run-tl-1",
            "--dir",
            str(trace_dir),
            "--tool",
            "read_file",
            "--json",
        ],
    )
    assert filtered.exit_code == 0
    filtered_data = json.loads(filtered.output)
    assert filtered_data["event_count"] == 1
    assert filtered_data["timeline"][0]["tool"] == "read_file"


def test_trace_bundle_export_redacts_secrets_by_default(tmp_path: Path) -> None:
    trace_dir = tmp_path / "traces"
    _seed_trace(trace_dir, "run-b-1", bundle_id="bundle-42", secret=True)
    out_zip = tmp_path / "exports" / "bundle-42.zip"

    res = runner.invoke(
        app,
        [
            "trace",
            "bundle-export",
            "bundle-42",
            "--dir",
            str(trace_dir),
            "--out",
            str(out_zip),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Privacy warning" in res.output
    assert out_zip.exists()

    with zipfile.ZipFile(out_zip) as zf:
        names = set(zf.namelist())
        assert "manifest.json" in names
        assert "traces/run-b-1.jsonl" in names
        exported_trace = zf.read("traces/run-b-1.jsonl").decode("utf-8")
        assert "secret_token_1234567890abcdef" not in exported_trace
        assert "sk-proj-supersecretkey123456789" not in exported_trace
        assert "[REDACTED" in exported_trace
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["bundle_id"] == "bundle-42"
        assert manifest["redacted"] is True
        assert len(manifest["runs"]) == 1


def test_skills_list_and_show(tmp_path: Path) -> None:
    skill_dir = tmp_path / "skills" / "refactor"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: refactor\ndescription: Safe refactoring guide\nwhen_to_use: When splitting modules\n---\nKeep public exports intact.\n",
        encoding="utf-8",
    )

    res_list = runner.invoke(
        app,
        ["skills", "list", "--path", str(tmp_path / "skills"), "--json"],
    )
    assert res_list.exit_code == 0, res_list.output
    items = json.loads(res_list.output)
    assert len(items) == 1
    assert items[0]["name"] == "refactor"
    assert items[0]["integrity_ok"] is True

    res_show = runner.invoke(
        app,
        ["skills", "show", "refactor", "--path", str(tmp_path / "skills"), "--json"],
    )
    assert res_show.exit_code == 0, res_show.output
    detail = json.loads(res_show.output)
    assert detail["name"] == "refactor"
    assert "Keep public exports intact." in detail["body"]


def test_eval_signals_and_propose_cli(tmp_path: Path) -> None:
    trace_dir = tmp_path / "traces"
    _seed_trace(trace_dir, "run-ev-1")

    res_sig = runner.invoke(
        app,
        ["eval", "signals", "run-ev-1", "--dir", str(trace_dir), "--json"],
    )
    assert res_sig.exit_code == 0, res_sig.output
    sig = json.loads(res_sig.output)
    assert sig["llm_calls"] == 1
    assert sig["tool_calls"] == 1
    assert sig["signals_digest"]

    cand = tmp_path / "candidate_skill.md"
    cand.write_text("---\nname: helper\n---\nUpdated instructions.\n", encoding="utf-8")
    out_dir = tmp_path / "proposals"

    res_prop = runner.invoke(
        app,
        [
            "eval",
            "propose",
            "--run-id",
            "run-ev-1",
            "--dir",
            str(trace_dir),
            "--kind",
            "skill",
            "--target",
            "skills/helper/SKILL.md",
            "--candidate",
            str(cand),
            "--out",
            str(out_dir),
            "--rationale",
            "Clarify edge case handling",
            "--json",
        ],
    )
    assert res_prop.exit_code == 0, res_prop.output
    data = json.loads(res_prop.output)
    packet = Path(data["packet_dir"])
    assert (packet / "proposal.json").exists()
    assert (packet / "evidence.json").exists()
    assert (packet / "REVIEW.md").exists()
    assert data["proposal"]["authority_class"] == "low"
