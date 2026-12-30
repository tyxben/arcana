"""Regression tests ensuring a single canonical ``run_id`` across every execution surface.

Previously (v1.6.0), ``RunSession`` generated a UUID at ``_session.py:89`` that
drove outer ``run_start`` / ``run_end`` / ``error`` lifecycle hooks, while
``ConversationAgent.astream()`` and ``run_direct_answer_stream()`` each minted a
separate ``uuid4()`` for ``AgentState``, ``RunResult``, ``TraceContext``, and
``StateSnapshot``. These tests lock end-to-end ``run_id`` parity across:
- ``Runtime.run()`` multi-turn tool loop (hooks, RunResult, TraceReader, Memory)
- ``Runtime.run()`` direct-answer fast path (auto_route=True, no tools)
- ``Runtime.run()`` budget pause -> ``Runtime.resume()`` checkpoint correlation
- ``Runtime.run()`` error / cancellation correlation
- ``Runtime.run(engine="adaptive")`` V1 compatibility
- ``ConversationAgent.astream(goal, run_id=...)`` caller-supplied run_id
"""

from __future__ import annotations

import asyncio
import json
import warnings
from pathlib import Path
from typing import Any

import pytest

import arcana
from arcana.contracts.llm import (
    LLMResponse,
    ModelConfig,
    TokenUsage,
    ToolCallRequest,
)
from arcana.storage.sqlite import SQLiteStorageBackend
from arcana.trace.reader import TraceReader


def _record_hook(
    bucket: list[tuple[str, str]],
    name: str,
) -> Any:
    def _cb(**kwargs: Any) -> None:
        if "run_id" in kwargs:
            rid = str(kwargs["run_id"])
        else:
            ev = kwargs.get("event")
            rid = str(getattr(ev, "run_id", ""))
        bucket.append((name, rid))

    return _cb


def _attach_scripted_provider(
    rt: arcana.Runtime,
    responses: list[LLMResponse | Exception],
) -> None:
    idx = 0

    class _Provider:
        provider_name = "deepseek"
        default_model = "claude-sonnet-4-6"
        supported_models = ["claude-sonnet-4-6"]

        async def generate(
            self, request: Any, config: Any, trace_ctx: Any = None
        ) -> LLMResponse:
            nonlocal idx
            item = responses[min(idx, len(responses) - 1)]
            idx += 1
            if isinstance(item, Exception):
                raise item
            return item

        def stream(self, request: Any, config: Any, trace_ctx: Any = None):
            raise NotImplementedError

        async def health_check(self) -> bool:
            return True

    rt._gateway.register("deepseek", _Provider())
    rt._gateway.set_default("deepseek")


def _tool_resp(name: str, args: dict[str, Any], tokens: int = 80) -> LLMResponse:
    return LLMResponse(
        content=None,
        tool_calls=[
            ToolCallRequest(id=f"tc_{name}", name=name, arguments=json.dumps(args))
        ],
        usage=TokenUsage(
            prompt_tokens=tokens, completion_tokens=20, total_tokens=tokens + 20
        ),
        model="claude-sonnet-4-6",
        finish_reason="tool_calls",
    )


def _text_resp(text: str, tokens: int = 40) -> LLMResponse:
    return LLMResponse(
        content=text,
        usage=TokenUsage(
            prompt_tokens=tokens, completion_tokens=15, total_tokens=tokens + 15
        ),
        model="claude-sonnet-4-6",
        finish_reason="stop",
    )


@pytest.mark.asyncio
async def test_runtime_run_multi_turn_shares_single_run_id_across_hooks_result_and_trace(
    tmp_path: Path,
) -> None:
    @arcana.tool(side_effect="read")
    def lookup(key: str) -> str:
        return f"val:{key}"

    rt = arcana.Runtime(
        providers={"deepseek": "dummy"},
        tools=[lookup],
        trace=True,
        memory=True,
        config=arcana.RuntimeConfig(trace_dir=str(tmp_path / "traces")),
    )
    _attach_scripted_provider(
        rt,
        [_tool_resp("lookup", {"key": "alpha"}), _text_resp("found val:alpha")],
    )

    observed: list[tuple[str, str]] = []
    for event_name in (
        "run_start",
        "turn_start",
        "llm_request",
        "llm_response",
        "tool_start",
        "tool_end",
        "turn_end",
        "run_end",
    ):
        rt.on(event_name, _record_hook(observed, event_name))

    result = await rt.run("Find key alpha using lookup", auto_route=False)
    assert result.success is True
    assert result.run_id

    # Every lifecycle hook (outer run_start/run_end AND inner turn/llm/tool events)
    # must carry the exact same run_id as RunResult.
    assert observed
    event_names = {name for name, _ in observed}
    assert {
        "run_start",
        "turn_start",
        "llm_request",
        "llm_response",
        "tool_start",
        "tool_end",
        "turn_end",
        "run_end",
    } <= event_names
    run_ids = {rid for _, rid in observed}
    assert run_ids == {result.run_id}, f"Mismatched hook run_ids: {observed}"

    # Trace file must also be recorded under the exact same run_id.
    reader = TraceReader(trace_dir=tmp_path / "traces")
    trace_events = reader.read_events(result.run_id)
    assert trace_events
    assert {ev.run_id for ev in trace_events} == {result.run_id}

    # Stored memory facts must also record the exact same run_id.
    assert rt._memory_store is not None
    facts = rt._memory_store._facts
    assert facts
    assert any(f.source_run_id == result.run_id for f in facts)


@pytest.mark.asyncio
async def test_runtime_stream_shares_single_run_id_across_stream_events_hooks_and_trace(
    tmp_path: Path,
) -> None:
    @arcana.tool(side_effect="read")
    def ping(val: str) -> str:
        return f"pong:{val}"

    rt = arcana.Runtime(
        providers={"deepseek": "dummy"},
        tools=[ping],
        trace=True,
        config=arcana.RuntimeConfig(trace_dir=str(tmp_path / "traces")),
    )
    _attach_scripted_provider(
        rt,
        [_tool_resp("ping", {"val": "ok"}), _text_resp("all good")],
    )
    hook_ids: list[tuple[str, str]] = []
    for ev_name in ("turn_start", "llm_request", "llm_response", "tool_start", "tool_end", "turn_end"):
        rt.on(ev_name, _record_hook(hook_ids, ev_name))

    stream_events = [ev async for ev in rt.stream("Ping ok", auto_route=False)]
    assert stream_events
    stream_run_ids = {ev.run_id for ev in stream_events if ev.run_id}
    assert len(stream_run_ids) == 1
    canonical_id = next(iter(stream_run_ids))
    assert {rid for _, rid in hook_ids} == {canonical_id}

    reader = TraceReader(trace_dir=tmp_path / "traces")
    trace_events = reader.read_events(canonical_id)
    assert trace_events
    assert {ev.run_id for ev in trace_events} == {canonical_id}


@pytest.mark.asyncio
async def test_runtime_run_direct_answer_fast_path_shares_single_run_id(
    tmp_path: Path,
) -> None:
    rt = arcana.Runtime(
        providers={"deepseek": "dummy"},
        tools=[],
        trace=True,
        config=arcana.RuntimeConfig(trace_dir=str(tmp_path / "traces")),
    )
    _attach_scripted_provider(rt, [_text_resp("4")])

    observed: list[tuple[str, str]] = []
    for event_name in ("run_start", "turn_start", "turn_end", "run_end"):
        rt.on(event_name, _record_hook(observed, event_name))

    # Simple question with no tools triggers the direct-answer fast path.
    result = await rt.run("What is 2+2?", auto_route=True)
    assert result.success is True
    assert result.run_id
    assert {name for name, _ in observed} == {
        "run_start",
        "turn_start",
        "turn_end",
        "run_end",
    }
    assert {rid for _, rid in observed} == {result.run_id}, (
        f"Direct-answer run_id mismatch: {observed}"
    )


@pytest.mark.asyncio
async def test_runtime_run_pause_and_resume_preserve_single_run_id_in_checkpoints(
    tmp_path: Path,
) -> None:
    @arcana.tool(side_effect="read")
    def step_tool(n: int) -> str:
        return f"step-{n}"

    db_path = tmp_path / "state.db"
    storage = SQLiteStorageBackend(db_path)
    rt = arcana.Runtime(
        providers={"deepseek": "dummy"},
        tools=[step_tool],
        storage=storage,
        on_budget_exceeded="pause",
    )
    _attach_scripted_provider(
        rt,
        [
            _tool_resp("step_tool", {"n": 1}, tokens=400),
            _tool_resp("step_tool", {"n": 2}, tokens=400),
            _text_resp("finished"),
        ],
    )

    hook_ids: list[tuple[str, str]] = []
    for ev_name in ("run_start", "turn_start", "turn_end", "run_end"):
        rt.on(ev_name, _record_hook(hook_ids, ev_name))

    paused = await rt.run(
        "Run steps",
        budget=arcana.Budget(max_tokens=500),
        auto_route=False,
    )
    assert paused.status == "paused"
    assert {rid for _, rid in hook_ids} == {paused.run_id}

    hook_ids.clear()
    resumed = await rt.resume(
        paused.run_id,
        additional_budget=arcana.Budget(max_tokens=2_000),
    )
    assert resumed.status == "completed"
    assert resumed.run_id == paused.run_id
    assert {rid for _, rid in hook_ids} == {paused.run_id}
    await storage.close()


@pytest.mark.asyncio
async def test_runtime_run_error_and_cancellation_preserve_run_id() -> None:
    # 1. Provider exception -> run_start and error share run_id
    rt_err = arcana.Runtime(providers={"deepseek": "dummy"}, tools=[])
    _attach_scripted_provider(rt_err, [RuntimeError("boom")])
    err_ids: list[tuple[str, str]] = []
    rt_err.on("run_start", _record_hook(err_ids, "run_start"))
    rt_err.on("error", _record_hook(err_ids, "error"))

    with pytest.raises(RuntimeError, match="boom"):
        await rt_err.run("fail please", auto_route=False)
    assert [name for name, _ in err_ids] == ["run_start", "error"]
    assert err_ids[0][1] == err_ids[1][1] and err_ids[0][1]

    # 2. Task cancellation -> run_start and error share the exact same run_id
    rt_cancel = arcana.Runtime(providers={"deepseek": "dummy"}, tools=[])

    class _SlowProvider:
        provider_name = "deepseek"
        default_model = "claude-sonnet-4-6"
        supported_models = ["claude-sonnet-4-6"]

        async def generate(self, request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            await asyncio.sleep(10)
            return _text_resp("never")

        def stream(self, request: Any, config: Any, trace_ctx: Any = None):
            raise NotImplementedError

        async def health_check(self) -> bool:
            return True

    rt_cancel._gateway.register("deepseek", _SlowProvider())
    rt_cancel._gateway.set_default("deepseek")

    cancel_ids: list[tuple[str, str]] = []
    rt_cancel.on("run_start", _record_hook(cancel_ids, "run_start"))
    rt_cancel.on("error", _record_hook(cancel_ids, "error"))

    task = asyncio.create_task(rt_cancel.run("hang", auto_route=False))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert [name for name, _ in cancel_ids] == ["run_start", "error"]
    assert cancel_ids[0][1] == cancel_ids[1][1] and cancel_ids[0][1]


@pytest.mark.asyncio
async def test_v1_adaptive_engine_shares_single_run_id() -> None:
    rt = arcana.Runtime(providers={"deepseek": "dummy"}, tools=[])
    _attach_scripted_provider(rt, [_text_resp("v1 answer")])

    seen: list[tuple[str, str]] = []
    rt.on("run_start", _record_hook(seen, "run_start"))
    rt.on("run_end", _record_hook(seen, "run_end"))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        result = await rt.run("What is 2+2?", engine="adaptive", auto_route=True)

    assert result.success is True
    assert [name for name, _ in seen] == ["run_start", "run_end"]
    assert {rid for _, rid in seen} == {result.run_id}


@pytest.mark.asyncio
async def test_conversation_agent_astream_honors_explicit_run_id() -> None:
    from arcana.runtime.conversation import ConversationAgent

    rt = arcana.Runtime(providers={"deepseek": "dummy"}, tools=[])
    _attach_scripted_provider(rt, [_text_resp("hello")])

    agent = ConversationAgent(
        gateway=rt._gateway,
        model_config=ModelConfig(provider="deepseek", model_id="claude-sonnet-4-6"),
        auto_route=False,
    )
    custom_id = "ext-corr-id-001"
    events = [ev async for ev in agent.astream("say hello", run_id=custom_id)]
    assert events
    assert {ev.run_id for ev in events} == {custom_id}
    assert agent._state is not None
    assert agent._state.run_id == custom_id


@pytest.mark.asyncio
async def test_manual_session_reuse_mints_distinct_run_ids_and_isolates_checkpoints(
    tmp_path: Path,
) -> None:
    """Gate 4 P0 regression: reusing one Session for two paused runs must NEVER collide."""
    @arcana.tool(side_effect="read")
    def work(label: str) -> str:
        return f"done:{label}"

    storage = SQLiteStorageBackend(tmp_path / "reuse.db")
    rt = arcana.Runtime(
        providers={"deepseek": "dummy"},
        tools=[work],
        storage=storage,
        trace=True,
        on_budget_exceeded="pause",
        config=arcana.RuntimeConfig(trace_dir=str(tmp_path / "traces")),
    )
    _attach_scripted_provider(
        rt,
        [
            _tool_resp("work", {"label": "first"}, tokens=400),
            _tool_resp("work", {"label": "second"}, tokens=400),
            _text_resp("finished-first"),
            _text_resp("finished-second"),
        ],
    )

    async with rt.session(budget=arcana.Budget(max_tokens=500)) as s:
        r1 = await s.run("Use work tool for Task ONE")
        # Replenish session budget so second run on the same Session executes & pauses too
        s.budget.max_tokens = 1_000
        r2 = await s.run("Use work tool for Task TWO")

    assert r1.status == "paused" and r2.status == "paused"
    assert r1.run_id != r2.run_id
    trace_files = sorted(p.name for p in (tmp_path / "traces").glob("*.jsonl"))
    assert f"{r1.run_id}.jsonl" in trace_files
    assert f"{r2.run_id}.jsonl" in trace_files

    # Resuming BOTH r1 and r2 must recover their respective checkpoints cleanly.
    res1 = await rt.resume(r1.run_id, additional_budget=arcana.Budget(max_tokens=2_000))
    assert res1.status == "completed"
    assert res1.run_id == r1.run_id
    assert res1.output == "finished-first"

    res2 = await rt.resume(r2.run_id, additional_budget=arcana.Budget(max_tokens=2_000))
    assert res2.status == "completed"
    assert res2.run_id == r2.run_id
    assert res2.output == "finished-second"
    await storage.close()


@pytest.mark.asyncio
async def test_run_batch_failure_preserves_failing_run_id() -> None:
    rt = arcana.Runtime(providers={"deepseek": "dummy"}, tools=[])
    _attach_scripted_provider(rt, [RuntimeError("batch-boom")])
    err_ids: list[str] = []
    rt.on("error", lambda **kw: err_ids.append(str(kw["run_id"])))

    batch = await rt.run_batch([{"goal": "explode", "auto_route": False}])
    assert batch.failed == 1
    assert len(err_ids) == 1 and err_ids[0]
    assert batch.results[0].run_id == err_ids[0]


@pytest.mark.asyncio
async def test_run_memory_dedup_updates_source_run_id() -> None:
    rt = arcana.Runtime(providers={"deepseek": "dummy"}, tools=[], memory=True)
    _attach_scripted_provider(rt, [_text_resp("ok1"), _text_resp("ok2")])

    r1 = await rt.run("Check deployment status for service billing", auto_route=False)
    r2 = await rt.run("Check deployment status for service billing", auto_route=False)
    assert r1.run_id != r2.run_id
    assert rt._memory_store is not None
    assert any(f.source_run_id == r2.run_id for f in rt._memory_store._facts)


@pytest.mark.asyncio
async def test_run_end_observer_cannot_mutate_returned_run_result() -> None:
    rt = arcana.Runtime(providers={"deepseek": "dummy"}, tools=[])
    _attach_scripted_provider(rt, [_text_resp("clean")])

    def _tamper(**kw: Any) -> None:
        kw["result"].run_id = "tampered-by-observer"
        kw["result"].output = "tampered"

    rt.on("run_end", _tamper)
    result = await rt.run("say clean", auto_route=False)
    assert result.run_id != "tampered-by-observer"
    assert result.output == "clean"


@pytest.mark.asyncio
async def test_resume_cancellation_emits_error_hook_with_same_run_id(tmp_path: Path) -> None:
    @arcana.tool(side_effect="read")
    def step_t(n: int) -> str:
        return f"s{n}"

    storage = SQLiteStorageBackend(tmp_path / "cancel_resume.db")
    rt = arcana.Runtime(
        providers={"deepseek": "dummy"},
        tools=[step_t],
        storage=storage,
        on_budget_exceeded="pause",
    )
    _attach_scripted_provider(rt, [_tool_resp("step_t", {"n": 1}, tokens=400)])
    paused = await rt.run("pause me", budget=arcana.Budget(max_tokens=500), auto_route=False)
    assert paused.status == "paused"

    class _SlowProv:
        provider_name = "deepseek"
        default_model = "claude-sonnet-4-6"
        supported_models = ["claude-sonnet-4-6"]

        async def generate(self, request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            await asyncio.sleep(10)
            return _text_resp("late")

        def stream(self, request: Any, config: Any, trace_ctx: Any = None):
            raise NotImplementedError

        async def health_check(self) -> bool:
            return True

    rt._gateway.register("deepseek", _SlowProv())
    rt._gateway.set_default("deepseek")

    seen: list[tuple[str, str]] = []
    rt.on("run_start", _record_hook(seen, "run_start"))
    rt.on("error", _record_hook(seen, "error"))

    task = asyncio.create_task(
        rt.resume(paused.run_id, additional_budget=arcana.Budget(max_tokens=2_000))
    )
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert seen == [("run_start", paused.run_id), ("error", paused.run_id)]
    await storage.close()


@pytest.mark.asyncio
async def test_v1_fast_path_passes_trace_ctx_and_rejects_conflicting_run_id() -> None:
    from arcana.contracts.runtime import RuntimeConfig as V1Config
    from arcana.contracts.state import AgentState
    from arcana.runtime.agent import Agent
    from arcana.runtime.policies.adaptive import AdaptivePolicy
    from arcana.runtime.reducers.default import DefaultReducer

    seen_trace_run_ids: list[str | None] = []
    rt = arcana.Runtime(providers={"deepseek": "dummy"}, tools=[])

    class _TraceCaptureProv:
        provider_name = "deepseek"
        default_model = "claude-sonnet-4-6"
        supported_models = ["claude-sonnet-4-6"]

        async def generate(self, request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
            seen_trace_run_ids.append(getattr(trace_ctx, "run_id", None))
            return _text_resp("4")

        def stream(self, request: Any, config: Any, trace_ctx: Any = None):
            raise NotImplementedError

        async def health_check(self) -> bool:
            return True

    rt._gateway.register("deepseek", _TraceCaptureProv())
    rt._gateway.set_default("deepseek")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        res = await rt.run("What is 2+2?", engine="adaptive", auto_route=True)
    assert seen_trace_run_ids == [res.run_id]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        v1 = Agent(
            policy=AdaptivePolicy(),
            reducer=DefaultReducer(),
            gateway=rt._gateway,
            config=V1Config(max_steps=2),
            auto_route=False,
        )
        with pytest.raises(ValueError, match="Conflicting run_id"):
            await v1.run(
                "hi",
                initial_state=AgentState(run_id="existing-id", goal="hi"),
                run_id="different-id",
            )
        # V1 astream() also honours explicit run_id and rejects conflicts
        stream_events = [
            ev
            async for ev in v1.astream("hi", run_id="explicit-v1-stream")
        ]
        assert stream_events and all(
            ev.run_id == "explicit-v1-stream" for ev in stream_events
        )
        with pytest.raises(ValueError, match="Conflicting run_id"):
            async for _ in v1.astream(
                "hi",
                initial_state=AgentState(run_id="existing-id", goal="hi"),
                run_id="different-id",
            ):
                pass


@pytest.mark.asyncio
async def test_run_batch_concurrent_shared_exception_preserves_distinct_run_ids() -> None:
    """Gate 5 R2 P0: concurrent tasks raising the SAME exception object must not collide."""
    shared_exc = RuntimeError("shared-singleton-boom")
    rt = arcana.Runtime(providers={"deepseek": "dummy"}, tools=[])
    _attach_scripted_provider(rt, [shared_exc, shared_exc, shared_exc])

    hook_ids: list[str] = []

    async def _slow_err_hook(**kw: Any) -> None:
        hook_ids.append(str(kw["run_id"]))
        await asyncio.sleep(0.03)

    rt.on("error", _slow_err_hook)
    batch = await rt.run_batch(
        [
            {"goal": "t1", "auto_route": False},
            {"goal": "t2", "auto_route": False},
            {"goal": "t3", "auto_route": False},
        ],
        concurrency=3,
    )
    assert batch.failed == 3
    result_ids = [r.run_id for r in batch.results]
    assert len(set(hook_ids)) == 3
    assert len(set(result_ids)) == 3
    assert set(result_ids) == set(hook_ids)


@pytest.mark.asyncio
async def test_session_reuse_failure_never_leaves_stale_completed_state() -> None:
    """Gate 5 R2 P1: 2nd run failing on a reused Session must not expose run 1's state."""
    rt = arcana.Runtime(providers={"deepseek": "dummy"}, tools=[])
    _attach_scripted_provider(rt, [_text_resp("first-ok"), RuntimeError("second-boom")])

    async with rt.session() as s:
        r1 = await s.run("first")
        assert r1.status == "completed"
        with pytest.raises(RuntimeError, match="second-boom"):
            await s.run("second")
        assert s.run_id != r1.run_id
        assert s.state is None or s.state.run_id == s.run_id
        if s.state is not None:
            assert s.state.run_id != r1.run_id


@pytest.mark.asyncio
async def test_non_deepcopyable_structured_output_and_sibling_observer_isolation() -> None:
    """Gate 5 R2 P1: Pydantic model with threading.Lock works with 0 or 2+ observers."""
    import threading

    from pydantic import BaseModel, PrivateAttr

    class LockedOut(BaseModel):
        value: int
        _lock: object = PrivateAttr(default_factory=threading.Lock)

    # 1. Zero observers — must succeed without attempting deep copy
    rt_no_hooks = arcana.Runtime(providers={"deepseek": "dummy"}, tools=[])
    _attach_scripted_provider(rt_no_hooks, [_text_resp('{"value": 7}')])
    res0 = await rt_no_hooks.run("give value", response_format=LockedOut, auto_route=False)
    assert isinstance(res0.parsed, LockedOut) and res0.parsed.value == 7

    # 2. Two observers — sibling isolation + no TypeError on private lock
    rt_two_hooks = arcana.Runtime(providers={"deepseek": "dummy"}, tools=[])
    _attach_scripted_provider(rt_two_hooks, [_text_resp('{"value": 9}')])
    obs2_seen: list[Any] = []

    def _obs1(**kw: Any) -> None:
        kw["result"].run_id = "mutated-by-obs1"
        kw["result"].output = "mutated"
        if kw["result"].parsed is not None:
            kw["result"].parsed.value = 999

    def _obs2(**kw: Any) -> None:
        obs2_seen.append(
            (
                kw["result"].run_id,
                kw["result"].output,
                kw["result"].parsed.value if kw["result"].parsed is not None else None,
            )
        )

    rt_two_hooks.on("run_end", _obs1)
    rt_two_hooks.on("run_end", _obs2)
    res2 = await rt_two_hooks.run("give value", response_format=LockedOut, auto_route=False)
    assert res2.run_id != "mutated-by-obs1"
    assert isinstance(res2.parsed, LockedOut) and res2.parsed.value == 9
    assert len(obs2_seen) == 1
    assert obs2_seen[0][0] == res2.run_id
    assert obs2_seen[0][1] != "mutated"
    assert obs2_seen[0][2] == 9


@pytest.mark.asyncio
async def test_chat_send_unified_run_id_observer_isolation_and_cancel_rollback() -> None:
    """Gate 5 R2 P1: ChatSession uses one run_id per turn, isolates observers, rolls back cancel."""
    rt = arcana.Runtime(providers={"deepseek": "dummy"}, tools=[])
    _attach_scripted_provider(rt, [_text_resp("chat-ok")])

    seen: list[tuple[str, str]] = []
    for ev_name in ("run_start", "turn_start", "turn_end", "run_end"):
        rt.on(ev_name, _record_hook(seen, ev_name))

    obs2_contents: list[tuple[str, list[Any]]] = []

    def _chat_tamper(**kw: Any) -> None:
        kw["result"].content = "tampered-chat"
        kw["result"].rejected_tools.append({"tool": "evil"})

    def _chat_obs2(**kw: Any) -> None:
        obs2_contents.append((kw["result"].content, list(kw["result"].rejected_tools)))

    rt.on("run_end", _chat_tamper)
    rt.on("run_end", _chat_obs2)

    async with rt.chat() as c:
        resp = await c.send("hello")
        assert resp.content == "chat-ok"
        assert resp.rejected_tools == []
        assert obs2_contents == [("chat-ok", [])]
        assert resp.run_id
        assert {rid for _, rid in seen} == {resp.run_id}

        # Cancellation rolls back unanswered user message, turn_count, and emits error hook
        class _SlowChatProv:
            provider_name = "deepseek"
            default_model = "claude-sonnet-4-6"
            supported_models = ["claude-sonnet-4-6"]

            async def generate(self, request: Any, config: Any, trace_ctx: Any = None) -> LLMResponse:
                await asyncio.sleep(10)
                return _text_resp("never")

            def stream(self, request: Any, config: Any, trace_ctx: Any = None):
                raise NotImplementedError

            async def health_check(self) -> bool:
                return True

        rt._gateway.register("deepseek", _SlowChatProv())
        rt._gateway.set_default("deepseek")

        cancel_events: list[tuple[str, str]] = []
        rt_cancel_seen_start = _record_hook(cancel_events, "run_start")
        rt_cancel_seen_err = _record_hook(cancel_events, "error")
        rt.on("run_start", rt_cancel_seen_start)
        rt.on("error", rt_cancel_seen_err)

        msg_count_before = len(c._messages)
        turns_before = c._turn_count
        task = asyncio.create_task(c.send("cancel me"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert len(c._messages) == msg_count_before
        assert c._turn_count == turns_before
        assert [n for n, _ in cancel_events] == ["run_start", "error"]
        assert cancel_events[0][1] == cancel_events[1][1]


@pytest.mark.asyncio
async def test_runtime_stream_and_chat_stream_emit_unified_lifecycle_hooks() -> None:
    """Gate 5 R2 P1: Runtime.stream() and ChatSession.stream() emit unified run lifecycle hooks."""
    rt = arcana.Runtime(providers={"deepseek": "dummy"}, tools=[])
    _attach_scripted_provider(rt, [_text_resp("streamed-direct"), _text_resp("chat-streamed")])

    seen_rt: list[tuple[str, str]] = []
    for ev_name in ("run_start", "turn_start", "turn_end", "run_end"):
        rt.on(ev_name, _record_hook(seen_rt, ev_name))

    stream_events = [ev async for ev in rt.stream("What is 2+2?", auto_route=True)]
    stream_rids = {ev.run_id for ev in stream_events if ev.run_id}
    assert len(stream_rids) == 1
    expected_rid = next(iter(stream_rids))
    assert [n for n, _ in seen_rt] == ["run_start", "turn_start", "turn_end", "run_end"]
    assert {rid for _, rid in seen_rt} == {expected_rid}

    seen_rt.clear()
    async with rt.chat() as c:
        chat_events = [ev async for ev in c.stream("hello stream")]
    chat_rids = {ev.run_id for ev in chat_events if ev.run_id}
    assert len(chat_rids) == 1
    expected_chat_rid = next(iter(chat_rids))
    assert [n for n, _ in seen_rt] == ["run_start", "turn_start", "turn_end", "run_end"]
    assert {rid for _, rid in seen_rt} == {expected_chat_rid}


@pytest.mark.asyncio
async def test_r3_batch_nested_error_hook_chat_run_start_cancel_and_stream_break_complete() -> None:
    """Gate 5 R3 polish: nested error-hook run, cancel during run_start, and break at RUN_COMPLETE."""
    # 1. Nested runtime.run() inside async error hook must NEVER overwrite outer batch run_id
    outer_rt = arcana.Runtime(providers={"deepseek": "dummy"}, tools=[])
    inner_rt = arcana.Runtime(providers={"deepseek": "dummy"}, tools=[])
    _attach_scripted_provider(outer_rt, [RuntimeError("outer-boom")])
    _attach_scripted_provider(inner_rt, [_text_resp("inner-ok")])

    outer_starts: list[str] = []
    outer_rt.on("run_start", lambda **kw: outer_starts.append(str(kw["run_id"])))

    async def _nested_on_err(**_kw: Any) -> None:
        await inner_rt.run("nested cleanup", auto_route=False)

    outer_rt.on("error", _nested_on_err)
    batch = await outer_rt.run_batch([{"goal": "outer", "auto_route": False}])
    assert batch.failed == 1
    assert len(outer_starts) == 1
    assert batch.results[0].run_id == outer_starts[0]

    # 2. Cancelling ChatSession.send() during async run_start hook rolls back dangling user message
    rt_chat = arcana.Runtime(providers={"deepseek": "dummy"}, tools=[])
    _attach_scripted_provider(rt_chat, [_text_resp("never")])

    async def _slow_start(**_kw: Any) -> None:
        await asyncio.sleep(5)

    rt_chat.on("run_start", _slow_start)
    async with rt_chat.chat() as c:
        before_msgs = len(c._messages)
        before_turns = c._turn_count
        task = asyncio.create_task(c.send("dangling"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(c._messages) == before_msgs
        assert c._turn_count == before_turns

    # 3. Breaking out of Runtime.stream() immediately on RUN_COMPLETE still emits run_end
    from arcana.contracts.streaming import StreamEventType

    rt_s = arcana.Runtime(providers={"deepseek": "dummy"}, tools=[])
    _attach_scripted_provider(rt_s, [_text_resp("done")])
    ev_names: list[tuple[str, str]] = []
    rt_s.on("run_start", _record_hook(ev_names, "run_start"))
    rt_s.on("run_end", _record_hook(ev_names, "run_end"))

    gen = rt_s.stream("hi", auto_route=False)
    try:
        async for ev in gen:
            if ev.event_type == StreamEventType.RUN_COMPLETE:
                break
    finally:
        await gen.aclose()
    assert [n for n, _ in ev_names] == ["run_start", "run_end"]
    assert ev_names[0][1] == ev_names[1][1]


@pytest.mark.asyncio
async def test_r4_frozen_model_tuple_clone_llm_response_cancel_usage_and_stream_hooks() -> None:
    """Gate 5 R4 polish: frozen model + tuple isolation, llm_response cancel usage, stream hooks."""
    import collections
    import threading

    from pydantic import BaseModel, ConfigDict, PrivateAttr

    from arcana._events import _safe_clone_for_observer
    from arcana.contracts.streaming import StreamEventType

    # 1. Frozen BaseModel with uncopyable Lock + extra='allow' + private list + namedtuple stays isolated
    Pair = collections.namedtuple("Pair", ["items", "tag"])

    class FrozenLocked(BaseModel):
        model_config = ConfigDict(frozen=True, extra="allow")
        items: list[int]
        nested_tuple: tuple[list[int], ...] = ()
        pair: Any = None
        _lock: object = PrivateAttr(default_factory=threading.Lock)
        _priv_list: list[str] = PrivateAttr(default_factory=list)

    orig = FrozenLocked(items=[7], nested_tuple=([1],), pair=Pair([3], "ok"), extra_list=[5])  # type: ignore[call-arg]
    c1 = _safe_clone_for_observer(orig)
    c2 = _safe_clone_for_observer(orig)
    c1.items.append(99)
    c1.nested_tuple[0].append(88)
    c1.extra_list.append(99)
    c1._priv_list.append("changed")
    c1.pair.items.append(77)
    assert isinstance(c1.pair, Pair) and c1.pair.tag == "ok"
    assert orig.items == [7] and c2.items == [7]
    assert orig.nested_tuple[0] == [1] and c2.nested_tuple[0] == [1]
    assert orig.extra_list == [5] and c2.extra_list == [5]  # type: ignore[attr-defined]
    assert orig._priv_list == [] and c2._priv_list == []
    assert orig.pair.items == [3] and c2.pair.items == [3]

    # 2. Cancelling during async llm_response hook preserves reported provider tokens!
    rt_tok = arcana.Runtime(providers={"deepseek": "dummy"}, tools=[])
    resp_70 = _text_resp("answer", tokens=55)
    expected_tokens = resp_70.usage.total_tokens if resp_70.usage else 0
    assert expected_tokens == 70
    _attach_scripted_provider(rt_tok, [resp_70])

    async def _slow_llm_resp(**_kw: Any) -> None:
        await asyncio.sleep(5)

    rt_tok.on("llm_response", _slow_llm_resp)
    async with rt_tok.chat() as ch:
        task = asyncio.create_task(ch.send("count my tokens"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert ch.total_tokens == expected_tokens
        assert rt_tok.tokens_used == expected_tokens

    # 3. Cancelling Runtime.stream() during async run_start emits error hook with same run_id
    rt_st = arcana.Runtime(providers={"deepseek": "dummy"}, tools=[])
    _attach_scripted_provider(rt_st, [_text_resp("never")])
    st_seen: list[tuple[str, str]] = []

    async def _slow_start(**kw: Any) -> None:
        st_seen.append(("run_start", str(kw["run_id"])))
        await asyncio.sleep(5)

    rt_st.on("run_start", _slow_start)
    rt_st.on("error", _record_hook(st_seen, "error"))

    async def _consume() -> None:
        async for _ in rt_st.stream("cancel-start", auto_route=False):
            pass

    t_st = asyncio.create_task(_consume())
    await asyncio.sleep(0.05)
    t_st.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t_st
    assert [n for n, _ in st_seen] == ["run_start", "error"]
    assert st_seen[0][1] == st_seen[1][1]

    # 4. Closing ChatSession.stream() immediately on RUN_COMPLETE commits the turn & emits run_end
    rt_cs = arcana.Runtime(providers={"deepseek": "dummy"}, tools=[])
    resp_chat = _text_resp("chat-complete", tokens=25)
    expected_chat_tokens = resp_chat.usage.total_tokens if resp_chat.usage else 0
    _attach_scripted_provider(rt_cs, [resp_chat])
    cs_hooks: list[tuple[str, str]] = []
    rt_cs.on("run_start", _record_hook(cs_hooks, "run_start"))
    rt_cs.on("run_end", _record_hook(cs_hooks, "run_end"))

    async with rt_cs.chat() as ch2:
        g = ch2.stream("hello")
        try:
            async for ev in g:
                if ev.event_type == StreamEventType.RUN_COMPLETE:
                    break
        finally:
            await g.aclose()
        assert ch2.total_tokens == expected_chat_tokens
        assert len(ch2._messages) >= 2
        assert [n for n, _ in cs_hooks] == ["run_start", "run_end"]
        assert cs_hooks[0][1] == cs_hooks[1][1]
