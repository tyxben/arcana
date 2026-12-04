"""Tests for ExecutionBackend abstraction."""

from __future__ import annotations

import os
import time

import pytest

from arcana.contracts.tool import (
    SideEffect,
    ToolCall,
    ToolErrorCategory,
    ToolResult,
    ToolSpec,
)
from arcana.sdk import _FunctionToolProvider
from arcana.tool_gateway.base import ToolProvider
from arcana.tool_gateway.execution_backend import (
    ExecutionBackend,
    InProcessBackend,
    SubprocessBackend,
)
from arcana.tool_gateway.gateway import ToolGateway
from arcana.tool_gateway.registry import ToolRegistry

# ── Helpers ─────────────────────────────────────────────────────────


class EchoProvider(ToolProvider):
    """Minimal provider for backend tests."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="echo",
            description="Echo input",
            input_schema={
                "type": "object",
                "properties": {"msg": {"type": "string"}},
                "required": ["msg"],
            },
            side_effect=SideEffect.NONE,
            capabilities=[],
        )

    async def execute(self, call: ToolCall) -> ToolResult:
        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            success=True,
            output=call.arguments.get("msg", ""),
        )


def _make_call(msg: str = "hello") -> ToolCall:
    return ToolCall(id="call-1", name="echo", arguments={"msg": msg})


class TrackingBackend:
    """Custom backend that records calls and delegates to provider."""

    def __init__(self) -> None:
        self.calls: list[tuple[ToolProvider, ToolCall]] = []

    async def execute(self, provider: ToolProvider, call: ToolCall) -> ToolResult:
        self.calls.append((provider, call))
        return await provider.execute(call)

    async def cleanup(self) -> None:
        pass


class TransformingBackend:
    """Backend that wraps the result output with a prefix."""

    async def execute(self, provider: ToolProvider, call: ToolCall) -> ToolResult:
        result = await provider.execute(call)
        result.output = f"[wrapped] {result.output}"
        return result

    async def cleanup(self) -> None:
        pass


# ── InProcessBackend tests ──────────────────────────────────────────


class TestInProcessBackend:
    @pytest.mark.asyncio
    async def test_delegates_to_provider(self) -> None:
        backend = InProcessBackend()
        provider = EchoProvider()
        call = _make_call("world")

        result = await backend.execute(provider, call)

        assert result.success is True
        assert result.output == "world"
        assert result.name == "echo"
        assert result.tool_call_id == "call-1"

    @pytest.mark.asyncio
    async def test_cleanup_is_noop(self) -> None:
        backend = InProcessBackend()
        # Should not raise
        await backend.cleanup()

    def test_satisfies_protocol(self) -> None:
        assert isinstance(InProcessBackend(), ExecutionBackend)


# ── ToolGateway + backend integration ───────────────────────────────


class TestToolGatewayBackendIntegration:
    def _build_gateway(
        self, backend: ExecutionBackend | None = None
    ) -> ToolGateway:
        registry = ToolRegistry()
        registry.register(EchoProvider())
        return ToolGateway(registry=registry, backend=backend)

    @pytest.mark.asyncio
    async def test_gateway_uses_backend_for_execution(self) -> None:
        tracking = TrackingBackend()
        gw = self._build_gateway(backend=tracking)

        call = _make_call("via-backend")
        result = await gw.call(call)

        assert result.success is True
        assert result.output == "via-backend"
        assert len(tracking.calls) == 1
        assert tracking.calls[0][1].arguments["msg"] == "via-backend"

    @pytest.mark.asyncio
    async def test_gateway_defaults_to_in_process_backend(self) -> None:
        gw = self._build_gateway(backend=None)
        assert isinstance(gw.backend, InProcessBackend)

        call = _make_call("default")
        result = await gw.call(call)

        assert result.success is True
        assert result.output == "default"

    @pytest.mark.asyncio
    async def test_custom_backend_can_transform_result(self) -> None:
        gw = self._build_gateway(backend=TransformingBackend())

        call = _make_call("data")
        result = await gw.call(call)

        assert result.success is True
        assert result.output == "[wrapped] data"

    @pytest.mark.asyncio
    async def test_custom_backend_satisfies_protocol(self) -> None:
        assert isinstance(TrackingBackend(), ExecutionBackend)
        assert isinstance(TransformingBackend(), ExecutionBackend)

    @pytest.mark.asyncio
    async def test_gateway_close_calls_backend_cleanup(self) -> None:
        """ToolGateway.close() must invoke backend.cleanup()."""

        class CleanupTracker:
            def __init__(self) -> None:
                self.cleaned = False

            async def execute(self, provider: ToolProvider, call: ToolCall) -> ToolResult:
                return await provider.execute(call)

            async def cleanup(self) -> None:
                self.cleaned = True

        tracker = CleanupTracker()
        gw = self._build_gateway(backend=tracker)

        assert not tracker.cleaned
        await gw.close()
        assert tracker.cleaned

    @pytest.mark.asyncio
    async def test_backend_exception_propagates_through_gateway(self) -> None:
        """Backend raising an exception is handled by gateway retry logic."""

        class FailingBackend:
            async def execute(self, provider: ToolProvider, call: ToolCall) -> ToolResult:
                raise RuntimeError("backend crashed")

            async def cleanup(self) -> None:
                pass

        gw = self._build_gateway(backend=FailingBackend())
        call = _make_call("boom")
        result = await gw.call(call)

        # Gateway catches unexpected errors and returns a ToolResult with error
        assert result.success is False
        assert "backend crashed" in result.error.message

    @pytest.mark.asyncio
    async def test_cleanup_exception_propagates(self) -> None:
        """If backend.cleanup() raises, gateway.close() propagates it."""

        class BadCleanup:
            async def execute(self, provider: ToolProvider, call: ToolCall) -> ToolResult:
                return await provider.execute(call)

            async def cleanup(self) -> None:
                raise OSError("cleanup failed")

        gw = self._build_gateway(backend=BadCleanup())
        with pytest.raises(OSError, match="cleanup failed"):
            await gw.close()

    @pytest.mark.asyncio
    async def test_backend_used_in_call_many_concurrent(self) -> None:
        """call_many_concurrent routes each call through the backend."""
        tracking = TrackingBackend()
        gw = self._build_gateway(backend=tracking)

        calls = [_make_call("a"), ToolCall(id="call-2", name="echo", arguments={"msg": "b"})]
        results = await gw.call_many_concurrent(calls)

        assert len(results) == 2
        assert all(r.success for r in results)
        assert len(tracking.calls) == 2
        msgs = [c[1].arguments["msg"] for c in tracking.calls]
        assert sorted(msgs) == ["a", "b"]


# ── SubprocessBackend tests ─────────────────────────────────────────


def _subprocess_add(a: int, b: int) -> int:
    return a + b


def _subprocess_read_env(key: str) -> str:
    return os.environ.get(key, "MISSING")


def _subprocess_slow(seconds: float) -> str:
    time.sleep(seconds)
    return "done"


def _subprocess_noisy_print(x: int) -> int:
    print("debug log line 1")
    print("debug log line 2")
    return x * 2


def _subprocess_external_cmd(tag: str) -> str:
    import subprocess

    subprocess.run(["echo", f"external stdout {tag}"], check=True)
    os.write(1, b"direct fd1 bytes\n")
    return f"ok:{tag}"


def _subprocess_write_pid_and_sleep(pid_file: str, seconds: float) -> str:
    with open(pid_file, "w", encoding="utf-8") as fh:
        fh.write(str(os.getpid()))
    time.sleep(seconds)
    return "done"


def _make_fn_provider(fn, name: str) -> _FunctionToolProvider:
    spec = ToolSpec(
        name=name,
        description=name,
        input_schema={"type": "object", "properties": {}},
        side_effect=SideEffect.READ,
    )
    return _FunctionToolProvider(spec=spec, func=fn)


class TestSubprocessBackend:
    def test_satisfies_protocol(self) -> None:
        assert isinstance(SubprocessBackend(), ExecutionBackend)

    @pytest.mark.asyncio
    async def test_executes_importable_function_in_child_process(self) -> None:
        backend = SubprocessBackend(timeout_ms=10_000)
        provider = _make_fn_provider(_subprocess_add, "add")
        res = await backend.execute(
            provider,
            ToolCall(id="c1", name="add", arguments={"a": 19, "b": 23}),
        )
        assert res.success is True
        assert res.output == 42
        await backend.cleanup()

    @pytest.mark.asyncio
    async def test_strips_api_keys_from_child_env_by_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-must-not-leak")
        monkeypatch.setenv("ARCANA_SAFE_VAR", "visible-value")

        backend = SubprocessBackend(timeout_ms=10_000)
        provider = _make_fn_provider(_subprocess_read_env, "read_env")

        leaked = await backend.execute(
            provider,
            ToolCall(id="c2", name="read_env", arguments={"key": "OPENAI_API_KEY"}),
        )
        assert leaked.success is True
        assert leaked.output == "MISSING"

        safe = await backend.execute(
            provider,
            ToolCall(id="c3", name="read_env", arguments={"key": "ARCANA_SAFE_VAR"}),
        )
        assert safe.success is True
        assert safe.output == "visible-value"

    @pytest.mark.asyncio
    async def test_enforces_timeout_and_returns_timeout_category(self) -> None:
        backend = SubprocessBackend(timeout_ms=150)
        provider = _make_fn_provider(_subprocess_slow, "slow")
        res = await backend.execute(
            provider,
            ToolCall(id="c4", name="slow", arguments={"seconds": 5.0}),
        )
        assert res.success is False
        assert res.error is not None
        assert res.error.category == ToolErrorCategory.TIMEOUT
        assert res.error.code == "SUBPROCESS_TIMEOUT"
        assert res.error.is_retryable is True

    @pytest.mark.asyncio
    async def test_refuses_unisolatable_closure_without_silent_downgrade(self) -> None:
        def local_closure(x: int) -> int:
            return x + 1

        backend = SubprocessBackend()
        provider = _make_fn_provider(local_closure, "local_fn")
        res = await backend.execute(
            provider,
            ToolCall(id="c5", name="local_fn", arguments={"x": 1}),
        )
        assert res.success is False
        assert res.error is not None
        assert res.error.category == ToolErrorCategory.PERMISSION
        assert res.error.code == "SUBPROCESS_NOT_ISOLATABLE"
        assert res.error.is_retryable is False

        # Explicit opt-in allows fallback
        opt_in = SubprocessBackend(allow_in_process_fallback=True)
        res_ok = await opt_in.execute(
            provider,
            ToolCall(id="c6", name="local_fn", arguments={"x": 1}),
        )
        assert res_ok.success is True
        assert res_ok.output == 2

    @pytest.mark.asyncio
    async def test_tool_using_print_does_not_corrupt_stdout_json(self) -> None:
        backend = SubprocessBackend(timeout_ms=10_000)
        provider = _make_fn_provider(_subprocess_noisy_print, "noisy")
        res = await backend.execute(
            provider,
            ToolCall(id="c7", name="noisy", arguments={"x": 21}),
        )
        assert res.success is True
        assert res.output == 42

    @pytest.mark.asyncio
    async def test_tool_spawning_external_command_does_not_corrupt_stdout_json(
        self,
    ) -> None:
        backend = SubprocessBackend(timeout_ms=10_000)
        provider = _make_fn_provider(_subprocess_external_cmd, "ext_cmd")
        res = await backend.execute(
            provider,
            ToolCall(id="c9", name="ext_cmd", arguments={"tag": "clean"}),
        )
        assert res.success is True
        assert res.output == "ok:clean"

    @pytest.mark.asyncio
    async def test_outer_cancellation_kills_child_process_without_orphan(
        self, tmp_path
    ) -> None:
        import asyncio

        pid_file = tmp_path / "worker.pid"
        backend = SubprocessBackend(timeout_ms=30_000)
        provider = _make_fn_provider(_subprocess_write_pid_and_sleep, "sleep_pid")

        task = asyncio.create_task(
            backend.execute(
                provider,
                ToolCall(
                    id="c8",
                    name="sleep_pid",
                    arguments={"pid_file": str(pid_file), "seconds": 30.0},
                ),
            )
        )
        # Wait until the child process has started and written its PID.
        deadline = time.monotonic() + 5.0
        while not pid_file.exists() and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert pid_file.exists(), "child worker did not start in time"
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())

        # Simulate outer ToolGateway asyncio.wait_for cancelling backend.execute().
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert len(backend._active_procs) == 0
        # Verify the child process is actually dead (no orphan left behind).
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
