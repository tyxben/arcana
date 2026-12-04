"""Execution backends for tool isolation."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import signal
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from arcana.contracts.tool import (
    ToolCall,
    ToolError,
    ToolErrorCategory,
    ToolResult,
)

if TYPE_CHECKING:
    from arcana.tool_gateway.base import ToolProvider

# Environment variable fragments stripped by default in SubprocessBackend so
# untrusted tool code cannot exfiltrate provider credentials.
_SENSITIVE_ENV_FRAGMENTS: tuple[str, ...] = (
    "API_KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "PRIVATE_KEY",
)

# Inline worker script executed inside the isolated child Python process.
_SUBPROCESS_WORKER_CODE = """
import asyncio
import importlib
import inspect
import json
import os
import sys

def _resolve_attr(module_name: str, qualname: str):
    obj = importlib.import_module(module_name)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj

def main() -> None:
    payload = json.loads(sys.stdin.read())
    kind = payload["kind"]
    # Isolate protocol channel at the OS file-descriptor level so both Python
    # print() and child commands (e.g. subprocess.run(["echo", ...])) write to
    # stderr instead of corrupting the JSON envelope on fd 1. Mark proto_fd
    # non-inheritable so background grandchildren cannot hold stdout open.
    proto_fd = os.dup(1)
    os.set_inheritable(proto_fd, False)
    os.dup2(2, 1)
    protocol_stdout = os.fdopen(proto_fd, "w", encoding="utf-8")
    sys.stdout = sys.stderr
    try:
        if kind == "function":
            fn = _resolve_attr(payload["module"], payload["qualname"])
            args = payload["arguments"]
            if inspect.iscoroutinefunction(fn):
                out = asyncio.run(fn(**args))
            else:
                out = fn(**args)
            protocol_stdout.write(json.dumps({"success": True, "output": out}, default=str))
        else:
            raise ValueError(f"Unsupported worker kind: {kind}")
    except Exception as exc:
        protocol_stdout.write(
            json.dumps(
                {
                    "success": False,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    # Duck-typed ToolExecutionError fields (the worker must
                    # not import arcana): keep the retry signal intact.
                    "retryable": bool(getattr(exc, "retryable", False)),
                    "error_code": getattr(exc, "error_code", None),
                }
            )
        )
    finally:
        protocol_stdout.flush()
        protocol_stdout.close()

if __name__ == "__main__":
    main()
""".strip()


@runtime_checkable
class ExecutionBackend(Protocol):
    """Protocol for tool execution environments.

    Decouples WHERE a tool runs from WHAT it does.
    Default: InProcessBackend (current behavior, zero overhead).
    """

    async def execute(self, provider: ToolProvider, call: ToolCall) -> ToolResult:
        """Execute a tool call in this backend's environment."""
        ...

    async def cleanup(self) -> None:
        """Release backend resources."""
        ...


class InProcessBackend:
    """Execute tools directly in the current process. Default, zero overhead."""

    async def execute(self, provider: ToolProvider, call: ToolCall) -> ToolResult:
        """Delegate execution to the provider in-process."""
        return await provider.execute(call)

    async def cleanup(self) -> None:
        """No-op for in-process execution."""


class SubprocessBackend:
    """Execute importable Python tools inside an isolated child subprocess.

    Provides process isolation, timeout enforcement, working-directory scoping,
    and credential-stripped environments by default.

    Constitutional discipline (Principle 6 Corollary — No Silent Semantic
    Downgrade): if a tool provider wraps an un-importable closure/lambda or
    stateful in-process object, ``SubprocessBackend`` refuses execution with a
    structured ``ToolError(category=PERMISSION, code="SUBPROCESS_NOT_ISOLATABLE")``
    rather than silently falling back to in-process execution. Callers may
    explicitly opt in via ``allow_in_process_fallback=True``.
    """

    def __init__(
        self,
        *,
        timeout_ms: int = 30_000,
        cwd: str | Path | None = None,
        env_allowlist: Iterable[str] | None = None,
        extra_env: dict[str, str] | None = None,
        python_executable: str | None = None,
        allow_in_process_fallback: bool = False,
    ) -> None:
        self._timeout_ms = timeout_ms
        self._cwd = str(cwd) if cwd is not None else None
        self._env_allowlist = set(env_allowlist or ())
        self._extra_env = dict(extra_env or {})
        self._python = python_executable or sys.executable
        self._allow_in_process_fallback = allow_in_process_fallback
        self._active_procs: set[asyncio.subprocess.Process] = set()

    def _build_env(self) -> dict[str, str]:
        """Build a credential-stripped environment for the child process."""
        env: dict[str, str] = {}
        for key, value in os.environ.items():
            upper = key.upper()
            if key in self._env_allowlist:
                env[key] = value
                continue
            if any(frag in upper for frag in _SENSITIVE_ENV_FRAGMENTS):
                continue
            env[key] = value

        # Ensure child process can import the same modules as the parent.
        existing_pp = env.get("PYTHONPATH", "")
        sys_paths = [p for p in sys.path if p]
        merged_pp = os.pathsep.join(
            dict.fromkeys(sys_paths + ([existing_pp] if existing_pp else []))
        )
        if merged_pp:
            env["PYTHONPATH"] = merged_pp

        env.update(self._extra_env)
        return env

    @staticmethod
    def _kill_process_group(proc: asyncio.subprocess.Process) -> None:
        """Force-kill the child process and any grandchildren in its process group."""
        pid = proc.pid
        if pid is not None and hasattr(os, "killpg"):
            try:
                os.killpg(pid, signal.SIGKILL)
                return
            except (ProcessLookupError, PermissionError, OSError):
                pass
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass

    @staticmethod
    def _resolve_importable_function(
        provider: ToolProvider,
    ) -> tuple[str, str] | None:
        """Return ``(module, qualname)`` if ``provider`` wraps an importable function.

        Rejects closures, lambdas, ``__main__`` functions, callable objects, and
        bound methods (``obj.method`` / classmethods) whose ``self``/``cls``
        state cannot be reconstructed in a fresh subprocess.
        """
        fn: Any = getattr(provider, "_func", None) or getattr(provider, "_fn", None)
        if fn is None or not callable(fn):
            return None
        if getattr(fn, "__self__", None) is not None or not inspect.isfunction(fn):
            return None
        module = getattr(fn, "__module__", None)
        qualname = getattr(fn, "__qualname__", None)
        if not module or not qualname or "<locals>" in qualname or module == "__main__":
            return None
        return str(module), str(qualname)

    async def execute(self, provider: ToolProvider, call: ToolCall) -> ToolResult:
        """Execute ``provider`` in an isolated subprocess with timeout enforcement."""
        target = self._resolve_importable_function(provider)
        if target is None:
            if self._allow_in_process_fallback:
                return await provider.execute(call)
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                success=False,
                error=ToolError(
                    category=ToolErrorCategory.PERMISSION,
                    code="SUBPROCESS_NOT_ISOLATABLE",
                    message=(
                        f"Tool '{call.name}' cannot be isolated in a subprocess "
                        "(callable is not a stateless importable function). Refusing "
                        "silent in-process downgrade."
                    ),
                    details={
                        "recovery_hint": (
                            "Expose the tool as a top-level module function or configure "
                            "SubprocessBackend(allow_in_process_fallback=True)."
                        )
                    },
                ),
            )

        module_name, qualname = target
        payload = json.dumps(
            {
                "kind": "function",
                "module": module_name,
                "qualname": qualname,
                "arguments": call.arguments,
            },
            default=str,
        ).encode("utf-8")

        spawn_kwargs: dict[str, Any] = {
            "stdin": asyncio.subprocess.PIPE,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "cwd": self._cwd,
            "env": self._build_env(),
        }
        if os.name != "nt":
            spawn_kwargs["start_new_session"] = True

        proc = await asyncio.create_subprocess_exec(
            self._python,
            "-c",
            _SUBPROCESS_WORKER_CODE,
            **spawn_kwargs,
        )
        self._active_procs.add(proc)

        # Drain stderr concurrently so noisy tools cannot fill the OS pipe buffer
        # and deadlock, while NOT blocking completion on background grandchildren
        # that inherited fd 2 (stderr).
        stderr_chunks: list[bytes] = []

        async def _drain_stderr() -> None:
            assert proc.stderr is not None
            try:
                while True:
                    chunk = await proc.stderr.read(65536)
                    if not chunk:
                        break
                    stderr_chunks.append(chunk)
            except (asyncio.CancelledError, OSError):
                pass

        stderr_task = asyncio.create_task(_drain_stderr())

        async def _run_protocol() -> bytes:
            assert proc.stdin is not None
            assert proc.stdout is not None
            proc.stdin.write(payload)
            try:
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                pass
            proc.stdin.close()
            raw = await proc.stdout.read()
            # Wait for the worker process itself to exit (locking in its true
            # returncode) without blocking on proc.wait(), which in asyncio also
            # waits for stderr EOF and would hang if a background grandchild
            # inherited stderr.
            while proc.returncode is None:
                await asyncio.sleep(0.005)
            # Worker has exited; kill any lingering background grandchildren in
            # its process group so stderr reaches EOF and zero orphans remain.
            self._kill_process_group(proc)
            await proc.wait()
            return raw

        try:
            timeout_s = max(self._timeout_ms / 1000.0, 0.01)
            try:
                stdout = await asyncio.wait_for(_run_protocol(), timeout=timeout_s)
            except TimeoutError:
                self._kill_process_group(proc)
                await proc.wait()
                return ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    success=False,
                    error=ToolError(
                        category=ToolErrorCategory.TIMEOUT,
                        code="SUBPROCESS_TIMEOUT",
                        message=(
                            f"Tool '{call.name}' exceeded subprocess timeout "
                            f"of {self._timeout_ms}ms."
                        ),
                        details={
                            "timeout_ms": self._timeout_ms,
                            "recovery_hint": "Narrow the tool input scope or increase timeout_ms.",
                        },
                    ),
                )
        finally:
            # Always kill the entire process group (including background
            # grandchildren spawned by the tool) and reap the worker even on
            # normal exit or outer cancellation (e.g. ToolGateway timeout).
            self._kill_process_group(proc)
            if proc.returncode is None:
                try:
                    await proc.wait()
                except BaseException:
                    pass
            stderr_task.cancel()
            try:
                await stderr_task
            except BaseException:
                pass
            self._active_procs.discard(proc)

        stderr = b"".join(stderr_chunks)

        if proc.returncode != 0:
            err_text = stderr.decode("utf-8", errors="replace").strip()
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                success=False,
                error=ToolError(
                    category=ToolErrorCategory.UNEXPECTED,
                    code="SUBPROCESS_EXIT_NONZERO",
                    message=(
                        f"Subprocess exited with code {proc.returncode}: "
                        f"{err_text or '(no stderr)'}"
                    ),
                    details={"returncode": proc.returncode},
                ),
            )

        raw_out = stdout.decode("utf-8", errors="replace").strip()
        try:
            data = json.loads(raw_out)
        except json.JSONDecodeError as exc:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                success=False,
                error=ToolError(
                    category=ToolErrorCategory.UNEXPECTED,
                    code="SUBPROCESS_INVALID_OUTPUT",
                    message=f"Subprocess returned non-JSON output: {exc}",
                ),
            )

        if data.get("success"):
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                success=True,
                output=data.get("output"),
            )

        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            success=False,
            error=ToolError(
                category=(
                    ToolErrorCategory.TRANSPORT
                    if data.get("retryable") is True
                    else ToolErrorCategory.LOGIC
                ),
                code=str(
                    data.get("error_code")
                    or data.get("error_type")
                    or "SUBPROCESS_TOOL_ERROR"
                ),
                message=str(data.get("error_message") or "Tool execution failed"),
            ),
        )

    async def cleanup(self) -> None:
        """Terminate any still-running subprocesses spawned by this backend."""
        for proc in list(self._active_procs):
            self._kill_process_group(proc)
            if proc.returncode is None:
                await proc.wait()
            self._active_procs.discard(proc)
