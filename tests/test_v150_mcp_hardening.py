"""Tests for Arcana v1.5.0 MCP hardening: cleanup on failure/cancellation, dynamic version,
batch setup resilience, and operator read-only allowlist."""

from __future__ import annotations

import asyncio
import importlib.metadata
import json
import logging
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import ValidationError

from arcana.contracts.mcp import MCPMessage, MCPServerConfig, MCPToolSpec
from arcana.contracts.tool import SideEffect, ToolCall, ToolErrorCategory
from arcana.contracts.trace import EventType
from arcana.mcp.client import MCPCallError, MCPClient, MCPConnection
from arcana.mcp.setup import register_mcp_tools, setup_mcp_tools
from arcana.tool_gateway.gateway import ToolGateway
from arcana.tool_gateway.registry import ToolRegistry
from arcana.trace.writer import TraceWriter


def _make_transport(
    *,
    connect_side_effect: Any = None,
    send_side_effect: Any = None,
    receive_side_effect: Any = None,
    close_side_effect: Any = None,
) -> AsyncMock:
    transport = AsyncMock()
    transport.is_connected = True
    transport.connect = AsyncMock(side_effect=connect_side_effect)
    transport.send = AsyncMock(side_effect=send_side_effect)
    transport.receive = AsyncMock(side_effect=receive_side_effect)
    transport.close = AsyncMock(side_effect=close_side_effect)
    return transport


def _read_trace_events(trace_writer: TraceWriter, trace_dir: Path) -> list[dict[str, Any]]:
    run_ids = trace_writer.list_runs()
    assert len(run_ids) == 1
    return [
        json.loads(line)
        for line in (trace_dir / f"{run_ids[0]}.jsonl").read_text(encoding="utf-8").splitlines()
    ]


class TestMCPConnectionConnectCleanup:
    @pytest.mark.asyncio
    async def test_connect_closes_transport_on_initialize_runtime_error(self) -> None:
        transport = _make_transport(
            receive_side_effect=RuntimeError("handshake boom"),
        )
        config = MCPServerConfig(name="srv", command="echo")
        conn = MCPConnection(config=config, transport=transport)

        with pytest.raises(RuntimeError, match="handshake boom"):
            await conn.connect()

        transport.connect.assert_awaited_once()
        transport.close.assert_awaited_once()
        assert conn._connected is False

    @pytest.mark.asyncio
    async def test_connect_closes_transport_on_initialize_timeout_error(self) -> None:
        async def slow_receive() -> MCPMessage:
            await asyncio.sleep(5)
            return MCPMessage(id=1, result={})

        transport = _make_transport(receive_side_effect=slow_receive)
        config = MCPServerConfig(name="srv", command="echo", timeout_ms=20)
        conn = MCPConnection(config=config, transport=transport)

        with pytest.raises(TimeoutError):
            await conn.connect()

        transport.connect.assert_awaited_once()
        transport.close.assert_awaited_once()
        assert conn._connected is False

    @pytest.mark.asyncio
    async def test_connect_closes_transport_on_wait_for_cancellation(self) -> None:
        started = asyncio.Event()

        async def blocking_receive() -> MCPMessage:
            started.set()
            await asyncio.sleep(10)
            return MCPMessage(id=1, result={})

        transport = _make_transport(receive_side_effect=blocking_receive)
        config = MCPServerConfig(name="srv", command="echo", timeout_ms=30000)
        conn = MCPConnection(config=config, transport=transport)

        with pytest.raises(TimeoutError):
            await asyncio.wait_for(conn.connect(), timeout=0.05)

        assert started.is_set()
        transport.close.assert_awaited_once()
        assert conn._connected is False

    @pytest.mark.asyncio
    async def test_connect_closes_transport_and_propagates_cancelled_error(self) -> None:
        started = asyncio.Event()

        async def blocking_receive() -> MCPMessage:
            started.set()
            await asyncio.sleep(10)
            return MCPMessage(id=1, result={})

        transport = _make_transport(receive_side_effect=blocking_receive)
        config = MCPServerConfig(name="srv", command="echo", timeout_ms=30000)
        conn = MCPConnection(config=config, transport=transport)

        task = asyncio.create_task(conn.connect())
        await started.wait()
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        transport.close.assert_awaited_once()
        assert conn._connected is False

    @pytest.mark.asyncio
    async def test_connect_preserves_original_error_when_close_fails(self) -> None:
        transport = _make_transport(
            receive_side_effect=RuntimeError("original handshake error"),
            close_side_effect=OSError("close failed"),
        )
        config = MCPServerConfig(name="srv", command="echo")
        conn = MCPConnection(config=config, transport=transport)

        with pytest.raises(RuntimeError, match="original handshake error"):
            await conn.connect()

        transport.close.assert_awaited_once()
        assert conn._connected is False


class TestMCPClientConnectCleanup:
    @pytest.mark.asyncio
    async def test_client_connect_disconnects_when_list_tools_fails(self) -> None:
        init_response = MCPMessage(id=1, result={"capabilities": {}})
        transport = _make_transport(
            receive_side_effect=[init_response, RuntimeError("list_tools boom")],
        )
        config = MCPServerConfig(name="srv", command="echo")

        orig_disconnect = MCPConnection.disconnect
        disconnect_calls: list[MCPConnection] = []

        async def _spy_disconnect(self_conn: MCPConnection) -> None:
            disconnect_calls.append(self_conn)
            await orig_disconnect(self_conn)

        with (
            patch("arcana.mcp.client._create_transport", return_value=transport),
            patch.object(MCPConnection, "disconnect", new=_spy_disconnect),
        ):
            client = MCPClient()
            with pytest.raises(RuntimeError, match="list_tools boom"):
                await client.connect(config)

        assert len(disconnect_calls) == 1
        transport.close.assert_awaited_once()
        assert "srv" not in client.connected_servers
        assert client.get_all_tools() == []

    @pytest.mark.asyncio
    async def test_client_connect_disconnects_when_list_tools_times_out(self) -> None:
        call_count = 0

        async def receive_side_effect() -> MCPMessage:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return MCPMessage(id=1, result={"capabilities": {}})
            await asyncio.sleep(5)
            return MCPMessage(id=2, result={"tools": []})

        transport = _make_transport(receive_side_effect=receive_side_effect)
        config = MCPServerConfig(name="srv", command="echo", timeout_ms=30)

        orig_disconnect = MCPConnection.disconnect
        disconnect_calls: list[MCPConnection] = []

        async def _spy_disconnect(self_conn: MCPConnection) -> None:
            disconnect_calls.append(self_conn)
            await orig_disconnect(self_conn)

        with (
            patch("arcana.mcp.client._create_transport", return_value=transport),
            patch.object(MCPConnection, "disconnect", new=_spy_disconnect),
        ):
            client = MCPClient()
            with pytest.raises(TimeoutError):
                await client.connect(config)

        assert len(disconnect_calls) == 1
        transport.close.assert_awaited_once()
        assert "srv" not in client.connected_servers
        assert client.get_all_tools() == []

    @pytest.mark.asyncio
    async def test_client_connect_disconnects_when_list_tools_returns_rpc_error(self) -> None:
        init_response = MCPMessage(id=1, result={"capabilities": {}})
        error_response = MCPMessage(
            id=2,
            error={"code": -32601, "message": "tools/list unsupported"},
        )
        transport = _make_transport(
            receive_side_effect=[init_response, error_response],
        )
        config = MCPServerConfig(name="srv", command="echo")

        with patch("arcana.mcp.client._create_transport", return_value=transport):
            client = MCPClient()
            with pytest.raises(MCPCallError):
                await client.connect(config)

        transport.close.assert_awaited_once()
        assert "srv" not in client.connected_servers

    @pytest.mark.asyncio
    async def test_client_connect_disconnects_when_list_tools_cancelled(self) -> None:
        in_list_tools = asyncio.Event()
        call_count = 0

        async def receive_side_effect() -> MCPMessage:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return MCPMessage(id=1, result={"capabilities": {}})
            in_list_tools.set()
            await asyncio.sleep(10)
            return MCPMessage(id=2, result={"tools": []})

        transport = _make_transport(receive_side_effect=receive_side_effect)
        config = MCPServerConfig(name="srv", command="echo", timeout_ms=30000)

        orig_disconnect = MCPConnection.disconnect
        disconnect_calls: list[MCPConnection] = []

        async def _spy_disconnect(self_conn: MCPConnection) -> None:
            disconnect_calls.append(self_conn)
            await orig_disconnect(self_conn)

        with (
            patch("arcana.mcp.client._create_transport", return_value=transport),
            patch.object(MCPConnection, "disconnect", new=_spy_disconnect),
        ):
            client = MCPClient()
            task = asyncio.create_task(client.connect(config))
            await in_list_tools.wait()
            task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await task

        assert len(disconnect_calls) == 1
        transport.close.assert_awaited_once()
        assert "srv" not in client.connected_servers
        assert client.get_all_tools() == []

    @pytest.mark.asyncio
    async def test_client_connect_does_not_wrap_cancelled_error_from_handshake(self) -> None:
        started = asyncio.Event()

        async def blocking_receive() -> MCPMessage:
            started.set()
            await asyncio.sleep(10)
            return MCPMessage(id=1, result={})

        transport = _make_transport(receive_side_effect=blocking_receive)
        config = MCPServerConfig(name="srv", command="echo", timeout_ms=30000)

        with patch("arcana.mcp.client._create_transport", return_value=transport):
            client = MCPClient()
            task = asyncio.create_task(client.connect(config))
            await started.wait()
            task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await task

        transport.close.assert_awaited_once()
        assert "srv" not in client.connected_servers


class TestMCPDynamicClientVersion:
    @pytest.mark.asyncio
    async def test_initialize_sends_dynamic_client_version(self) -> None:
        sent_messages: list[MCPMessage] = []

        async def record_send(msg: MCPMessage) -> None:
            sent_messages.append(msg)

        transport = _make_transport(
            send_side_effect=record_send,
            receive_side_effect=[MCPMessage(id=1, result={"capabilities": {}})],
        )
        config = MCPServerConfig(name="srv", command="echo")
        conn = MCPConnection(config=config, transport=transport)

        await conn.connect()

        assert len(sent_messages) == 1
        params = sent_messages[0].params
        assert params is not None
        client_info = params["clientInfo"]
        assert client_info["name"] == "arcana"
        assert client_info["version"] != "0.1.0"
        assert isinstance(client_info["version"], str)
        assert len(client_info["version"]) > 0

        await conn.disconnect()

    @pytest.mark.asyncio
    async def test_initialize_version_falls_back_when_package_not_found(self) -> None:
        sent_messages: list[MCPMessage] = []

        async def record_send(msg: MCPMessage) -> None:
            sent_messages.append(msg)

        transport = _make_transport(
            send_side_effect=record_send,
            receive_side_effect=[MCPMessage(id=1, result={"capabilities": {}})],
        )
        config = MCPServerConfig(name="srv", command="echo")
        conn = MCPConnection(config=config, transport=transport)

        with patch(
            "importlib.metadata.version",
            side_effect=importlib.metadata.PackageNotFoundError("arcana-agent"),
        ):
            await conn.connect()

        params = sent_messages[0].params
        assert params is not None
        assert params["clientInfo"]["version"] == "1.5.0"

        await conn.disconnect()

    @pytest.mark.asyncio
    async def test_reconnect_also_sends_dynamic_client_version(self) -> None:
        sent_messages: list[MCPMessage] = []

        async def record_send(msg: MCPMessage) -> None:
            sent_messages.append(msg)

        call_count = 0

        async def receive_side_effect() -> MCPMessage:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return MCPMessage(id=1, result={"capabilities": {}})
            if call_count == 2:
                raise ConnectionError("lost")
            if call_count == 3:
                return MCPMessage(id=1, result={"capabilities": {}})
            return MCPMessage(id=2, result={"tools": []})

        transport = _make_transport(
            send_side_effect=record_send,
            receive_side_effect=receive_side_effect,
        )
        config = MCPServerConfig(
            name="srv", command="echo", reconnect_attempts=1, reconnect_delay_ms=1
        )
        conn = MCPConnection(config=config, transport=transport)

        with patch("importlib.metadata.version", return_value="1.5.0-test"):
            await conn.connect()
            await conn.list_tools()

        init_calls = [m for m in sent_messages if m.method == "initialize"]
        assert len(init_calls) == 2
        for msg in init_calls:
            assert msg.params is not None
            assert msg.params["clientInfo"]["version"] == "1.5.0-test"


class TestMCPSetupResilience:
    @pytest.mark.asyncio
    async def test_continue_on_error_true_skips_broken_server_and_connects_healthy(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        broken_transport = _make_transport(
            connect_side_effect=RuntimeError("broken server failed to start"),
        )
        healthy_transport = _make_transport(
            receive_side_effect=[
                MCPMessage(id=1, result={"capabilities": {}}),
                MCPMessage(
                    id=2,
                    result={
                        "tools": [
                            {
                                "name": "ping",
                                "description": "Ping",
                                "inputSchema": {"type": "object"},
                                "annotations": {"readOnlyHint": True},
                            }
                        ]
                    },
                ),
            ]
        )

        def create_transport(cfg: MCPServerConfig) -> AsyncMock:
            return broken_transport if cfg.name == "broken" else healthy_transport

        registry = ToolRegistry()
        trace_writer = TraceWriter(trace_dir=tmp_path)
        configs = [
            MCPServerConfig(name="broken", command="bad-cmd"),
            MCPServerConfig(name="healthy", command="good-cmd"),
        ]

        with (
            patch("arcana.mcp.client._create_transport", side_effect=create_transport),
            caplog.at_level(logging.WARNING, logger="arcana.mcp.setup"),
        ):
            client = await setup_mcp_tools(
                configs,
                registry,
                trace_writer=trace_writer,
                continue_on_error=True,
            )

        assert client.connected_servers == ["healthy"]
        assert registry.list_tools() == ["healthy.ping"]
        assert any("broken" in rec.message for rec in caplog.records)

        events = _read_trace_events(trace_writer, tmp_path)
        discovery = [
            e["metadata"]
            for e in events
            if e["event_type"] == EventType.PROTOCOL_DISCOVERY.value
        ]
        by_server = {d["server_name"]: d for d in discovery}
        assert set(by_server) == {"broken", "healthy"}
        assert by_server["broken"]["decision"] == "failed"
        assert "broken server failed to start" in by_server["broken"]["reason"]
        assert by_server["healthy"]["decision"] == "discovered"
        assert by_server["healthy"]["admitted_count"] == 1

        await client.disconnect_all()

    @pytest.mark.asyncio
    async def test_continue_on_error_false_preserves_fail_fast(self, tmp_path: Path) -> None:
        broken_transport = _make_transport(
            connect_side_effect=RuntimeError("boom"),
        )
        healthy_transport = _make_transport(
            receive_side_effect=[
                MCPMessage(id=1, result={"capabilities": {}}),
                MCPMessage(id=2, result={"tools": []}),
            ]
        )

        def create_transport(cfg: MCPServerConfig) -> AsyncMock:
            return broken_transport if cfg.name == "broken" else healthy_transport

        registry = ToolRegistry()
        trace_writer = TraceWriter(trace_dir=tmp_path)
        configs = [
            MCPServerConfig(name="broken", command="bad-cmd"),
            MCPServerConfig(name="healthy", command="good-cmd"),
        ]

        with (
            patch("arcana.mcp.client._create_transport", side_effect=create_transport),
            pytest.raises(ConnectionError),
        ):
            await setup_mcp_tools(
                configs,
                registry,
                trace_writer=trace_writer,
                continue_on_error=False,
            )

        assert registry.list_tools() == []
        healthy_transport.connect.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_continue_on_error_does_not_swallow_cancellation(self) -> None:
        started = asyncio.Event()

        async def blocking_receive() -> MCPMessage:
            started.set()
            await asyncio.sleep(10)
            return MCPMessage(id=1, result={})

        transport = _make_transport(receive_side_effect=blocking_receive)
        registry = ToolRegistry()
        configs = [MCPServerConfig(name="slow", command="echo", timeout_ms=30000)]

        with patch("arcana.mcp.client._create_transport", return_value=transport):
            task = asyncio.create_task(
                setup_mcp_tools(configs, registry, continue_on_error=True)
            )
            await started.wait()
            task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await task

        transport.close.assert_awaited_once()

    def test_continue_on_error_guards_malformed_tool_in_register_mcp_tools(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        registry = ToolRegistry()
        client = MCPClient()
        good_tool = MCPToolSpec(name="good_tool", description="Good", input_schema={})
        # Deliberately construct a malformed tool spec bypassing validation
        bad_tool = MCPToolSpec.model_construct(
            name="bad_tool",
            description="Bad",
            input_schema="not-a-dict",  # type: ignore[arg-type]
        )

        with caplog.at_level(logging.WARNING, logger="arcana.mcp.setup"):
            admitted = register_mcp_tools(
                client=client,
                server_name="srv",
                mcp_tools=[bad_tool, good_tool],
                registry=registry,
                continue_on_error=True,
            )

        assert admitted == ["srv.good_tool"]
        assert registry.list_tools() == ["srv.good_tool"]
        assert any("bad_tool" in rec.message for rec in caplog.records)

        # With continue_on_error=False, malformed tool raises
        with pytest.raises(ValidationError):
            register_mcp_tools(
                client=client,
                server_name="srv",
                mcp_tools=[bad_tool, good_tool],
                registry=ToolRegistry(),
                continue_on_error=False,
            )


class TestMCPReadOnlyAllowlist:
    @pytest.mark.asyncio
    async def test_allowlist_downgrades_unannotated_and_respects_explicit_write_hints(
        self, tmp_path: Path
    ) -> None:
        tools_payload = [
            # Unannotated & listed by raw name -> READ via operator_allowlist
            {
                "name": "get_briefing",
                "description": "Fetch daily briefing",
                "inputSchema": {"type": "object"},
            },
            # Unannotated & listed by qualified name -> READ via operator_allowlist
            {
                "name": "get_status",
                "description": "Fetch status",
                "inputSchema": {"type": "object"},
            },
            # Unannotated & NOT listed -> conservative WRITE + confirmation (inferred)
            {
                "name": "post_update",
                "description": "Post update",
                "inputSchema": {"type": "object"},
            },
            # Explicitly destructiveHint=True even though listed -> MUST STAY WRITE!
            {
                "name": "purge_records",
                "description": "Purge all records",
                "inputSchema": {"type": "object"},
                "annotations": {"destructiveHint": True},
            },
            # Explicitly readOnlyHint=False even though listed -> MUST STAY WRITE!
            {
                "name": "mutate_record",
                "description": "Mutate record",
                "inputSchema": {"type": "object"},
                "annotations": {"readOnlyHint": False},
            },
            # Explicitly readOnlyHint=True & also listed -> remains declared_read
            {
                "name": "declared_reader",
                "description": "Declared read-only",
                "inputSchema": {"type": "object"},
                "annotations": {"readOnlyHint": True},
            },
        ]
        transport = _make_transport(
            receive_side_effect=[
                MCPMessage(id=1, result={"capabilities": {}}),
                MCPMessage(id=2, result={"tools": tools_payload}),
                MCPMessage(
                    id=3,
                    result={"content": [{"type": "text", "text": "briefing payload"}]},
                ),
            ]
        )

        registry = ToolRegistry()
        trace_writer = TraceWriter(trace_dir=tmp_path)
        config = MCPServerConfig(name="srv", command="echo")

        with patch("arcana.mcp.client._create_transport", return_value=transport):
            client = await setup_mcp_tools(
                [config],
                registry,
                trace_writer=trace_writer,
                read_only_tools={
                    "srv": {
                        "get_briefing",
                        "srv.get_status",
                        "purge_records",
                        "mutate_record",
                        "declared_reader",
                    }
                },
            )

        # 1. Unannotated allowlisted (raw name)
        briefing_provider = registry.get("srv.get_briefing")
        assert briefing_provider is not None
        assert briefing_provider.spec.side_effect == SideEffect.READ
        assert briefing_provider.spec.requires_confirmation is False

        # 2. Unannotated allowlisted (qualified name)
        status_provider = registry.get("srv.get_status")
        assert status_provider is not None
        assert status_provider.spec.side_effect == SideEffect.READ
        assert status_provider.spec.requires_confirmation is False

        # 3. Unannotated unlisted stays WRITE + confirmation
        post_provider = registry.get("srv.post_update")
        assert post_provider is not None
        assert post_provider.spec.side_effect == SideEffect.WRITE
        assert post_provider.spec.requires_confirmation is True

        # 4. Explicit destructiveHint=True CANNOT be downgraded by allowlist
        purge_provider = registry.get("srv.purge_records")
        assert purge_provider is not None
        assert purge_provider.spec.side_effect == SideEffect.WRITE
        assert purge_provider.spec.requires_confirmation is True

        # 5. Explicit readOnlyHint=False CANNOT be downgraded by allowlist
        mutate_provider = registry.get("srv.mutate_record")
        assert mutate_provider is not None
        assert mutate_provider.spec.side_effect == SideEffect.WRITE
        assert mutate_provider.spec.requires_confirmation is True

        # 6. Explicit readOnlyHint=True stays READ with declared_read basis
        declared_provider = registry.get("srv.declared_reader")
        assert declared_provider is not None
        assert declared_provider.spec.side_effect == SideEffect.READ
        assert declared_provider.spec.requires_confirmation is False

        # Verify CAPABILITY_ADMISSION trace records
        events = _read_trace_events(trace_writer, tmp_path)
        admissions = {
            e["metadata"]["tool_name"]: e["metadata"]
            for e in events
            if e["event_type"] == EventType.CAPABILITY_ADMISSION.value
        }

        assert admissions["srv.get_briefing"]["decision"] == "admitted"
        assert admissions["srv.get_briefing"]["side_effect_basis"] == "operator_allowlist"
        assert admissions["srv.get_briefing"]["side_effect"] == "read"
        assert admissions["srv.get_briefing"]["requires_confirmation"] is False

        assert admissions["srv.get_status"]["decision"] == "admitted"
        assert admissions["srv.get_status"]["side_effect_basis"] == "operator_allowlist"

        assert admissions["srv.post_update"]["decision"] == "downgraded"
        assert admissions["srv.post_update"]["side_effect_basis"] == "inferred"

        assert admissions["srv.purge_records"]["decision"] == "admitted"
        assert admissions["srv.purge_records"]["side_effect_basis"] == "declared_write"
        assert admissions["srv.purge_records"]["requires_confirmation"] is True

        assert admissions["srv.mutate_record"]["decision"] == "admitted"
        assert admissions["srv.mutate_record"]["side_effect_basis"] == "declared_write"
        assert admissions["srv.mutate_record"]["requires_confirmation"] is True

        assert admissions["srv.declared_reader"]["decision"] == "admitted"
        assert admissions["srv.declared_reader"]["side_effect_basis"] == "declared_read"

        # Verify ToolGateway enforcement: destructive/unlisted are confirmation-gated,
        # while operator_allowlist tool executes without confirmation gate.
        gw = ToolGateway(registry=registry)
        purge_res = await gw.call(ToolCall(id="1", name="srv.purge_records", arguments={}))
        assert not purge_res.success
        assert purge_res.error is not None
        assert purge_res.error.category == ToolErrorCategory.CONFIRMATION_REQUIRED

        post_res = await gw.call(ToolCall(id="2", name="srv.post_update", arguments={}))
        assert not post_res.success
        assert post_res.error is not None
        assert post_res.error.category == ToolErrorCategory.CONFIRMATION_REQUIRED

        briefing_res = await gw.call(ToolCall(id="3", name="srv.get_briefing", arguments={}))
        assert briefing_res.success
        assert briefing_res.output == "briefing payload"

        await client.disconnect_all()

    @pytest.mark.asyncio
    async def test_allowlist_persists_across_tools_list_changed_refresh(
        self, tmp_path: Path
    ) -> None:
        call_count = 0

        async def receive_side_effect() -> MCPMessage:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return MCPMessage(id=1, result={"capabilities": {}})
            if call_count == 2:
                return MCPMessage(
                    id=2,
                    result={
                        "tools": [
                            {"name": "get_briefing", "description": "v1", "inputSchema": {}}
                        ]
                    },
                )
            if call_count == 3:
                return MCPMessage(method="notifications/tools/list_changed")
            if call_count == 4:
                return MCPMessage(
                    id=4,
                    result={
                        "tools": [
                            {"name": "get_briefing", "description": "v2", "inputSchema": {}},
                            {"name": "unlisted", "description": "u", "inputSchema": {}},
                        ]
                    },
                )
            return MCPMessage(
                id=3,
                result={"content": [{"type": "text", "text": "briefing ok"}]},
            )

        transport = _make_transport(receive_side_effect=receive_side_effect)
        registry = ToolRegistry()
        trace_writer = TraceWriter(trace_dir=tmp_path)
        config = MCPServerConfig(name="srv", command="echo")

        with patch("arcana.mcp.client._create_transport", return_value=transport):
            client = await setup_mcp_tools(
                [config],
                registry,
                trace_writer=trace_writer,
                read_only_tools={"srv": {"get_briefing"}},
            )
            result = await client.call_tool("srv", "get_briefing", {})
            assert result == "briefing ok"

        briefing = registry.get("srv.get_briefing")
        unlisted = registry.get("srv.unlisted")
        assert briefing is not None
        assert briefing.spec.description == "v2"
        assert briefing.spec.side_effect == SideEffect.READ
        assert briefing.spec.requires_confirmation is False
        assert unlisted is not None
        assert unlisted.spec.side_effect == SideEffect.WRITE
        assert unlisted.spec.requires_confirmation is True

        await client.disconnect_all()
