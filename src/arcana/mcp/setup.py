"""Setup MCP tools in Arcana's tool system."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from arcana.contracts.mcp import MCPServerConfig, MCPToolSpec
from arcana.contracts.tool import SideEffect, ToolSpec
from arcana.contracts.trace import (
    EventType,
    ProtocolDiscoveryRecord,
    TraceContext,
    TraceEvent,
)
from arcana.mcp.client import MCPClient
from arcana.mcp.protocol import mcp_tool_to_arcana_spec, resolve_side_effect
from arcana.mcp.tool_provider import MCPToolProvider
from arcana.tool_gateway.registry import ToolRegistry
from arcana.utils.hashing import canonical_hash

if TYPE_CHECKING:
    from arcana.trace.writer import TraceWriter

logger = logging.getLogger(__name__)


def _admit(spec: ToolSpec) -> tuple[bool, str]:
    """Provenance-integrity gate for an imported capability. Pure.

    A capability that *claims* a remote origin must carry the identity of the
    server it came from. A spec with ``origin != "local"`` but no
    ``server_name`` is contradictory provenance -- it cannot be authorized,
    traced, or attributed against a policy's ``server_names`` dimension, so it
    is refused rather than silently exposed to the LLM (roadmap test matrix:
    "remote capabilities without provenance ... are not exposed").
    """
    prov = spec.provenance
    if prov is not None and prov.origin != "local" and not prov.server_name:
        return False, (
            f"refused: origin={prov.origin!r} claims a remote capability but "
            f"carries no server_name"
        )
    return True, "admitted"


def register_mcp_tools(
    *,
    client: MCPClient,
    server_name: str,
    mcp_tools: list[MCPToolSpec],
    registry: ToolRegistry,
    capability_prefix: str | None = None,
    trace_writer: TraceWriter | None = None,
    trace_ctx: TraceContext | None = None,
    read_only_tools: set[str] | None = None,
    continue_on_error: bool = False,
) -> list[str]:
    """Admit and register one server's MCP tools into ``registry``.

    This is the single admission chokepoint for imported capabilities. Every
    tool is conservatively classified at spec-construction time
    (``resolve_side_effect``: an un-declared tool is exposed as WRITE +
    confirmation, never a silent confirmation-free READ), checked for
    provenance integrity (``_admit``), and the decision is written to trace as
    labeled evidence before the tool can reach the LLM.

    An optional ``read_only_tools`` operator allowlist (raw MCP tool names or
    qualified ``<server>.<tool>`` names) may downgrade conservatively inferred
    WRITE tools to READ without confirmation (logged with
    ``side_effect_basis="operator_allowlist"``), while never overriding a
    server's explicit ``destructiveHint=True`` or ``readOnlyHint=False``.

    Returns the qualified names of the tools that were admitted. It is
    re-invoked on ``tools/list_changed`` by ``setup_mcp_tools``' dynamic
    discovery bridge: calling it again re-classifies, re-authorizes, and
    re-traces every tool for free.
    """
    admitted: list[str] = []
    for mcp_tool in mcp_tools:
        try:
            arcana_spec = mcp_tool_to_arcana_spec(
                mcp_tool,
                server_name=server_name,
                capability_prefix=capability_prefix,
            )
            _side_effect, _confirm, basis = resolve_side_effect(mcp_tool)
            if read_only_tools is not None:
                ann = mcp_tool.annotations or {}
                destructive = ann.get("destructiveHint")
                read_only_hint = ann.get("readOnlyHint")
                if (
                    destructive is not True
                    and read_only_hint is not False
                    and (
                        mcp_tool.name in read_only_tools
                        or arcana_spec.name in read_only_tools
                    )
                    and basis != "declared_read"
                ):
                    arcana_spec.side_effect = SideEffect.READ
                    arcana_spec.requires_confirmation = False
                    basis = "operator_allowlist"

            ok, reason = _admit(arcana_spec)

            if not ok:
                logger.warning(
                    "Refused MCP tool '%s' from server '%s': %s",
                    arcana_spec.name,
                    server_name,
                    reason,
                )
                _trace_admission(
                    trace_writer,
                    trace_ctx,
                    tool_name=arcana_spec.name,
                    server_name=server_name,
                    decision="refused",
                    basis=basis,
                    spec=arcana_spec,
                    reason=reason,
                )
                continue

            existing = registry.get(arcana_spec.name)
            if existing is not None:
                existing_prov = getattr(existing.spec, "provenance", None)
                if existing_prov is None or existing_prov.origin != "mcp":
                    raise ValueError(
                        f"MCP tool '{arcana_spec.name}' from server '{server_name}' "
                        f"conflicts with an existing non-MCP local tool '{arcana_spec.name}'."
                    )
                if existing_prov.server_name != server_name:
                    raise ValueError(
                        f"MCP tool '{arcana_spec.name}' from server '{server_name}' "
                        f"conflicts with an existing MCP tool from server "
                        f"'{existing_prov.server_name}'."
                    )

            provider = MCPToolProvider(
                client=client,
                server_name=server_name,
                mcp_tool_name=mcp_tool.name,
                arcana_spec=arcana_spec,
            )
            registry.register(provider)
            admitted.append(arcana_spec.name)
            _trace_admission(
                trace_writer,
                trace_ctx,
                tool_name=arcana_spec.name,
                server_name=server_name,
                decision="downgraded" if basis == "inferred" else "admitted",
                basis=basis,
                spec=arcana_spec,
                reason=reason,
            )
        except Exception as exc:
            if not continue_on_error:
                raise
            tool_label = getattr(mcp_tool, "name", repr(mcp_tool))
            logger.warning(
                "Skipping malformed MCP tool '%s' from server '%s': %s",
                tool_label,
                server_name,
                exc,
                exc_info=True,
            )

    return admitted


def unregister_mcp_tools_for_server(
    *,
    registry: ToolRegistry,
    server_name: str,
) -> list[str]:
    """Remove registered MCP providers for one server, preserving local tools."""
    removed: list[str] = []
    for name in list(registry.list_tools()):
        provider = registry.get(name)
        if provider is None:
            continue
        provenance = provider.spec.provenance
        if (
            provenance is not None
            and provenance.origin == "mcp"
            and provenance.server_name == server_name
            and registry.unregister(name)
        ):
            removed.append(name)
    return removed


def _trace_admission(
    trace_writer: TraceWriter | None,
    trace_ctx: TraceContext | None,
    *,
    tool_name: str,
    server_name: str,
    decision: str,
    basis: str,
    spec: ToolSpec,
    reason: str,
) -> None:
    """Write a CAPABILITY_ADMISSION trace event. No-op without a writer."""
    if trace_writer is None or trace_ctx is None:
        return
    event = TraceEvent(
        run_id=trace_ctx.run_id,
        task_id=trace_ctx.task_id,
        step_id=trace_ctx.new_step_id(),
        event_type=EventType.CAPABILITY_ADMISSION,
        metadata={
            "tool_name": tool_name,
            "origin": "mcp",
            "server_name": server_name,
            "decision": decision,
            "side_effect_basis": basis,
            "side_effect": spec.side_effect.value,
            "requires_confirmation": spec.requires_confirmation,
            "capability_digest": canonical_hash(spec.model_dump(mode="json")),
            "reason": reason,
        },
    )
    trace_writer.write(event)


def _trace_protocol_discovery(
    trace_writer: TraceWriter | None,
    trace_ctx: TraceContext | None,
    *,
    server_name: str,
    transport: str,
    action: str,
    decision: str,
    tools: list[MCPToolSpec] | None = None,
    removed_count: int | None = None,
    admitted_count: int | None = None,
    reason: str | None = None,
) -> None:
    """Write a PROTOCOL_DISCOVERY trace event. No-op without a writer."""
    if trace_writer is None or trace_ctx is None:
        return

    tool_count: int | None = None
    tool_names_digest: str | None = None
    tool_specs_digest: str | None = None
    if tools is not None:
        tool_count = len(tools)
        tool_names_digest = canonical_hash([tool.name for tool in tools])
        tool_specs_digest = canonical_hash(
            [tool.model_dump(mode="json") for tool in tools]
        )

    record = ProtocolDiscoveryRecord(
        protocol="mcp",
        server_name=server_name,
        transport=transport,
        action=action,
        decision=decision,
        tool_count=tool_count,
        tool_names_digest=tool_names_digest,
        tool_specs_digest=tool_specs_digest,
        removed_count=removed_count,
        admitted_count=admitted_count,
        reason=reason,
    )

    event = TraceEvent(
        run_id=trace_ctx.run_id,
        task_id=trace_ctx.task_id,
        step_id=trace_ctx.new_step_id(),
        event_type=EventType.PROTOCOL_DISCOVERY,
        metadata=record.model_dump(mode="json", exclude_none=True),
    )
    trace_writer.write(event)


async def setup_mcp_tools(
    configs: list[MCPServerConfig],
    registry: ToolRegistry,
    trace_writer: TraceWriter | None = None,
    *,
    continue_on_error: bool = False,
    read_only_tools: dict[str, set[str]] | None = None,
) -> MCPClient:
    """
    Connect to MCP servers and register their tools in ToolRegistry.

    After this call, MCP tools are available through ToolGateway
    with full authorization, validation, and audit. Every imported tool passes
    through the admission gate (``register_mcp_tools``): conservative
    side-effect classification, provenance-integrity check, and a traced
    admission decision before exposure to the LLM. Dynamic
    ``tools/list_changed`` notifications refresh the same registry by removing
    stale providers for that MCP server and re-registering the latest list
    through the same gate.

    Parameters
    ----------
    continue_on_error:
        When ``True``, connection failures for individual servers and malformed
        per-tool specs are logged and skipped instead of aborting the batch.
    read_only_tools:
        Optional per-server operator allowlist mapping ``server_name`` to a set
        of raw or qualified tool names that may be downgraded from inferred
        WRITE to confirmation-free READ (never overriding explicit
        ``destructiveHint=True`` or ``readOnlyHint=False``).

    Returns the MCPClient (caller should keep it alive).
    """
    trace_ctx = trace_writer.create_context() if trace_writer is not None else None
    configs_by_name = {config.name: config for config in configs}
    read_only_by_server: dict[str, set[str]] = (
        {name: set(names) for name, names in read_only_tools.items()}
        if read_only_tools is not None
        else {}
    )

    client: MCPClient

    async def _on_tools_changed(
        server_name: str,
        new_tools: list[MCPToolSpec],
    ) -> None:
        config = configs_by_name.get(server_name)
        if config is None:
            logger.warning(
                "Ignoring tools/list_changed for unconfigured MCP server '%s'",
                server_name,
            )
            _trace_protocol_discovery(
                trace_writer,
                trace_ctx,
                server_name=server_name,
                transport="unknown",
                action="tools_list_changed",
                decision="ignored",
                tools=new_tools,
                reason="server is not configured for this setup_mcp_tools call",
            )
            return

        removed = unregister_mcp_tools_for_server(
            registry=registry,
            server_name=server_name,
        )
        admitted = register_mcp_tools(
            client=client,
            server_name=server_name,
            mcp_tools=new_tools,
            registry=registry,
            capability_prefix=config.capability_prefix,
            trace_writer=trace_writer,
            trace_ctx=trace_ctx,
            read_only_tools=read_only_by_server.get(server_name),
            continue_on_error=continue_on_error,
        )
        logger.info(
            "Refreshed MCP tools for server '%s': removed=%d admitted=%d",
            server_name,
            len(removed),
            len(admitted),
        )
        _trace_protocol_discovery(
            trace_writer,
            trace_ctx,
            server_name=server_name,
            transport=config.transport.value,
            action="tools_list_changed",
            decision="refreshed",
            tools=new_tools,
            removed_count=len(removed),
            admitted_count=len(admitted),
        )

    seen_names: set[str] = set()
    for cfg in configs:
        if cfg.name in seen_names:
            raise ValueError(
                f"Duplicate MCP server name {cfg.name!r} in configs; "
                "each server config must have a unique name."
            )
        seen_names.add(cfg.name)

    client = MCPClient(on_tools_changed=_on_tools_changed)
    connected_servers: list[str] = []

    async def _cleanup_connected_servers() -> None:
        for srv_name in reversed(connected_servers):
            try:
                unregister_mcp_tools_for_server(registry=registry, server_name=srv_name)
            except Exception:
                logger.debug(
                    "Failed to unregister MCP tools for '%s' during setup rollback",
                    srv_name,
                    exc_info=True,
                )
        try:
            await client.disconnect_all()
        except Exception:
            logger.debug(
                "Failed to disconnect MCP client during setup rollback",
                exc_info=True,
            )

    for config in configs:
        try:
            mcp_tools = await client.connect(config)
        except Exception as exc:
            _trace_protocol_discovery(
                trace_writer,
                trace_ctx,
                server_name=config.name,
                transport=config.transport.value,
                action="initial_tools_list",
                decision="failed",
                reason=str(exc),
            )
            if continue_on_error:
                logger.warning(
                    "Failed to connect to MCP server '%s'; continuing with remaining servers: %s",
                    config.name,
                    exc,
                )
                continue
            await _cleanup_connected_servers()
            raise
        except BaseException:
            await _cleanup_connected_servers()
            raise

        connected_servers.append(config.name)
        try:
            admitted = register_mcp_tools(
                client=client,
                server_name=config.name,
                mcp_tools=mcp_tools,
                registry=registry,
                capability_prefix=config.capability_prefix,
                trace_writer=trace_writer,
                trace_ctx=trace_ctx,
                read_only_tools=read_only_by_server.get(config.name),
                continue_on_error=continue_on_error,
            )
        except BaseException:
            await _cleanup_connected_servers()
            raise
        _trace_protocol_discovery(
            trace_writer,
            trace_ctx,
            server_name=config.name,
            transport=config.transport.value,
            action="initial_tools_list",
            decision="discovered",
            tools=mcp_tools,
            removed_count=0,
            admitted_count=len(admitted),
        )

    return client
