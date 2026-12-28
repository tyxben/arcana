"""Internal tool coercion, authority-driven gateway factory, and MCP setup helpers.

Extracted from ``arcana.runtime_core`` to keep tool schema synthesis, provider
coercion, monotonic authority narrowing, ``ToolGateway`` construction, live
tool registration, and MCP connection setup cohesive in one module.

Layering: L2 internal helper — must NEVER import ``arcana.sdk`` or
``arcana.runtime_core`` at runtime (AST Redline 3). ``Runtime`` is imported
under ``TYPE_CHECKING`` only.
"""

from __future__ import annotations

import inspect
import logging
import re
from collections.abc import Callable
from enum import Enum
from types import UnionType
from typing import TYPE_CHECKING, Any, Literal, Union, get_args, get_origin, get_type_hints

from pydantic import BaseModel

if TYPE_CHECKING:
    from arcana.runtime_core import Runtime

logger = logging.getLogger(__name__)

_RESERVED_BUILTIN_TOOL_NAMES = frozenset({"ask_user", "recall", "pin", "unpin"})
_SIDE_EFFECT_RANK = {"none": 0, "read": 1, "write": 2}


def build_callable_tool_spec(func: Callable[..., Any]) -> Any:
    """Synthesize a ``ToolSpec`` for a plain Python callable without importing sdk."""
    from arcana.contracts.tool import SideEffect, ToolSpec

    def _ann_to_schema(ann: Any) -> dict[str, Any]:
        if ann is inspect.Parameter.empty:
            return {"type": "string"}
        origin = get_origin(ann)
        args = get_args(ann)
        if origin is Union or origin is UnionType:
            non_none = [a for a in args if a is not type(None)]
            if len(non_none) == 1:
                inner = _ann_to_schema(non_none[0])
                if len(non_none) != len(args):
                    inner = {**inner, "nullable": True}
                return inner
            return {"anyOf": [_ann_to_schema(a) for a in args]}
        if origin is list or ann is list:
            schema: dict[str, Any] = {"type": "array"}
            if args:
                schema["items"] = _ann_to_schema(args[0])
            return schema
        if origin is dict or ann is dict:
            schema = {"type": "object"}
            if len(args) == 2:
                schema["additionalProperties"] = _ann_to_schema(args[1])
            return schema
        if origin is Literal:
            return {"enum": list(args)}
        if isinstance(ann, type) and issubclass(ann, Enum):
            return {"enum": [m.value for m in ann]}
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            return ann.model_json_schema()
        simple_map: dict[type, str] = {
            str: "string",
            int: "integer",
            float: "number",
            bool: "boolean",
        }
        if ann in simple_map:
            return {"type": simple_map[ann]}
        return {"type": "string"}

    tool_name = getattr(func, "__name__", None) or type(func).__name__
    tool_desc = getattr(func, "__doc__", None) or f"Tool: {tool_name}"
    sig = inspect.signature(func)
    try:
        hints = get_type_hints(func)
    except Exception:
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []
    for param_name, param in sig.parameters.items():
        if param_name in ("self", "cls"):
            continue
        annotation = hints.get(param_name, param.annotation)
        properties[param_name] = _ann_to_schema(annotation)
        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    input_schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        input_schema["required"] = required

    return ToolSpec(
        name=tool_name,
        description=tool_desc,
        input_schema=input_schema,
        side_effect=SideEffect.READ,
    )


def coerce_tool_provider(
    tool: Any,
    *,
    allow_plain_callable: bool = False,
) -> Any:
    """Convert a ``ToolProvider``, ``Tool``, ``@tool`` fn, or callable into a provider."""
    from arcana.tool_gateway.function_tool import _FunctionToolProvider

    # 1. Duck-typed ToolProvider (e.g., MCPToolProvider or custom ToolProvider)
    if hasattr(tool, "spec") and callable(getattr(tool, "execute", None)):
        spec_obj = getattr(tool, "spec", None)
        if getattr(spec_obj, "name", None):
            return tool

    # 2. arcana.Tool wrapper instance
    if hasattr(tool, "_fn") and callable(tool._fn):
        func = tool._fn
        spec = getattr(tool, "_spec", None) or getattr(func, "_arcana_tool_spec", None)
        if spec is None:
            if not allow_plain_callable:
                return None
            spec = build_callable_tool_spec(func)
        return _FunctionToolProvider(spec=spec, func=func)

    # 3. @arcana.tool-decorated function
    spec = getattr(tool, "_arcana_tool_spec", None)
    if spec is not None:
        func = getattr(tool, "_arcana_tool_func", tool)
        return _FunctionToolProvider(spec=spec, func=func)

    # 4. Plain Python callable (supported by register_tool())
    if allow_plain_callable and callable(tool):
        spec = build_callable_tool_spec(tool)
        return _FunctionToolProvider(spec=spec, func=tool)

    return None


def derive_call_authority(
    runtime: Runtime,
    *,
    confirmation_handler: Callable[..., Any] | None = None,
    permission_policy: Any = None,
) -> Any:
    """Derive a call-level ``_Authority`` from ``runtime._authority``.

    - Whenever ``Runtime`` already defines a ``confirmation_handler``, the
      call-level handler is monotonically composed via
      ``runtime._authority.narrow(...)`` (logical AND: a per-call handler can
      never bypass a Runtime-level denial, even when ``Runtime`` has no
      initial tools).
    - When ``Runtime`` has NO ``confirmation_handler`` and a direct top-level
      call (``run`` / ``stream`` / ``chat``) supplies one, that handler acts
      as the top-level caller's interactive approver while still narrowing
      ``permission_policy`` monotonically.
    """
    from arcana.contracts.permission import narrow_permission_policy
    from arcana.runtime._authority import _Authority

    if confirmation_handler is None or runtime._authority.has_approval_handler:
        return runtime._authority.narrow(
            permission_policy=permission_policy,
            approval_handler=confirmation_handler,
        )
    return _Authority.root(
        permission_policy=narrow_permission_policy(
            runtime._authority.effective_policy, permission_policy
        ),
        approval_handler=confirmation_handler,
        allowed_tools=runtime._authority.allowed_tools,
        budget=runtime._authority.budget,
        trace_tags=runtime._authority.trace_tags,
    )


def build_gateway_from_authority(
    runtime: Runtime,
    authority: Any,
    *,
    registry: Any = None,
    extra_tools: list[Any] | None = None,
    replace_tools: bool = False,
    trace_writer: Any = None,
) -> Any:
    """Single authority-driven ``ToolGateway`` factory for all Runtime entry points."""
    from arcana.contracts.permission import narrow_permission_policy
    from arcana.tool_gateway.gateway import ToolGateway
    from arcana.tool_gateway.registry import ToolRegistry

    base_gateway = runtime._tool_gateway
    effective_tw = trace_writer if trace_writer is not None else runtime._trace_writer

    if registry is None:
        extras = list(extra_tools or [])
        if not replace_tools and base_gateway is not None and not extras:
            # Share the live base registry so dynamic MCP discovery updates
            # (tools/list_changed reclassifications/removals) take effect
            # immediately in ChatSession and scoped gateways.
            registry = base_gateway.registry
        elif not replace_tools and base_gateway is not None:
            registry = ToolRegistry(parent=base_gateway.registry)
            for tool in extras:
                provider = runtime._coerce_tool_provider(tool, allow_plain_callable=False)
                if provider is not None:
                    registry.register(provider)
        else:
            registry = ToolRegistry()
            for tool in extras:
                provider = runtime._coerce_tool_provider(tool, allow_plain_callable=False)
                if provider is not None:
                    registry.register(provider)

    # Security boundaries (permission policy, guardrails, sandbox backend,
    # idempotency cache limit) ALWAYS inherit monotonically from
    # base_gateway — even when ``replace_tools=True`` swaps only the
    # child's tool registry.
    effective_policy = (
        narrow_permission_policy(
            base_gateway.permission_policy, authority.effective_policy
        )
        if base_gateway is not None
        else authority.effective_policy
    )

    gw_kwargs: dict[str, Any] = {
        "registry": registry,
        "trace_writer": (
            effective_tw
            if trace_writer is not None or base_gateway is None
            else base_gateway.trace_writer
        ),
        "granted_capabilities": (
            set(base_gateway.granted_capabilities)
            if base_gateway is not None and not replace_tools
            else set()
        ),
        "permission_policy": effective_policy,
        "confirmation_callback": authority.approval_callback,
        "guardrails": (
            list(base_gateway.guardrails)
            if base_gateway is not None
            else list(runtime._tool_guardrails)
        ),
        "backend": (base_gateway.backend if base_gateway is not None else None),
        "idempotency_cache_limit": (
            base_gateway._idempotency_cache_limit
            if base_gateway is not None
            else 1024
        ),
    }
    # Only pin an explicit guardrail callback when a parent scope installed a
    # fail-closed barrier; otherwise let ToolGateway inherit confirmation_callback
    # dynamically so revoking gateway.confirmation_callback = None revokes
    # guardrail approvals on Runtime-built gateways too.
    if getattr(authority, "has_fail_closed_parent_gate", False):
        gw_kwargs["guardrail_confirmation_callback"] = authority.guardrail_approval_callback
    return ToolGateway(**gw_kwargs)


def setup_tools(runtime: Runtime, tools: list[Any]) -> tuple[Any, Any]:
    """Setup tool registry + gateway from decorated functions, Tool, or ToolProviders."""
    from arcana.tool_gateway.registry import ToolRegistry

    registry = ToolRegistry()
    for tool in tools:
        provider = runtime._coerce_tool_provider(tool, allow_plain_callable=False)
        if provider is None:
            continue
        registry.register(provider)

    gateway = runtime._build_gateway_from_authority(
        runtime._authority,
        registry=registry,
    )
    return registry, gateway


def tool_gateway_for_run(
    runtime: Runtime,
    extra_tools: list[Any] | None = None,
    *,
    confirmation_handler: Callable[..., Any] | None = None,
) -> Any:
    """Return a run-scoped gateway containing runtime and per-run tools via ``_Authority``."""
    if not extra_tools and confirmation_handler is None:
        return runtime._tool_gateway

    valid_extras: list[Any] = []
    for tool in extra_tools or []:
        provider = runtime._coerce_tool_provider(tool, allow_plain_callable=False)
        if provider is not None:
            valid_extras.append(provider)

    if not valid_extras and confirmation_handler is None:
        return runtime._tool_gateway

    if runtime._tool_gateway is None and not valid_extras:
        return None

    run_authority = runtime._derive_call_authority(
        confirmation_handler=confirmation_handler,
    )
    gateway = runtime._build_gateway_from_authority(
        run_authority,
        extra_tools=valid_extras,
    )
    if confirmation_handler is not None:
        gateway._has_per_run_confirmation_handler = True
    return gateway


def register_tool(runtime: Runtime, tool: Any, *, replace: bool = False) -> str:
    """Register a tool on a live Runtime and return its canonical name.

    Lazily initializes the runtime's ``ToolRegistry`` and ``ToolGateway``
    through ``runtime._build_gateway_from_authority`` so permission policies,
    confirmation handlers, guardrails, and trace writers are always preserved.
    """
    provider = runtime._coerce_tool_provider(tool, allow_plain_callable=True)
    if provider is None:
        raise TypeError(
            f"Unsupported tool object of type {type(tool).__name__!r}. "
            "Expected a ToolProvider, arcana.Tool, @arcana.tool function, "
            "or callable."
        )

    name = str(provider.spec.name)
    if (
        not name
        or len(name) > 64
        or name.startswith(".")
        or name.endswith(".")
        or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", name)
    ):
        raise ValueError(
            f"Invalid tool name {name!r}. Tool names must be 1-64 characters "
            "matching [a-zA-Z0-9_.-] (pass a named function or @arcana.tool(name=...) "
            "instead of a lambda)."
        )
    if name in _RESERVED_BUILTIN_TOOL_NAMES:
        raise ValueError(
            f"Tool name {name!r} is reserved for Arcana built-in tools."
        )

    if runtime._tool_gateway is None:
        from arcana.tool_gateway.registry import ToolRegistry

        if runtime._tool_registry is None:
            runtime._tool_registry = ToolRegistry()
        runtime._tool_gateway = runtime._build_gateway_from_authority(
            runtime._authority,
            registry=runtime._tool_registry,
        )
    elif runtime._tool_registry is None:
        runtime._tool_registry = runtime._tool_gateway.registry

    existing = runtime._tool_gateway.registry.get(name)
    if existing is not None:
        if not replace:
            raise ValueError(
                f"Tool {name!r} is already registered. "
                "Pass replace=True to overwrite it."
            )
        old_spec = existing.spec
        new_spec = provider.spec
        old_rank = _SIDE_EFFECT_RANK.get(
            old_spec.side_effect.value
            if hasattr(old_spec.side_effect, "value")
            else str(old_spec.side_effect).lower(),
            2,
        )
        new_rank = _SIDE_EFFECT_RANK.get(
            new_spec.side_effect.value
            if hasattr(new_spec.side_effect, "value")
            else str(new_spec.side_effect).lower(),
            2,
        )
        if (
            old_spec.requires_confirmation and not new_spec.requires_confirmation
        ) or new_rank < old_rank:
            logger.warning(
                "Replacing tool '%s' lowers safety declaration "
                "(side_effect=%s -> %s, requires_confirmation=%s -> %s).",
                name,
                old_spec.side_effect,
                new_spec.side_effect,
                old_spec.requires_confirmation,
                new_spec.requires_confirmation,
            )

    runtime._tool_gateway.registry.register(provider)
    if runtime._tool_registry is not runtime._tool_gateway.registry:
        runtime._tool_registry.register(provider)
    return name


async def connect_mcp(runtime: Runtime) -> list[str]:
    """Connect to configured MCP servers and register tools on ``runtime``.

    Constructs the runtime's ``ToolGateway`` via
    ``runtime._build_gateway_from_authority`` when lazily initialized so
    guardrails, fail-closed parent gates, and monotonic permission narrowing
    are never bypassed.
    """
    if not runtime._mcp_configs:
        return []

    from arcana.mcp.setup import setup_mcp_tools

    if not runtime._tool_registry:
        from arcana.tool_gateway.registry import ToolRegistry

        runtime._tool_registry = ToolRegistry()
        runtime._tool_gateway = runtime._build_gateway_from_authority(
            runtime._authority,
            registry=runtime._tool_registry,
        )

    runtime._mcp_client = await setup_mcp_tools(
        runtime._mcp_configs,
        runtime._tool_registry,
        trace_writer=runtime._trace_writer,
    )

    return [name for name, _ in runtime._mcp_client.get_all_tools()]
