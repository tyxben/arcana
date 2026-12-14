"""Native Anthropic Claude provider.

Unlike the OpenAI-compatible providers, this module talks directly to the
Anthropic Messages API so that Anthropic-specific features (extended thinking,
prompt caching, etc.) are first-class citizens.

All conversion logic is implemented as **pure functions** that accept and
return plain dicts / Pydantic models, making them easy to unit-test without
network calls.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from arcana.contracts.llm import (
    AnthropicResponseExt,
    LLMRequest,
    LLMResponse,
    ModelConfig,
    StreamChunk,
    ThinkingBlock,
    TokenUsage,
    ToolCallRequest,
)
from arcana.contracts.trace import EventType, TraceEvent
from arcana.gateway.base import (
    AuthenticationError,
    ContentFilterError,
    ContextLengthError,
    ModelNotFoundError,
    ProviderError,
    RateLimitError,
)
from arcana.utils.hashing import canonical_hash

if TYPE_CHECKING:
    from arcana.contracts.trace import TraceContext
    from arcana.trace.writer import TraceWriter

# ---------------------------------------------------------------------------
# Import guard -- anthropic SDK is optional
# ---------------------------------------------------------------------------

try:
    import anthropic

    ANTHROPIC_AVAILABLE = True
except ImportError:
    anthropic = None  # type: ignore[assignment]
    ANTHROPIC_AVAILABLE = False


# ---------------------------------------------------------------------------
# Pure conversion functions
# ---------------------------------------------------------------------------


def _anthropic_method_accepts_param(method: Any, param_name: str) -> bool:
    """Return True if ``method`` accepts ``param_name`` as a keyword argument."""
    try:
        sig = inspect.signature(method)
    except (TypeError, ValueError):
        return True
    if param_name in sig.parameters:
        return True
    return any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        for p in sig.parameters.values()
    )


def _anthropic_sdk_supports_temperature() -> bool:
    """Return True if the installed ``anthropic`` SDK accepts ``temperature`` on ``messages.create``.

    Anthropic Python SDK v2+ (e.g. ``anthropic==2.20.0``) removed top-level
    ``temperature`` from ``AsyncMessages.create`` / ``AsyncMessages.stream``,
    raising ``TypeError`` if passed. Detecting support dynamically keeps
    Arcana compatible across both ``0.x`` and ``2.x`` SDK installs.
    """
    if not ANTHROPIC_AVAILABLE or anthropic is None:
        return True
    try:
        create_fn = anthropic.resources.messages.AsyncMessages.create
    except AttributeError:
        return True
    return _anthropic_method_accepts_param(create_fn, "temperature")


def _filter_unsupported_sdk_params(
    method: Any, params: dict[str, Any]
) -> dict[str, Any]:
    """Drop top-level params rejected by the bound SDK method's signature.

    Preserves all params when ``method`` accepts ``**kwargs`` (e.g. mocks) or
    its signature cannot be inspected.
    """
    try:
        sig = inspect.signature(method)
    except (TypeError, ValueError):
        return params
    if any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        for p in sig.parameters.values()
    ):
        return params
    accepted = set(sig.parameters.keys())
    if all(k in accepted for k in params):
        return params
    return {k: v for k, v in params.items() if k in accepted}


def to_anthropic_request(request: LLMRequest, config: ModelConfig) -> dict[str, Any]:
    """Convert an ``LLMRequest`` + ``ModelConfig`` into Anthropic API params.

    This is a **pure function** with no side-effects, making it trivial to
    test in isolation.
    """

    # -- system message extraction ------------------------------------------
    # Preserve ALL system messages in order (identity prompt, pinned facts,
    # memory / skill injections, etc.) instead of dropping 2nd+ system
    # messages. When ``request.anthropic.system`` is explicitly provided, it
    # comes first and subsequent distinct system messages are appended so
    # runtime injections (such as ``pin`` blocks) are never silently lost.
    system_parts: list[str] = []
    explicit_system: str | None = None
    if request.anthropic and request.anthropic.system:
        explicit_system = request.anthropic.system
        system_parts.append(explicit_system)

    # Separate non-system messages and extract all system messages from the list
    api_messages: list[dict[str, Any]] = []
    for msg in request.messages:
        role = msg.role.value if hasattr(msg.role, "value") else str(msg.role)

        if role == "system":
            text = ""
            if isinstance(msg.content, str):
                text = msg.content
            elif isinstance(msg.content, list):
                parts = [
                    block.text
                    for block in msg.content
                    if hasattr(block, "text") and block.text
                ]
                text = "\n".join(parts)
            if text:
                if explicit_system is not None and text == explicit_system:
                    continue
                system_parts.append(text)
            continue

        converted = _convert_message(msg, role)
        # Anthropic Messages API requires alternating user/assistant roles.
        # Parallel tool calls produce consecutive `role="tool"` messages that
        # each map to `role="user"` with a `tool_result` block; merge adjacent
        # same-role messages so their content blocks sit in one turn.
        if (
            api_messages
            and api_messages[-1]["role"] == converted["role"]
            and isinstance(api_messages[-1].get("content"), list)
            and isinstance(converted.get("content"), list)
        ):
            api_messages[-1]["content"] = [
                *api_messages[-1]["content"],
                *converted["content"],
            ]
        else:
            api_messages.append(converted)

    system_text: str | None = "\n\n".join(system_parts) if system_parts else None

    # -- structured output (response_format) --------------------------------
    # Anthropic has no native response_format param.  Inject the schema into
    # the system prompt so the model returns valid JSON, consistent with the
    # json_object fallback used by DeepSeek / Ollama / Kimi / etc.
    if request.response_format:
        has_user_tools = any(
            (t.get("function") or {}).get("name") != "ask_user"
            and t.get("name") != "ask_user"
            for t in (request.tools or [])
            if isinstance(t, dict)
        )
        if has_user_tools:
            timing_note = (
                "First use the available tools to gather all required facts. "
                "When you are ready to deliver your final answer (with no more tool calls), "
                "You MUST respond with valid JSON matching this exact schema:\n"
            )
        else:
            timing_note = (
                "You MUST respond with valid JSON matching this exact schema:\n"
            )
        schema_instruction = (
            f"\n\n{timing_note}"
            f"```json\n{json.dumps(request.response_format, indent=2)}\n```\n"
            "Populate every field strictly from observed facts or tool results; "
            "never invent placeholder values. Return ONLY the JSON object, no other text."
        )
        if system_text:
            system_text += schema_instruction
        else:
            system_text = schema_instruction.lstrip("\n")

    # -- build params -------------------------------------------------------
    params: dict[str, Any] = {
        "model": config.model_id,
        "max_tokens": config.max_tokens,
        "messages": api_messages,
    }

    if system_text:
        # Prompt caching: convert system to content block list with cache_control
        # on the last block. This tells Anthropic to cache the system prompt prefix,
        # saving ~90% of input tokens on subsequent turns.
        prompt_caching = (
            request.anthropic
            and request.anthropic.prompt_caching is not False
        ) or (request.anthropic is None)
        if prompt_caching:
            params["system"] = [
                {
                    "type": "text",
                    "text": system_text,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        else:
            params["system"] = system_text

    # Temperature -- but NOT when extended thinking is enabled
    thinking_enabled = (
        request.anthropic
        and request.anthropic.thinking
        and request.anthropic.thinking.enabled
    )

    if (
        not thinking_enabled
        and config.temperature is not None
        and _anthropic_sdk_supports_temperature()
    ):
        params["temperature"] = config.temperature

    # Extended thinking
    if thinking_enabled:
        budget = (
            request.anthropic.thinking.budget_tokens
            if request.anthropic
            and request.anthropic.thinking
            and request.anthropic.thinking.budget_tokens
            else config.max_tokens
        )
        params["thinking"] = {
            "type": "enabled",
            "budget_tokens": budget,
        }

    # Tools
    prompt_caching = (
        request.anthropic
        and request.anthropic.prompt_caching is not False
    ) or (request.anthropic is None)
    if request.tools:
        converted_tools = [_convert_tool_def(t) for t in request.tools]
        # Prompt caching: mark the last tool definition with cache_control
        # so that the entire tool schema prefix is cached across turns.
        if prompt_caching and converted_tools:
            converted_tools[-1]["cache_control"] = {"type": "ephemeral"}
        params["tools"] = converted_tools

    # Prompt caching for multi-turn conversation history (v1.4.0, DSH-inspired):
    # Mark the last non-thinking content block of the trailing message so the
    # entire prior conversation prefix is cached across turns (90% discount),
    # while staying within Anthropic's 4-breakpoint limit (system + tools +
    # history <= 3). Single-turn requests (len < 2) are left untouched.
    if prompt_caching and len(api_messages) >= 2:
        existing_cc = 0
        sys_val = params.get("system")
        if isinstance(sys_val, list):
            existing_cc += sum(
                1 for b in sys_val if isinstance(b, dict) and "cache_control" in b
            )
        tools_val = params.get("tools")
        if isinstance(tools_val, list):
            existing_cc += sum(
                1 for t in tools_val if isinstance(t, dict) and "cache_control" in t
            )
        for m in api_messages:
            c = m.get("content")
            if isinstance(c, list):
                existing_cc += sum(
                    1 for b in c if isinstance(b, dict) and "cache_control" in b
                )

        if existing_cc < 4:
            # Walk backward to place one breakpoint on the latest cacheable block.
            for idx in range(len(api_messages) - 1, -1, -1):
                msg_dict = api_messages[idx]
                content = msg_dict.get("content")
                if isinstance(content, str) and content:
                    api_messages[idx] = {
                        **msg_dict,
                        "content": [
                            {
                                "type": "text",
                                "text": content,
                                "cache_control": {"type": "ephemeral"},
                            }
                        ],
                    }
                    break
                if isinstance(content, list) and content:
                    target_bidx: int | None = None
                    for bidx in range(len(content) - 1, -1, -1):
                        blk = content[bidx]
                        if isinstance(blk, dict) and blk.get("type") not in (
                            "thinking",
                            "redacted_thinking",
                        ):
                            target_bidx = bidx
                            break
                    if target_bidx is not None:
                        new_blocks = list(content)
                        if "cache_control" not in new_blocks[target_bidx]:
                            new_blocks[target_bidx] = {
                                **new_blocks[target_bidx],
                                "cache_control": {"type": "ephemeral"},
                            }
                            api_messages[idx] = {**msg_dict, "content": new_blocks}
                        break

    # Seed
    if config.seed is not None:
        params["metadata"] = {"user_id": str(config.seed)}

    # Extra params pass-through
    if config.extra_params:
        params.update(config.extra_params)

    return params


def _anthropic_usage(
    *,
    input_tokens: int,
    output_tokens: int,
    cache_creation: int = 0,
    cache_read: int = 0,
) -> TokenUsage:
    """Build ``TokenUsage`` from Anthropic usage fields.

    Anthropic reports prompt-cache traffic *outside* ``input_tokens``:
    ``input_tokens`` only counts uncached input, while
    ``cache_creation_input_tokens`` / ``cache_read_input_tokens`` carry the
    rest. ``prompt_tokens`` here is the full input the model processed
    (matching OpenAI semantics, where cached tokens are a subset of
    ``prompt_tokens``), so budgets and cost estimates never silently drop
    cached input. The cache split stays available on the dedicated fields.
    """
    prompt_total = input_tokens + cache_creation + cache_read
    return TokenUsage(
        prompt_tokens=prompt_total,
        completion_tokens=output_tokens,
        total_tokens=prompt_total + output_tokens,
        cache_creation_input_tokens=cache_creation or None,
        cache_read_input_tokens=cache_read or None,
    )


def from_anthropic_response(raw: Any) -> LLMResponse:
    """Convert an Anthropic ``Message`` object into an ``LLMResponse``.

    Pure function -- accepts *any* object with the right attributes so that
    it can be tested with simple mocks.
    """

    content_text: str | None = None
    tool_calls: list[ToolCallRequest] = []
    thinking_blocks: list[ThinkingBlock] = []

    for block in raw.content:
        block_type = getattr(block, "type", None)

        if block_type == "text":
            # Concatenate multiple text blocks (rare but possible)
            if content_text is None:
                content_text = block.text
            else:
                content_text += block.text

        elif block_type == "thinking":
            thinking_blocks.append(ThinkingBlock(thinking=block.thinking))

        elif block_type == "tool_use":
            tool_calls.append(
                ToolCallRequest(
                    id=block.id,
                    name=block.name,
                    arguments=json.dumps(block.input) if isinstance(block.input, dict) else str(block.input),
                )
            )

    # Usage -- including prompt caching metrics when available
    cache_creation = getattr(raw.usage, "cache_creation_input_tokens", None)
    cache_read = getattr(raw.usage, "cache_read_input_tokens", None)

    usage = _anthropic_usage(
        input_tokens=raw.usage.input_tokens or 0,
        output_tokens=raw.usage.output_tokens or 0,
        cache_creation=cache_creation or 0,
        cache_read=cache_read or 0,
    )

    # stop_reason mapping
    stop_reason_map: dict[str, str] = {
        "end_turn": "stop",
        "tool_use": "tool_calls",
        "max_tokens": "length",
        "stop_sequence": "stop",
    }
    finish_reason = stop_reason_map.get(raw.stop_reason, raw.stop_reason or "stop")

    # Build response extensions
    anthropic_ext = AnthropicResponseExt(
        thinking_blocks=thinking_blocks if thinking_blocks else None,
        cache_creation_input_tokens=cache_creation if cache_creation else None,
        cache_read_input_tokens=cache_read if cache_read else None,
        stop_reason=raw.stop_reason,
    )

    return LLMResponse(
        content=content_text,
        tool_calls=tool_calls if tool_calls else None,
        usage=usage,
        model=raw.model,
        finish_reason=finish_reason,
        anthropic=anthropic_ext,
    )


def from_anthropic_stream_event(event: Any) -> StreamChunk | None:
    """Convert an Anthropic stream event into a ``StreamChunk`` or ``None``.

    Pure function. Returns ``None`` for events we don't care about
    (e.g. ``message_start``, ``content_block_start``).
    """

    event_type = getattr(event, "type", None)

    # -- content_block_delta ------------------------------------------------
    if event_type == "content_block_delta":
        delta = event.delta
        delta_type = getattr(delta, "type", None)

        if delta_type == "text_delta":
            return StreamChunk(type="text_delta", text=delta.text)

        if delta_type == "thinking_delta":
            return StreamChunk(type="thinking_delta", thinking=delta.thinking)

        if delta_type == "input_json_delta":
            return StreamChunk(
                type="tool_call_delta",
                arguments_delta=delta.partial_json,
            )

    # -- content_block_start (capture tool_use id + name) -------------------
    if event_type == "content_block_start":
        block = getattr(event, "content_block", None)
        if block and getattr(block, "type", None) == "tool_use":
            return StreamChunk(
                type="tool_call_delta",
                tool_call_id=block.id,
                tool_name=block.name,
            )

    # -- message_delta (final usage) ----------------------------------------
    if event_type == "message_delta":
        usage_info = getattr(event, "usage", None)
        if usage_info:
            # Input / cache counts usually arrive on message_start; some
            # servers (and newer API versions) repeat them cumulatively here.
            # ``AnthropicProvider.stream`` merges both sources.
            return StreamChunk(
                type="usage",
                usage=_anthropic_usage(
                    input_tokens=getattr(usage_info, "input_tokens", 0) or 0,
                    output_tokens=getattr(usage_info, "output_tokens", 0) or 0,
                    cache_creation=getattr(usage_info, "cache_creation_input_tokens", 0) or 0,
                    cache_read=getattr(usage_info, "cache_read_input_tokens", 0) or 0,
                ),
            )

    # -- message_stop -------------------------------------------------------
    if event_type == "message_stop":
        return StreamChunk(type="done")

    return None


# ---------------------------------------------------------------------------
# Error mapping
# ---------------------------------------------------------------------------


def _map_anthropic_error(exc: Exception) -> ProviderError:
    """Map an ``anthropic`` SDK exception to our ``ProviderError`` hierarchy."""

    if not ANTHROPIC_AVAILABLE:
        return ProviderError(str(exc), provider="anthropic")

    if isinstance(exc, anthropic.RateLimitError):
        return RateLimitError(str(exc), provider="anthropic")

    if isinstance(exc, anthropic.AuthenticationError):
        return AuthenticationError(
            f"Anthropic authentication failed. Check your API key. "
            f"Pass it directly: Runtime(providers={{'anthropic': 'your-key'}}) "
            f"or set the ANTHROPIC_API_KEY environment variable. "
            f"Original error: {exc}",
            provider="anthropic",
        )

    if isinstance(exc, anthropic.NotFoundError):
        return ModelNotFoundError(
            f"{exc}. Known Anthropic models: claude-opus-4-20250514, claude-sonnet-4-20250514, claude-haiku-4-20250414. "
            f"Check available models at https://docs.anthropic.com/en/docs/about-claude/models",
            provider="anthropic",
        )

    if isinstance(exc, anthropic.BadRequestError):
        msg = str(exc).lower()
        if "content" in msg and ("filter" in msg or "safety" in msg or "block" in msg):
            return ContentFilterError(str(exc), provider="anthropic")
        if "context" in msg or "token" in msg:
            return ContextLengthError(str(exc), provider="anthropic")
        return ProviderError(str(exc), provider="anthropic", retryable=False, status_code=400)

    # Connection / timeout errors are retryable
    if isinstance(exc, (anthropic.APIConnectionError, anthropic.APITimeoutError)):
        return ProviderError(str(exc), provider="anthropic", retryable=True)

    # Overloaded (529) is retryable
    if isinstance(exc, anthropic.APIStatusError):
        status = getattr(exc, "status_code", None)
        retryable = status in (429, 502, 503, 504, 529) if status else False
        return ProviderError(
            str(exc), provider="anthropic", retryable=retryable, status_code=status
        )

    # Fallback
    return ProviderError(str(exc), provider="anthropic")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _parse_tool_input(raw_args: Any) -> dict[str, Any]:
    """Parse tool-call arguments into the dict required by Anthropic ``tool_use``."""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return parsed
            return {"value": parsed}
        except json.JSONDecodeError:
            return {"raw": raw_args}
    return {}


def _convert_message(msg: Any, role: str) -> dict[str, Any]:
    """Convert a single ``Message`` into an Anthropic API message dict."""

    # Tool results are sent as ``user`` messages with tool_result blocks
    if role == "tool":
        if isinstance(msg.content, str):
            tool_content: Any = msg.content
        elif isinstance(msg.content, list):
            tool_content = [_convert_content_block(b) for b in msg.content]
        else:
            tool_content = ""
        return {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id or "",
                    "content": tool_content,
                }
            ],
        }

    # Build content blocks
    blocks: list[dict[str, Any]] = []
    if isinstance(msg.content, str):
        # Omit empty text blocks when assistant carries tool_calls (Anthropic rejects empty text)
        if msg.content or not getattr(msg, "tool_calls", None):
            blocks.append({"type": "text", "text": msg.content})
    elif isinstance(msg.content, list):
        blocks.extend(_convert_content_block(b) for b in msg.content)
    elif not getattr(msg, "tool_calls", None):
        blocks.append({"type": "text", "text": ""})

    # Assistant messages with tool_calls -> append Anthropic tool_use blocks
    if role == "assistant" and getattr(msg, "tool_calls", None):
        for tc in msg.tool_calls:
            if isinstance(tc, dict):
                tc_id = tc.get("id", "")
                tc_name = tc.get("name", "")
                raw_args = tc.get("arguments", "")
            else:
                tc_id = getattr(tc, "id", "")
                tc_name = getattr(tc, "name", "")
                raw_args = getattr(tc, "arguments", "")
            blocks.append(
                {
                    "type": "tool_use",
                    "id": tc_id,
                    "name": tc_name,
                    "input": _parse_tool_input(raw_args),
                }
            )

    if not blocks:
        blocks.append({"type": "text", "text": ""})

    return {"role": role, "content": blocks}


def _convert_content_block(block: Any) -> dict[str, Any]:
    """Convert a ``ContentBlock`` into an Anthropic content block dict."""

    block_type = getattr(block, "type", "text")

    if block_type == "text":
        return {"type": "text", "text": block.text or ""}

    if block_type == "image":
        source = block.source
        if source and source.type == "base64":
            return {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": source.media_type or "image/png",
                    "data": source.data or "",
                },
            }
        if source and source.type == "url":
            return {
                "type": "image",
                "source": {
                    "type": "url",
                    "url": source.url or "",
                },
            }
        return {"type": "text", "text": "[image]"}

    if block_type == "image_url":
        # OpenAI-compatible image_url -> Anthropic image format
        image_url = getattr(block, "image_url", None) or {}
        url = image_url.get("url", "") if isinstance(image_url, dict) else ""
        if url.startswith("data:"):
            # Parse data URI: data:<mime>;base64,<data>
            # Format: "data:image/png;base64,iVBOR..."
            try:
                header, data = url.split(",", 1)
                mime = header.split(":")[1].split(";")[0]
            except (ValueError, IndexError):
                mime = "image/png"
                data = ""
            return {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": mime,
                    "data": data,
                },
            }
        if url.startswith(("http://", "https://")):
            return {
                "type": "image",
                "source": {
                    "type": "url",
                    "url": url,
                },
            }
        return {"type": "text", "text": "[image]"}

    if block_type == "tool_use":
        return {
            "type": "tool_use",
            "id": block.tool_use_id or "",
            "name": block.name or "",
            "input": json.loads(block.arguments) if block.arguments else {},
        }

    if block_type == "tool_result":
        return {
            "type": "tool_result",
            "tool_use_id": block.tool_call_id or "",
            "content": block.content or "",
        }

    if block_type == "thinking":
        return {"type": "thinking", "thinking": block.thinking or ""}

    if block_type == "document":
        return {
            "type": "document",
            "source": {
                "type": "base64",
                "media_type": block.document_type or "application/pdf",
                "data": block.document_data or "",
            },
        }

    # Fallback
    return {"type": "text", "text": getattr(block, "text", "") or ""}


def _convert_tool_def(tool: dict[str, Any]) -> dict[str, Any]:
    """Convert an OpenAI-format tool definition to Anthropic format.

    OpenAI format::

        {"type": "function", "function": {"name": ..., "description": ..., "parameters": ...}}

    Anthropic format::

        {"name": ..., "description": ..., "input_schema": ...}
    """

    if "function" in tool:
        func = tool["function"]
        return {
            "name": func.get("name", ""),
            "description": func.get("description", ""),
            "input_schema": func.get("parameters", {"type": "object", "properties": {}}),
        }

    # Already in Anthropic format or unknown -- pass through
    return tool


# ---------------------------------------------------------------------------
# AnthropicProvider class
# ---------------------------------------------------------------------------


class AnthropicProvider:
    """Native Anthropic Claude provider.

    Implements the ``BaseProvider`` protocol defined in ``gateway.base``
    by talking directly to the Anthropic Messages API.  This enables
    first-class support for extended thinking, prompt caching, and other
    Anthropic-only features.
    """

    def __init__(
        self,
        api_key: str,
        trace_writer: TraceWriter | None = None,
        *,
        base_url: str | None = None,
        default_model: str | None = None,
        default_temperature: float | None = None,
        max_retries: int = 0,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        if not ANTHROPIC_AVAILABLE:
            raise ImportError(
                "anthropic SDK is required for the Anthropic provider but not installed. "
                "Install with: pip install anthropic  (or: uv add anthropic)"
            )
        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "max_retries": max_retries,
        }
        if base_url:
            client_kwargs["base_url"] = base_url
        if extra_headers:
            client_kwargs["default_headers"] = dict(extra_headers)
        self._client = anthropic.AsyncAnthropic(**client_kwargs)
        self._trace_writer = trace_writer
        self._default_model = default_model or "claude-sonnet-4-20250514"
        self._default_temperature = default_temperature

    @property
    def default_model(self) -> str:
        return self._default_model

    # -- BaseProvider protocol properties -----------------------------------

    @property
    def provider_name(self) -> str:
        return "anthropic"

    @property
    def supported_models(self) -> list[str]:
        return [
            "claude-opus-4-20250514",
            "claude-sonnet-4-20250514",
            "claude-haiku-4-20250414",
        ]

    def _write_llm_trace(
        self,
        *,
        request_digest: str,
        content: str | None,
        usage: TokenUsage,
        model: str,
        trace_ctx: TraceContext | None,
    ) -> None:
        if not (self._trace_writer and trace_ctx):
            return
        response_digest = canonical_hash(
            {
                "content": content,
                "usage": usage.model_dump(),
            }
        )
        event = TraceEvent(
            run_id=trace_ctx.run_id,
            task_id=trace_ctx.task_id,
            step_id=trace_ctx.new_step_id(),
            timestamp=datetime.now(UTC),
            event_type=EventType.LLM_CALL,
            llm_request_digest=request_digest,
            llm_response_digest=response_digest,
            model=model,
            metadata={"provider": self.provider_name},
        )
        self._trace_writer.write(event)

    # -- generate -----------------------------------------------------------

    async def generate(
        self,
        request: LLMRequest,
        config: ModelConfig,
        trace_ctx: TraceContext | None = None,
    ) -> LLMResponse:
        """Send a non-streaming request and return the full response."""
        if config.temperature is None and self._default_temperature is not None:
            config = config.model_copy(update={"temperature": self._default_temperature})
        params = to_anthropic_request(request, config)
        request_digest = canonical_hash(
            {
                "model": config.model_id,
                "messages": params.get("messages", []),
                "temperature": params.get("temperature"),
            }
        )
        call_params = _filter_unsupported_sdk_params(
            self._client.messages.create, params
        )
        try:
            raw = await self._client.messages.create(
                **call_params, timeout=config.timeout_ms / 1000,
            )
        except Exception as exc:
            raise _map_anthropic_error(exc) from exc
        response = from_anthropic_response(raw)
        self._write_llm_trace(
            request_digest=request_digest,
            content=response.content,
            usage=response.usage,
            model=response.model or config.model_id,
            trace_ctx=trace_ctx,
        )
        return response

    # -- stream -------------------------------------------------------------

    async def stream(
        self,
        request: LLMRequest,
        config: ModelConfig,
        trace_ctx: TraceContext | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream the response, yielding ``StreamChunk`` objects."""
        if config.temperature is None and self._default_temperature is not None:
            config = config.model_copy(update={"temperature": self._default_temperature})
        params = to_anthropic_request(request, config)
        request_digest = canonical_hash(
            {
                "model": config.model_id,
                "messages": params.get("messages", []),
                "temperature": params.get("temperature"),
            }
        )
        # Cumulative usage counters. message_start carries input + cache
        # counts; message_delta carries output (and, on some servers, a
        # cumulative repeat of the input/cache counts). Take the max per field.
        usage_counts = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        }

        def _merge_usage(raw_usage: Any) -> None:
            for field_name in usage_counts:
                value = getattr(raw_usage, field_name, None)
                if isinstance(value, int) and value > usage_counts[field_name]:
                    usage_counts[field_name] = value

        def _current_usage() -> TokenUsage:
            return _anthropic_usage(
                input_tokens=usage_counts["input_tokens"],
                output_tokens=usage_counts["output_tokens"],
                cache_creation=usage_counts["cache_creation_input_tokens"],
                cache_read=usage_counts["cache_read_input_tokens"],
            )

        active_tool_id: str | None = None
        text_parts: list[str] = []
        stream_model = config.model_id

        call_params = _filter_unsupported_sdk_params(
            self._client.messages.stream, params
        )
        try:
            async with self._client.messages.stream(
                **call_params, timeout=config.timeout_ms / 1000,
            ) as stream:
                async for event in stream:
                    event_type = getattr(event, "type", None)
                    if event_type == "message_start":
                        msg_obj = getattr(event, "message", None)
                        if msg_obj is not None:
                            if getattr(msg_obj, "model", None):
                                stream_model = msg_obj.model
                            msg_usage = getattr(msg_obj, "usage", None)
                            if msg_usage is not None:
                                _merge_usage(msg_usage)
                        continue

                    chunk = from_anthropic_stream_event(event)
                    if chunk is None:
                        continue

                    if chunk.type == "text_delta" and chunk.text:
                        text_parts.append(chunk.text)
                    elif chunk.type == "tool_call_delta":
                        if chunk.tool_call_id:
                            active_tool_id = chunk.tool_call_id
                        elif active_tool_id is not None:
                            chunk = chunk.model_copy(update={"tool_call_id": active_tool_id})
                    elif chunk.type == "usage" and chunk.usage is not None:
                        raw_delta_usage = getattr(event, "usage", None)
                        if raw_delta_usage is not None:
                            _merge_usage(raw_delta_usage)
                        chunk = StreamChunk(type="usage", usage=_current_usage())
                    yield chunk
        except Exception as exc:
            raise _map_anthropic_error(exc) from exc

        self._write_llm_trace(
            request_digest=request_digest,
            content="".join(text_parts) if text_parts else None,
            usage=_current_usage(),
            model=stream_model,
            trace_ctx=trace_ctx,
        )

    # -- close --------------------------------------------------------------

    async def close(self) -> None:
        """Close the underlying HTTP client to release connection pool resources."""
        if self._client is not None:
            await self._client.close()

    # -- health_check -------------------------------------------------------

    async def health_check(self) -> bool:
        """Verify connectivity by sending a minimal request."""

        try:
            await self._client.messages.create(
                model="claude-haiku-4-20250414",
                max_tokens=1,
                messages=[{"role": "user", "content": "hi"}],
            )
            return True
        except Exception:
            return False
