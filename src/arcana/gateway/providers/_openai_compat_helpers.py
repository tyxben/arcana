"""Internal wire-protocol, text-tool fallback, response, and error helpers
for ``OpenAICompatibleProvider``.

Extracted from ``openai_compatible.py`` to keep provider orchestration
separate from OpenAI wire serialization, degraded prompt-based tool calling,
response/usage parsing, and exception classification.

Layering: gateway provider internal helper — must NEVER import ``arcana.sdk``
or ``arcana.runtime_core`` at runtime (AST Redline 3).
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from arcana.contracts.llm import (
    LLMRequest,
    LLMResponse,
    ModelConfig,
    TokenUsage,
    ToolCallRequest,
)
from arcana.gateway.base import (
    AuthenticationError,
    ModelNotFoundError,
    ProviderError,
)
from arcana.utils.models import get_model_capabilities

try:
    from openai import (
        APIConnectionError as APIConnectionError,
    )
    from openai import (
        APIStatusError as APIStatusError,
    )
    from openai import (
        APITimeoutError as APITimeoutError,
    )
    from openai import (
        AuthenticationError as OpenAIAuthenticationError,
    )
    from openai import (
        BadRequestError as BadRequestError,
    )
    from openai import (
        RateLimitError as RateLimitError,
    )
except ImportError:
    APIConnectionError = None  # type: ignore[assignment,misc]
    APIStatusError = None  # type: ignore[assignment,misc]
    APITimeoutError = None  # type: ignore[assignment,misc]
    BadRequestError = None  # type: ignore[assignment,misc]
    OpenAIAuthenticationError = None  # type: ignore[assignment,misc]
    RateLimitError = None  # type: ignore[assignment,misc]

# ---------------------------------------------------------------------------
# Prompt-based tool-call fallback parser & prompt injection
# ---------------------------------------------------------------------------

# Matches the start of the `{"tool_call": ...}` object the text-tools fallback
# instructs the model to emit (``_generate_with_text_tools``). Whitespace
# between the brace and the key is tolerated; fences and surrounding prose are
# handled by the balanced-brace scan rather than a single regex.
_TOOL_CALL_START_RE = re.compile(r'\{\s*"tool_call"')

_HISTORY_PAIRING_ERROR_PHRASES: tuple[str, ...] = (
    "preceding message",
    "tool_call_id",
    "role 'tool'",
    'role "tool"',
    "must be a response to",
    "must follow",
)

_TOOL_ERROR_PHRASES: tuple[str, ...] = (
    "tool",
    "function",
    "unsupported",
    "invalid",
)

_MODEL_NOT_FOUND_PHRASES: tuple[str, ...] = (
    "model not found",
    "model_not_found",
    "does not exist",
    "invalid model",
)

_RETRYABLE_STATUS_CODES: tuple[int, ...] = (429, 500, 502, 503, 504)
_RETRYABLE_ERROR_TOKENS: tuple[str, ...] = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "timeout",
    "connection",
)


def _extract_balanced_objects(text: str) -> list[str]:
    """Return ``{"tool_call": ...}`` JSON substrings via string-aware brace
    balancing.

    A naive ``\\{.*\\}`` regex breaks on nested braces in ``arguments`` and on
    braces inside string values. This walks each candidate start tracking brace
    depth while ignoring braces inside JSON strings (respecting backslash
    escapes), so nested objects and braces-in-strings are handled correctly.
    """
    objects: list[str] = []
    # Cursor of the furthest already-scanned position. Skipping matches that
    # fall inside it keeps total work O(n): without it, K unbalanced
    # ``{"tool_call"`` starts would each rescan to EOF (O(K*n) — a
    # model-controllable event-loop stall). It also correctly ignores a
    # nested ``{"tool_call"`` that lives inside another call's arguments.
    pos = 0
    for match in _TOOL_CALL_START_RE.finditer(text):
        start = match.start()
        if start < pos:
            continue
        depth = 0
        in_string = False
        escaped = False
        i = start
        for i in range(start, len(text)):
            ch = text[i]
            if escaped:
                escaped = False
                continue
            if ch == "\\":
                escaped = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    objects.append(text[start : i + 1])
                    break
        # Advance past everything scanned (whether or not it balanced) so the
        # next match starts beyond this region.
        pos = i + 1
    return objects


def parse_text_tool_calls(content: str | None) -> list[ToolCallRequest]:
    """Recover tool calls a degraded provider emitted as text JSON.

    When a provider lacks native tool-calling, ``_generate_with_text_tools``
    asks the model to emit ``{"tool_call": {"name": ..., "arguments": {...}}}``
    in the response *text*. This parses those back into ``ToolCallRequest``
    objects so the runtime executes them, instead of returning the raw JSON as
    a final answer (finding F2 — no pseudo-capabilities).

    Robust by design: tolerates markdown fences, surrounding prose, multiple
    blocks, nested braces, braces inside strings, and double-encoded
    ``arguments``. Malformed or non-``tool_call`` JSON is skipped (never
    raises) — an empty list is the correct outcome for a plain text answer.
    Order and multiplicity are preserved.
    """
    if not content:
        return []
    calls: list[ToolCallRequest] = []
    for obj_text in _extract_balanced_objects(content):
        try:
            obj = json.loads(obj_text)
        # RecursionError (json nesting beyond the interpreter limit) is a
        # RuntimeError, not a ValueError -- catch it so over-nested model
        # output is skipped rather than raised (the docstring promises this).
        except (json.JSONDecodeError, ValueError, RecursionError):
            continue
        if not isinstance(obj, dict):
            continue
        tc = obj.get("tool_call")
        if not isinstance(tc, dict):
            continue
        name = tc.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        name = name.strip()
        args = tc.get("arguments", {})
        if isinstance(args, str):
            # Some models double-encode arguments as a JSON string.
            try:
                args = json.loads(args)
            except (json.JSONDecodeError, ValueError, RecursionError):
                args = {}
        if not isinstance(args, dict):
            args = {}
        calls.append(
            ToolCallRequest(
                id=f"call_{uuid.uuid4().hex[:8]}",
                name=name,
                arguments=json.dumps(args, ensure_ascii=False),
            )
        )
    return calls


def build_text_tools_messages(
    tools: list[dict[str, Any]] | None,
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Rewrite OpenAI wire messages for prompt-based tool calling fallback.

    Injects JSON tool schemas into the system prompt and converts native
    ``tool`` / assistant ``tool_calls`` messages into plain text turns so
    providers without native tool support accept the conversation history.
    """
    tool_lines: list[str] = []
    for tool in tools or []:
        fn = tool.get("function", {})
        name = fn.get("name", "unknown")
        desc = fn.get("description", "")
        tool_params = fn.get("parameters", {})
        tool_lines.append(
            f"- {name}: {desc}\n  Parameters: {json.dumps(tool_params, ensure_ascii=False)}"
        )

    tool_instruction = (
        "\n\nYou have access to the following tools. To call a tool, "
        "output a JSON block in this exact format:\n"
        '```json\n{"tool_call": {"name": "<tool_name>", "arguments": {<args>}}}\n```\n\n'
        "Available tools:\n" + "\n".join(tool_lines)
    )

    clean_messages: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "")
        if role == "tool":
            tool_content = msg.get("content", "")
            clean_messages.append(
                {
                    "role": "user",
                    "content": f"[Tool result]: {tool_content}",
                }
            )
        elif role == "assistant" and msg.get("tool_calls"):
            calls = msg["tool_calls"]
            call_text = ", ".join(
                f"{c.get('function', {}).get('name', '?')}(...)" for c in calls
            )
            clean_messages.append(
                {
                    "role": "assistant",
                    "content": msg.get("content") or f"[Called tools: {call_text}]",
                }
            )
        elif role == "system":
            clean_messages.append(
                {
                    "role": "system",
                    "content": (msg.get("content") or "") + tool_instruction,
                }
            )
        else:
            clean_messages.append(msg)

    return clean_messages


# ---------------------------------------------------------------------------
# Content block & message wire conversion helpers
# ---------------------------------------------------------------------------


def _convert_content_blocks_openai(blocks: list[Any]) -> list[dict[str, Any]]:
    """Convert Arcana ContentBlock dicts/objects to OpenAI content block format.

    Handles both serialized dicts (from ``model_dump()``) and live
    ``ContentBlock`` instances.

    OpenAI content blocks look like:

    * ``{"type": "text", "text": "..."}``
    * ``{"type": "image_url", "image_url": {"url": "..."}}``
    """
    result: list[dict[str, Any]] = []
    for block in blocks:
        if isinstance(block, dict):
            btype = block.get("type", "text")
        else:
            btype = getattr(block, "type", "text")

        if btype == "text":
            text = (
                block.get("text", "")
                if isinstance(block, dict)
                else (getattr(block, "text", "") or "")
            )
            result.append({"type": "text", "text": text})

        elif btype == "image_url":
            if isinstance(block, dict):
                image_url = block.get("image_url") or {}
            else:
                image_url = getattr(block, "image_url", None) or {}
            result.append({"type": "image_url", "image_url": image_url})

        elif btype == "image":
            # Anthropic-native image -> convert to OpenAI image_url format
            if isinstance(block, dict):
                source = block.get("source") or {}
            else:
                source = getattr(block, "source", None)
                source = (
                    source.model_dump()
                    if source is not None and hasattr(source, "model_dump")
                    else (source or {})
                )

            source_type = (
                source.get("type", "base64") if isinstance(source, dict) else "base64"
            )
            if source_type == "base64":
                media_type = (
                    (source.get("media_type") or "image/png")
                    if isinstance(source, dict)
                    else "image/png"
                )
                data = (source.get("data") or "") if isinstance(source, dict) else ""
                url = f"data:{media_type};base64,{data}"
            else:
                url = (source.get("url") or "") if isinstance(source, dict) else ""
            result.append({"type": "image_url", "image_url": {"url": url}})

        else:
            # Fallback: pass as text with whatever text is available
            text = (
                block.get("text", "")
                if isinstance(block, dict)
                else (getattr(block, "text", "") or "")
            )
            if text:
                result.append({"type": "text", "text": text})

    return result


def convert_messages_openai(messages: list[Any]) -> list[dict[str, Any]]:
    """Convert Arcana messages to OpenAI chat-completions wire format."""
    result: list[dict[str, Any]] = []
    for msg in messages:
        if hasattr(msg, "model_dump"):
            msg = msg.model_dump()

        # Handle role conversion
        role = msg.get("role", "user")
        if hasattr(role, "value"):  # Enum
            role = role.value

        # Convert content -- may be str, list[ContentBlock dict], or None
        raw_content = msg.get("content", "")
        if isinstance(raw_content, list):
            content: Any = _convert_content_blocks_openai(raw_content)
        else:
            content = raw_content

        converted: dict[str, Any] = {
            "role": role,
            "content": content,
        }

        # Tool messages require tool_call_id (OpenAI format)
        if role == "tool" and msg.get("tool_call_id"):
            converted["tool_call_id"] = msg["tool_call_id"]

        # Assistant messages with tool_calls (OpenAI native format)
        if role == "assistant" and msg.get("tool_calls"):
            raw_calls = msg["tool_calls"]
            openai_calls: list[dict[str, Any]] = []
            for tc in raw_calls:
                if isinstance(tc, dict):
                    tc_id = tc.get("id", "")
                    tc_name = tc.get("name", "")
                    tc_args = tc.get("arguments", "")
                    tc_extra = tc.get("extra_content")
                else:
                    # Pydantic model
                    tc_id = tc.id if hasattr(tc, "id") else ""
                    tc_name = tc.name if hasattr(tc, "name") else ""
                    tc_args = tc.arguments if hasattr(tc, "arguments") else ""
                    tc_extra = getattr(tc, "extra_content", None)
                call_entry: dict[str, Any] = {
                    "id": tc_id,
                    "type": "function",
                    "function": {"name": tc_name, "arguments": tc_args},
                }
                # Preserve Gemini 3 thought_signature / provider extra_content
                if tc_extra:
                    call_entry["extra_content"] = tc_extra
                openai_calls.append(call_entry)
            converted["tool_calls"] = openai_calls
            # OpenAI requires content to be null/None for tool_call messages
            if not converted.get("content"):
                converted["content"] = None

        # Assistant messages with name field
        if msg.get("name"):
            converted["name"] = msg["name"]

        result.append(converted)
    return result


def extract_extra_content(tc: Any) -> dict[str, Any] | None:
    """Extract provider-specific tool-call metadata (e.g. Gemini 3 thought_signature)."""
    extra = getattr(tc, "extra_content", None)
    if isinstance(extra, dict) and extra:
        return dict(extra)
    model_extra = getattr(tc, "model_extra", None)
    if isinstance(model_extra, dict):
        ec = model_extra.get("extra_content")
        if isinstance(ec, dict) and ec:
            return dict(ec)
    return None


# ---------------------------------------------------------------------------
# Request shaping helpers
# ---------------------------------------------------------------------------


def apply_max_tokens(params: dict[str, Any], config: ModelConfig) -> None:
    """Set ``max_completion_tokens`` for OpenAI reasoning models, else ``max_tokens``."""
    if get_model_capabilities(config.model_id).use_max_completion_tokens:
        params["max_completion_tokens"] = config.max_tokens
    else:
        params["max_tokens"] = config.max_tokens


def apply_response_format(
    params: dict[str, Any],
    request: LLMRequest,
    *,
    supports_json_schema: bool,
) -> None:
    """Apply ``response_format`` to API params, auto-downgrading if needed.

    When ``supports_json_schema`` is True (OpenAI, Gemini), send the full
    ``json_schema`` response format. When False (DeepSeek, Ollama, Kimi,
    GLM, MiniMax), fall back to ``json_object`` ONLY when no user tools are
    attached — forcing ``json_object`` during tool turns suppresses tool
    calls. Schema instructions never include copyable dummy placeholder
    examples, preventing models from echoing fabricated defaults.
    """
    if request.response_format:
        # Never combine provider-level structured output (json_schema OR
        # json_object) with user tool definitions on the same turn: both
        # json_object providers (DeepSeek/Kimi/GLM) and native json_schema
        # providers (Gemini 3 / OpenAI) can stall or loop tools when forced
        # to emit JSON while tools are active. ConversationAgent handles
        # tools + response_format via a dedicated final tools=None turn.
        has_user_tools = any(
            (t.get("function") or {}).get("name") != "ask_user"
            for t in (request.tools or [])
            if isinstance(t, dict)
        )
        if has_user_tools:
            return

        if supports_json_schema:
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "response",
                    "schema": request.response_format,
                },
            }
        else:
            params["response_format"] = {"type": "json_object"}

            props = request.response_format.get("properties", {})
            field_names = list(props.keys())
            field_list = ", ".join(f'"{f}"' for f in field_names)
            schema_instruction = (
                "\n\nYou MUST respond with valid JSON matching this exact schema:\n"
                f"```json\n{json.dumps(request.response_format, indent=2)}\n```\n\n"
                f"Required fields: {field_list}\n"
                "You MUST use exactly these field names. Do not rename or omit any fields.\n"
                "- Populate every field strictly from observed facts or tool results in this conversation.\n"
                "- NEVER invent or copy placeholder values (such as '...', 0, 0.0, or dummy strings).\n"
                "- Return ONLY the raw JSON object with no surrounding prose."
            )
            # Messages are already serialized to dicts by convert_messages_openai
            for msg in params.get("messages", []):
                if isinstance(msg, dict) and msg.get("role") == "system":
                    msg["content"] = (msg.get("content") or "") + schema_instruction
                    break
    elif request.response_schema and not request.tools:
        params["response_format"] = {"type": "json_object"}


# ---------------------------------------------------------------------------
# Response & usage parsing helpers
# ---------------------------------------------------------------------------


def extract_usage(raw_usage: Any) -> TokenUsage:
    """Convert an OpenAI-compatible usage object into ``TokenUsage``."""
    cached_tokens: int | None = None
    details = getattr(raw_usage, "prompt_tokens_details", None)
    if details is not None:
        raw_cached = getattr(details, "cached_tokens", None)
        if isinstance(raw_cached, int) and not isinstance(raw_cached, bool):
            cached_tokens = raw_cached
    if cached_tokens is None:
        # DeepSeek also reports prompt_cache_hit_tokens at top level
        raw_hit = getattr(raw_usage, "prompt_cache_hit_tokens", None)
        if isinstance(raw_hit, int) and not isinstance(raw_hit, bool):
            cached_tokens = raw_hit

    prompt_tokens = getattr(raw_usage, "prompt_tokens", None) or 0
    completion_tokens = getattr(raw_usage, "completion_tokens", None) or 0
    total_tokens = getattr(raw_usage, "total_tokens", None)
    if total_tokens is None:
        total_tokens = prompt_tokens + completion_tokens

    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cached_tokens=cached_tokens,
    )


def parse_completion_response(
    response: Any,
    *,
    use_text_tools: bool,
) -> LLMResponse:
    """Convert an OpenAI ChatCompletion response object into ``LLMResponse``."""
    choice = response.choices[0]
    content = choice.message.content

    # Parse tool calls if any (preserving Gemini 3 extra_content / thought_signature)
    tool_calls = None
    if choice.message.tool_calls:
        tool_calls = [
            ToolCallRequest(
                id=tc.id,
                name=tc.function.name,
                arguments=tc.function.arguments,
                extra_content=extract_extra_content(tc),
            )
            for tc in choice.message.tool_calls
        ]

    # Prompt-based tool fallback (finding F2): a degraded provider has no
    # native tool_calls and instead emitted the call as JSON in the text.
    # Recover them here so the runtime actually executes the tool instead
    # of returning the raw JSON as a final answer.
    finish_reason = choice.finish_reason or "stop"
    if use_text_tools and not tool_calls:
        text_calls = parse_text_tool_calls(content)
        if text_calls:
            tool_calls = text_calls
            finish_reason = "tool_calls"

    usage = (
        extract_usage(response.usage)
        if response.usage
        else TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    )

    return LLMResponse(
        content=content,
        tool_calls=tool_calls,
        usage=usage,
        model=response.model,
        finish_reason=finish_reason,
    )


# ---------------------------------------------------------------------------
# Error classification & mapping helpers
# ---------------------------------------------------------------------------


def is_tool_capability_error(exc: Exception, *, has_tools: bool) -> bool:
    """Return True if a 400 error indicates missing native tool-call support.

    Never degrades on message-history pairing 400s (e.g. orphaned
    ``tool_call_id``), which are caller/history errors rather than missing
    provider capability.
    """
    if not has_tools:
        return False
    error_lower = str(exc).lower()
    if any(phrase in error_lower for phrase in _HISTORY_PAIRING_ERROR_PHRASES):
        return False
    return any(phrase in error_lower for phrase in _TOOL_ERROR_PHRASES)


def map_openai_error(
    exc: Exception,
    config: ModelConfig,
    *,
    provider_name: str,
    supported_models: list[str],
) -> ProviderError:
    """Map an OpenAI SDK exception to Arcana's ``ProviderError`` hierarchy."""
    if isinstance(exc, ProviderError):
        return exc
    if OpenAIAuthenticationError is not None and isinstance(
        exc, OpenAIAuthenticationError
    ):
        return AuthenticationError(
            f"Authentication failed on provider '{provider_name}': {exc}",
            provider=provider_name,
        )
    if RateLimitError is not None and isinstance(exc, RateLimitError):
        return ProviderError(
            f"Rate limit hit on provider '{provider_name}': {exc}. "
            f"Wait a moment and retry, or set up a fallback provider.",
            provider=provider_name,
            retryable=True,
            status_code=429,
        )
    if (
        APIConnectionError is not None
        and APITimeoutError is not None
        and isinstance(exc, (APIConnectionError, APITimeoutError))
    ):
        return ProviderError(
            f"Connection error with provider '{provider_name}': {exc}. "
            f"Check your network connection and the provider's status page.",
            provider=provider_name,
            retryable=True,
        )
    if BadRequestError is not None and isinstance(exc, BadRequestError):
        return ProviderError(
            f"Provider '{provider_name}' bad request: {exc}",
            provider=provider_name,
            retryable=False,
            status_code=400,
        )
    error_msg = str(exc)
    error_lower = error_msg.lower()
    if any(phrase in error_lower for phrase in _MODEL_NOT_FOUND_PHRASES):
        model_hint = (
            f"Model '{config.model_id}' not found on provider '{provider_name}'. "
        )
        if supported_models:
            model_hint += f"Known models: {supported_models}. "
        model_hint += "Check available models in your provider's documentation."
        return ModelNotFoundError(model_hint, provider=provider_name)
    status_code = getattr(exc, "status_code", None)
    if (
        status_code == 401
        or "authentication" in error_lower
        or "unauthorized" in error_lower
    ):
        return AuthenticationError(
            f"Authentication failed on provider '{provider_name}': {exc}",
            provider=provider_name,
        )
    retryable = (
        status_code in _RETRYABLE_STATUS_CODES
        if isinstance(status_code, int)
        else any(code in error_lower for code in _RETRYABLE_ERROR_TOKENS)
    )
    return ProviderError(
        f"Provider '{provider_name}' error: {exc}",
        provider=provider_name,
        retryable=retryable,
        status_code=status_code if isinstance(status_code, int) else None,
    )
