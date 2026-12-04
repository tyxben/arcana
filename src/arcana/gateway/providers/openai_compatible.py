"""OpenAI-compatible provider base class.

This module provides a unified implementation for any LLM API that follows
the OpenAI chat completions format. Most modern LLM providers support this:
- DeepSeek
- Gemini (via v1beta/openai endpoint)
- Ollama
- vLLM
- LiteLLM
- Azure OpenAI
- Together AI
- Groq
- etc.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from arcana.contracts.llm import (
    LLMRequest,
    LLMResponse,
    ModelConfig,
    StreamChunk,
    TokenUsage,
    ToolCallRequest,
)
from arcana.contracts.trace import EventType, TraceContext, TraceEvent
from arcana.gateway.base import (
    AuthenticationError,
    ModelGateway,
    ModelNotFoundError,
    ProviderError,
)
from arcana.trace.writer import TraceWriter
from arcana.utils.hashing import canonical_hash

try:
    from openai import (
        APIConnectionError,
        APIStatusError,
        APITimeoutError,
        AsyncOpenAI,
        BadRequestError,
        RateLimitError,
    )
    from openai import (
        AuthenticationError as OpenAIAuthenticationError,
    )

    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    APIConnectionError = None  # type: ignore
    APIStatusError = None  # type: ignore
    APITimeoutError = None  # type: ignore
    BadRequestError = None  # type: ignore
    OpenAIAuthenticationError = None  # type: ignore
    RateLimitError = None  # type: ignore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt-based tool-call fallback parser
# ---------------------------------------------------------------------------

# Matches the start of the `{"tool_call": ...}` object the text-tools fallback
# instructs the model to emit (``_generate_with_text_tools``). Whitespace
# between the brace and the key is tolerated; fences and surrounding prose are
# handled by the balanced-brace scan rather than a single regex.
_TOOL_CALL_START_RE = re.compile(r'\{\s*"tool_call"')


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


# ---------------------------------------------------------------------------
# Content block conversion helpers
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
            text = block.get("text", "") if isinstance(block, dict) else (getattr(block, "text", "") or "")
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
                source = source.model_dump() if source is not None and hasattr(source, "model_dump") else (source or {})

            source_type = source.get("type", "base64") if isinstance(source, dict) else "base64"
            if source_type == "base64":
                media_type = (source.get("media_type") or "image/png") if isinstance(source, dict) else "image/png"
                data = (source.get("data") or "") if isinstance(source, dict) else ""
                url = f"data:{media_type};base64,{data}"
            else:
                url = (source.get("url") or "") if isinstance(source, dict) else ""
            result.append({"type": "image_url", "image_url": {"url": url}})

        else:
            # Fallback: pass as text with whatever text is available
            text = block.get("text", "") if isinstance(block, dict) else (getattr(block, "text", "") or "")
            if text:
                result.append({"type": "text", "text": text})

    return result


@dataclass
class ProviderProfile:
    """Capability profile for an OpenAI-compatible provider.

    Tracks what API features the provider actually supports.
    Capabilities auto-degrade on 400 errors and the result is cached
    for subsequent calls — the provider only fails once per capability.

    Users can also set capabilities explicitly at registration time::

        Runtime(providers={"siliconflow": {
            "api_key": "...", "base_url": "...",
            "tool_calls": False,   # skip native tool calling
        }})
    """

    tool_calls: bool = True        # native function/tool calling
    json_schema: bool = True       # response_format: json_schema
    json_mode: bool = True         # response_format: json_object
    streaming: bool = True         # SSE streaming
    stream_options: bool = True    # stream_options: {include_usage: true}

    # Track which capabilities were auto-degraded (for logging)
    _degraded: set[str] = field(default_factory=set, repr=False)

    def degrade(self, capability: str) -> None:
        """Mark a capability as unsupported after a runtime failure."""
        if hasattr(self, capability) and getattr(self, capability):
            setattr(self, capability, False)
            self._degraded.add(capability)
            logger.info("Provider capability '%s' auto-degraded", capability)


# Pre-built profiles for known providers
PROFILES: dict[str, ProviderProfile] = {
    "openai": ProviderProfile(),
    "gemini": ProviderProfile(),
    "deepseek": ProviderProfile(json_schema=False),
    "ollama": ProviderProfile(json_schema=False, stream_options=False),
    "kimi": ProviderProfile(json_schema=False),
    "glm": ProviderProfile(json_schema=False),
    "minimax": ProviderProfile(json_schema=False),
}


class OpenAICompatibleProvider(ModelGateway):
    """
    Universal provider for OpenAI-compatible APIs.

    This single implementation can be used for any LLM API that follows
    the OpenAI chat completions format. Just provide different base_url
    and api_key for each provider.

    Example:
        # DeepSeek
        deepseek = OpenAICompatibleProvider(
            provider_name="deepseek",
            api_key="sk-xxx",
            base_url="https://api.deepseek.com",
            default_model="deepseek-chat",
        )

        # Gemini
        gemini = OpenAICompatibleProvider(
            provider_name="gemini",
            api_key="AIza-xxx",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            default_model="gemini-2.0-flash",
        )

        # Ollama (local)
        ollama = OpenAICompatibleProvider(
            provider_name="ollama",
            api_key="ollama",  # Ollama doesn't need real key
            base_url="http://localhost:11434/v1",
            default_model="llama3.2",
        )
    """

    def __init__(
        self,
        provider_name: str,
        api_key: str,
        base_url: str,
        default_model: str | None = None,
        supported_models: list[str] | None = None,
        trace_writer: TraceWriter | None = None,
        extra_headers: dict[str, str] | None = None,
        supports_json_schema: bool | None = None,
        profile: ProviderProfile | None = None,
        default_temperature: float | None = None,
        max_retries: int = 0,
    ):
        """
        Initialize the OpenAI-compatible provider.

        Args:
            provider_name: Name of this provider (e.g., "deepseek", "gemini")
            api_key: API key for authentication
            base_url: Base URL of the API (e.g., "https://api.deepseek.com")
            default_model: Default model ID to use
            supported_models: List of supported model IDs (for documentation)
            trace_writer: Optional trace writer for logging
            extra_headers: Optional extra headers to include in requests
            supports_json_schema: Deprecated — use profile instead.
            profile: Capability profile. If None, uses known profile for
                provider_name or a conservative default for custom providers.
            default_temperature: Optional provider-level default temperature
                used when ``ModelConfig.temperature`` is ``None``.
            max_retries: SDK-level retry count passed to ``AsyncOpenAI``.
                Defaults to ``0`` so retries and fallbacks stay explicitly
                controlled by ``ModelGatewayRegistry``.
        """
        if not OPENAI_AVAILABLE:
            raise ImportError(
                "openai package is required but not installed. "
                "Install with: pip install openai  (or: uv add openai)"
            )

        self._provider_name = provider_name
        self._default_model = default_model
        self._default_temperature = default_temperature
        self._max_retries = max_retries
        self._supported_models = supported_models or []
        self.trace_writer = trace_writer

        # Resolve capability profile
        if profile is not None:
            self.profile = profile
        elif provider_name in PROFILES:
            self.profile = ProviderProfile(**PROFILES[provider_name].__dict__)
        else:
            # Conservative default for unknown providers
            self.profile = ProviderProfile(json_schema=False, stream_options=False)

        # Legacy compat: supports_json_schema overrides profile
        if supports_json_schema is not None:
            self.profile.json_schema = supports_json_schema

        # Backward compat property
        self._supports_json_schema = self.profile.json_schema

        # Create AsyncOpenAI client (max_retries=0 by default so SDK does not
        # silently sleep 5-10s retrying before Arcana's fallback chain runs).
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            default_headers=extra_headers,
            max_retries=max_retries,
        )

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def supported_models(self) -> list[str]:
        return self._supported_models

    @property
    def default_model(self) -> str | None:
        return self._default_model

    def _convert_messages(self, messages: list[Any]) -> list[dict[str, Any]]:
        """Convert Arcana messages to OpenAI format."""
        result = []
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
                openai_calls = []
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

    @staticmethod
    def _extract_extra_content(tc: Any) -> dict[str, Any] | None:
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

    def _effective_temperature(self, config: ModelConfig) -> float | None:
        if config.temperature is not None:
            return config.temperature
        return self._default_temperature

    @staticmethod
    def _apply_max_tokens(params: dict[str, Any], config: ModelConfig) -> None:
        """Set ``max_completion_tokens`` for OpenAI reasoning models, else ``max_tokens``."""
        from arcana.utils.models import get_model_capabilities

        if get_model_capabilities(config.model_id).use_max_completion_tokens:
            params["max_completion_tokens"] = config.max_tokens
        else:
            params["max_tokens"] = config.max_tokens

    def _map_openai_error(self, exc: Exception, config: ModelConfig) -> ProviderError:
        """Map an OpenAI SDK exception to Arcana's ``ProviderError`` hierarchy."""
        if isinstance(exc, ProviderError):
            return exc
        if OpenAIAuthenticationError is not None and isinstance(exc, OpenAIAuthenticationError):
            return AuthenticationError(
                f"Authentication failed on provider '{self._provider_name}': {exc}",
                provider=self._provider_name,
            )
        if RateLimitError is not None and isinstance(exc, RateLimitError):
            return ProviderError(
                f"Rate limit hit on provider '{self._provider_name}': {exc}. "
                f"Wait a moment and retry, or set up a fallback provider.",
                provider=self._provider_name,
                retryable=True,
                status_code=429,
            )
        if (
            APIConnectionError is not None
            and APITimeoutError is not None
            and isinstance(exc, (APIConnectionError, APITimeoutError))
        ):
            return ProviderError(
                f"Connection error with provider '{self._provider_name}': {exc}. "
                f"Check your network connection and the provider's status page.",
                provider=self._provider_name,
                retryable=True,
            )
        if BadRequestError is not None and isinstance(exc, BadRequestError):
            return ProviderError(
                f"Provider '{self._provider_name}' bad request: {exc}",
                provider=self._provider_name,
                retryable=False,
                status_code=400,
            )
        error_msg = str(exc)
        error_lower = error_msg.lower()
        if any(
            phrase in error_lower
            for phrase in ["model not found", "model_not_found", "does not exist", "invalid model"]
        ):
            model_hint = (
                f"Model '{config.model_id}' not found on provider '{self._provider_name}'. "
            )
            if self._supported_models:
                model_hint += f"Known models: {self._supported_models}. "
            model_hint += "Check available models in your provider's documentation."
            return ModelNotFoundError(model_hint, provider=self._provider_name)
        status_code = getattr(exc, "status_code", None)
        if status_code == 401 or "authentication" in error_lower or "unauthorized" in error_lower:
            return AuthenticationError(
                f"Authentication failed on provider '{self._provider_name}': {exc}",
                provider=self._provider_name,
            )
        retryable = (
            status_code in (429, 500, 502, 503, 504)
            if isinstance(status_code, int)
            else any(
                code in error_lower
                for code in ["429", "500", "502", "503", "504", "timeout", "connection"]
            )
        )
        return ProviderError(
            f"Provider '{self._provider_name}' error: {exc}",
            provider=self._provider_name,
            retryable=retryable,
            status_code=status_code if isinstance(status_code, int) else None,
        )

    def _apply_response_format(
        self,
        params: dict[str, Any],
        request: LLMRequest,
    ) -> None:
        """Apply response_format to API params, auto-downgrading if needed.

        When ``profile.json_schema`` is True (OpenAI, Gemini), send the full
        ``json_schema`` response format.  When False (DeepSeek, Ollama, Kimi,
        GLM, MiniMax), fall back to ``json_object`` ONLY when no tools are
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

            if self.profile.json_schema:
                params["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "response",
                        "schema": request.response_format,
                    },
                }
            else:
                import json as _json

                params["response_format"] = {"type": "json_object"}

                props = request.response_format.get("properties", {})
                field_names = list(props.keys())
                field_list = ", ".join(f'"{f}"' for f in field_names)
                schema_instruction = (
                    "\n\nYou MUST respond with valid JSON matching this exact schema:\n"
                    f"```json\n{_json.dumps(request.response_format, indent=2)}\n```\n\n"
                    f"Required fields: {field_list}\n"
                    "You MUST use exactly these field names. Do not rename or omit any fields.\n"
                    "- Populate every field strictly from observed facts or tool results in this conversation.\n"
                    "- NEVER invent or copy placeholder values (such as '...', 0, 0.0, or dummy strings).\n"
                    "- Return ONLY the raw JSON object with no surrounding prose."
                )
                # Messages are already serialized to dicts by _convert_messages
                for msg in params.get("messages", []):
                    if isinstance(msg, dict) and msg.get("role") == "system":
                        msg["content"] = (msg.get("content") or "") + schema_instruction
                        break
        elif request.response_schema and not request.tools:
            params["response_format"] = {"type": "json_object"}

    async def generate(
        self,
        request: LLMRequest,
        config: ModelConfig,
        trace_ctx: TraceContext | None = None,
    ) -> LLMResponse:
        """Generate a response from the LLM."""
        # Convert messages
        messages = self._convert_messages(request.messages)

        # Log request digest
        request_digest = canonical_hash({
            "messages": messages,
            "config": config.model_dump(),
        })

        try:
            # Build request parameters
            params: dict[str, Any] = {
                "model": config.model_id,
                "messages": messages,
            }
            self._apply_max_tokens(params, config)
            effective_temp = self._effective_temperature(config)
            if effective_temp is not None:
                params["temperature"] = effective_temp

            # Add seed if specified (for reproducibility)
            if config.seed is not None:
                params["seed"] = config.seed

            # Add response format if schema specified
            self._apply_response_format(params, request)

            # Add tools if supported; otherwise use text-based fallback
            use_text_tools = False
            if request.tools:
                if self.profile.tool_calls:
                    params["tools"] = request.tools
                else:
                    use_text_tools = True

            # Add any extra params from config
            if config.extra_params:
                params.update(config.extra_params)

            if use_text_tools:
                # Profile says no native tools — go straight to text fallback
                response = await self._generate_with_text_tools(
                    request, config, messages,
                )
            else:
                # Make API call with per-request timeout (seconds)
                response = await self.client.chat.completions.create(
                    **params, timeout=config.timeout_ms / 1000,
                )

        except BadRequestError as e:
            # Auto-degrade: if the API rejects tool-related requests because the
            # provider lacks native tool support, mark tool_calls as unsupported
            # and retry via text fallback. Never degrade on message-history
            # pairing 400s (e.g. orphaned tool_call_id), which are caller/history
            # errors rather than missing provider capability.
            error_lower = str(e).lower()
            has_tools = bool(request.tools) and self.profile.tool_calls
            is_history_pairing_error = any(
                phrase in error_lower
                for phrase in [
                    "preceding message",
                    "tool_call_id",
                    "role 'tool'",
                    'role "tool"',
                    "must be a response to",
                    "must follow",
                ]
            )
            is_tool_error = (
                has_tools
                and not is_history_pairing_error
                and any(
                    phrase in error_lower
                    for phrase in ["tool", "function", "unsupported", "invalid"]
                )
            )
            if is_tool_error:
                self.profile.degrade("tool_calls")
                logger.warning(
                    "Provider '%s' rejected tool_calls (400); degraded to prompt-based tools",
                    self._provider_name,
                )
                use_text_tools = True
                response = await self._generate_with_text_tools(
                    request, config, messages,
                )
            else:
                raise self._map_openai_error(e, config) from e
        except Exception as e:
            raise self._map_openai_error(e, config) from e

        # Parse response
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
                    extra_content=self._extract_extra_content(tc),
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

        # Get usage -- including OpenAI cached prompt tokens when available
        cached_tokens: int | None = None
        if response.usage:
            # OpenAI returns cached_tokens inside prompt_tokens_details
            details = getattr(response.usage, "prompt_tokens_details", None)
            if details:
                cached_tokens = getattr(details, "cached_tokens", None)

        usage = TokenUsage(
            prompt_tokens=response.usage.prompt_tokens if response.usage else 0,
            completion_tokens=response.usage.completion_tokens if response.usage else 0,
            total_tokens=response.usage.total_tokens if response.usage else 0,
            cached_tokens=cached_tokens,
        )

        # Create response
        llm_response = LLMResponse(
            content=content,
            tool_calls=tool_calls,
            usage=usage,
            model=response.model,
            finish_reason=finish_reason,
        )

        # Log to trace
        if self.trace_writer and trace_ctx:
            response_digest = canonical_hash({
                "content": content,
                "usage": usage.model_dump(),
            })

            metadata: dict[str, Any] = {"provider": self.provider_name}
            # F5: a silent capability downgrade is exactly the kind of theater
            # the constitution forbids — leave an evidence marker when the
            # prompt-based tool fallback was used, so degradation is a counted,
            # gateable signal rather than only a log line.
            if use_text_tools:
                metadata["used_text_tools"] = True
                metadata["degraded_capabilities"] = ["tool_calls"]

            event = TraceEvent(
                run_id=trace_ctx.run_id,
                task_id=trace_ctx.task_id,
                step_id=trace_ctx.new_step_id(),
                timestamp=datetime.now(UTC),
                event_type=EventType.LLM_CALL,
                llm_request_digest=request_digest,
                llm_response_digest=response_digest,
                model=response.model,
                metadata=metadata,
            )
            self.trace_writer.write(event)

        return llm_response

    async def _generate_with_text_tools(
        self,
        request: LLMRequest,
        config: ModelConfig,
        messages: list[dict[str, Any]],
    ) -> Any:
        """Fallback: inject tool schemas into system prompt as text.

        Used when the provider doesn't support native tool_calls.
        The LLM is asked to output JSON tool calls in the response text,
        which the conversation agent can parse.
        """
        import json as _json

        # Build tool descriptions for the system prompt
        tool_lines: list[str] = []
        for tool in request.tools or []:
            name = tool.get("function", {}).get("name", "unknown")
            desc = tool.get("function", {}).get("description", "")
            tool_params = tool.get("function", {}).get("parameters", {})
            tool_lines.append(
                f"- {name}: {desc}\n  Parameters: {_json.dumps(tool_params, ensure_ascii=False)}"
            )

        tool_instruction = (
            "\n\nYou have access to the following tools. To call a tool, "
            "output a JSON block in this exact format:\n"
            '```json\n{"tool_call": {"name": "<tool_name>", "arguments": {<args>}}}\n```\n\n'
            "Available tools:\n" + "\n".join(tool_lines)
        )

        # Strip tool-role messages (provider doesn't understand them) and
        # inject tool instruction into system prompt
        clean_messages: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "")
            if role == "tool":
                # Convert tool result to user message
                tool_content = msg.get("content", "")
                clean_messages.append({
                    "role": "user",
                    "content": f"[Tool result]: {tool_content}",
                })
            elif role == "assistant" and msg.get("tool_calls"):
                # Convert assistant tool_call to plain text
                calls = msg["tool_calls"]
                call_text = ", ".join(
                    f"{c.get('function', {}).get('name', '?')}(...)" for c in calls
                )
                clean_messages.append({
                    "role": "assistant",
                    "content": msg.get("content") or f"[Called tools: {call_text}]",
                })
            elif role == "system":
                clean_messages.append({
                    "role": "system",
                    "content": (msg.get("content") or "") + tool_instruction,
                })
            else:
                clean_messages.append(msg)

        params: dict[str, Any] = {
            "model": config.model_id,
            "messages": clean_messages,
        }
        self._apply_max_tokens(params, config)
        effective_temp = self._effective_temperature(config)
        if effective_temp is not None:
            params["temperature"] = effective_temp
        if config.extra_params:
            params.update(config.extra_params)

        return await self.client.chat.completions.create(
            **params, timeout=config.timeout_ms / 1000,
        )

    async def batch_generate(
        self,
        requests: list[LLMRequest],
        config: ModelConfig,
        *,
        concurrency: int = 5,
        trace_ctx: TraceContext | None = None,
    ) -> list[LLMResponse | ProviderError]:
        """Generate responses for multiple requests concurrently.

        Uses asyncio.Semaphore to limit concurrent API calls.
        Each request is independent -- failures in one don't affect others.
        Failed requests return the ProviderError instance in that position
        instead of an LLMResponse.

        Args:
            requests: List of LLM requests to process.
            config: Model configuration (shared across all requests).
            concurrency: Maximum number of concurrent API calls (default 5).
            trace_ctx: Optional trace context for logging.

        Returns:
            List of LLMResponse or ProviderError, one per request,
            preserving input order.
        """
        if not requests:
            return []

        semaphore = asyncio.Semaphore(concurrency)

        async def _guarded_generate(request: LLMRequest) -> LLMResponse | ProviderError:
            async with semaphore:
                try:
                    return await self.generate(request, config, trace_ctx)
                except ProviderError as e:
                    return e

        results = await asyncio.gather(
            *[_guarded_generate(req) for req in requests],
        )
        return list(results)

    @staticmethod
    def _extract_usage(raw_usage: Any) -> TokenUsage:
        """Convert an OpenAI-compatible usage object into ``TokenUsage``."""
        cached_tokens: int | None = None
        details = getattr(raw_usage, "prompt_tokens_details", None)
        if details is not None:
            cached_tokens = getattr(details, "cached_tokens", None)
        if cached_tokens is None:
            # DeepSeek also reports prompt_cache_hit_tokens at top level
            cached_tokens = getattr(raw_usage, "prompt_cache_hit_tokens", None)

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

    async def stream(
        self,
        request: LLMRequest,
        config: ModelConfig,
        trace_ctx: TraceContext | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream response chunks using the OpenAI streaming API.

        Yields StreamChunk objects as tokens arrive, enabling real-time
        token-level streaming. Tool call deltas are tracked across chunks
        so each yielded chunk includes the tool_call_id.
        """
        # Prompt-based tool fallback parity (finding F2): when tools are
        # requested but the provider has no native tool support, the streaming
        # API would emit the tool call as plain text and drop it. Delegate to
        # the non-streaming generate() (which runs the text-tools fallback +
        # parser), then re-emit its result as chunks so tool calls survive.
        if request.tools and not self.profile.tool_calls:
            resp = await self.generate(request, config, trace_ctx)
            if resp.content:
                yield StreamChunk(type="text_delta", text=resp.content)
            for tc in resp.tool_calls or []:
                yield StreamChunk(
                    type="tool_call_delta",
                    tool_call_id=tc.id,
                    tool_name=tc.name,
                    arguments_delta=tc.arguments,
                )
            yield StreamChunk(
                type="done",
                usage=resp.usage,
                metadata={
                    "finish_reason": resp.finish_reason,
                    "model": resp.model,
                },
            )
            return

        messages = self._convert_messages(request.messages)
        request_digest = canonical_hash(
            {
                "model": config.model_id,
                "messages": messages,
                "temperature": config.temperature,
            }
        )

        params: dict[str, Any] = {
            "model": config.model_id,
            "messages": messages,
            "stream": True,
        }
        self._apply_max_tokens(params, config)
        effective_temp = self._effective_temperature(config)
        if effective_temp is not None:
            params["temperature"] = effective_temp

        # Only add stream_options if the provider supports it
        if self.profile.stream_options:
            params["stream_options"] = {"include_usage": True}

        if config.seed is not None:
            params["seed"] = config.seed
        self._apply_response_format(params, request)
        if request.tools and self.profile.tool_calls:
            params["tools"] = request.tools
        if config.extra_params:
            params.update(config.extra_params)

        try:
            stream_response = await self.client.chat.completions.create(
                **params, timeout=config.timeout_ms / 1000,
            )
        except Exception as e:
            raise self._map_openai_error(e, config) from e

        # Track tool call state, text, model, and usage across incremental deltas
        tool_call_state: dict[int, dict[str, str]] = {}
        text_parts: list[str] = []
        stream_model = config.model_id
        final_usage: TokenUsage | None = None

        try:
            async for chunk in stream_response:
                if getattr(chunk, "model", None):
                    stream_model = chunk.model

                # Extract usage whenever present — OpenAI sends a final usage-only
                # chunk with empty `choices`, whereas DeepSeek/others attach `usage`
                # directly to the final choice chunk alongside `finish_reason`.
                raw_usage = getattr(chunk, "usage", None)
                chunk_usage = self._extract_usage(raw_usage) if raw_usage else None
                if chunk_usage is not None:
                    final_usage = chunk_usage

                # Usage-only chunk (typically the last one with stream_options)
                if not chunk.choices:
                    if chunk_usage is not None:
                        yield StreamChunk(type="usage", usage=chunk_usage)
                    continue

                choice = chunk.choices[0]
                delta = choice.delta

                # Text content
                if delta.content:
                    text_parts.append(delta.content)
                    yield StreamChunk(type="text_delta", text=delta.content)

                # Tool call deltas (accumulated by index; preserves extra_content)
                if delta.tool_calls:
                    for tc_delta in delta.tool_calls:
                        idx = tc_delta.index
                        if idx not in tool_call_state:
                            tool_call_state[idx] = {"id": "", "name": ""}
                        entry = tool_call_state[idx]
                        if tc_delta.id:
                            entry["id"] = tc_delta.id
                        if tc_delta.function and tc_delta.function.name:
                            entry["name"] = tc_delta.function.name
                        yield StreamChunk(
                            type="tool_call_delta",
                            tool_call_id=entry["id"] or None,
                            tool_name=entry["name"] or None,
                            arguments_delta=(
                                tc_delta.function.arguments
                                if tc_delta.function and tc_delta.function.arguments
                                else None
                            ),
                            extra_content=self._extract_extra_content(tc_delta),
                        )

                # Finish reason signals end of this choice
                if choice.finish_reason:
                    yield StreamChunk(
                        type="done",
                        usage=chunk_usage,
                        metadata={
                            "finish_reason": choice.finish_reason,
                            "model": stream_model,
                        },
                    )
                elif chunk_usage is not None:
                    yield StreamChunk(type="usage", usage=chunk_usage)
        except Exception as e:
            raise self._map_openai_error(e, config) from e

        # Log LLM_CALL trace event for streaming calls (parity with generate())
        if self.trace_writer and trace_ctx:
            usage_for_trace = final_usage or TokenUsage(
                prompt_tokens=0, completion_tokens=0, total_tokens=0
            )
            response_digest = canonical_hash(
                {
                    "content": "".join(text_parts) if text_parts else None,
                    "usage": usage_for_trace.model_dump(),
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
                model=stream_model,
                metadata={"provider": self.provider_name},
            )
            self.trace_writer.write(event)

    async def close(self) -> None:
        """Close the underlying HTTP client to release connection pool resources."""
        if self.client is not None:
            await self.client.close()

    async def health_check(self) -> bool:
        """Check if the API is accessible."""
        try:
            await self.client.models.list()
            return True
        except Exception:
            # Some APIs don't support models.list, try a minimal completion
            try:
                await self.client.chat.completions.create(
                    model=self._default_model or "gpt-3.5-turbo",
                    messages=[{"role": "user", "content": "hi"}],
                    max_tokens=1,
                )
                return True
            except Exception:
                return False


# Pre-configured provider factories for convenience
def create_deepseek_provider(
    api_key: str,
    base_url: str = "https://api.deepseek.com",
    trace_writer: TraceWriter | None = None,
    *,
    default_model: str = "deepseek-chat",
    default_temperature: float | None = None,
    max_retries: int = 0,
    extra_headers: dict[str, str] | None = None,
    profile: ProviderProfile | None = None,
) -> OpenAICompatibleProvider:
    """Create a DeepSeek provider."""
    return OpenAICompatibleProvider(
        provider_name="deepseek",
        api_key=api_key,
        base_url=base_url,
        default_model=default_model,
        supported_models=["deepseek-chat", "deepseek-reasoner"],
        trace_writer=trace_writer,
        extra_headers=extra_headers,
        profile=profile or ProviderProfile(**PROFILES["deepseek"].__dict__),
        default_temperature=default_temperature,
        max_retries=max_retries,
    )


def create_gemini_provider(
    api_key: str,
    base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai",
    trace_writer: TraceWriter | None = None,
    *,
    default_model: str = "gemini-2.5-flash",
    default_temperature: float | None = None,
    max_retries: int = 0,
    extra_headers: dict[str, str] | None = None,
    profile: ProviderProfile | None = None,
) -> OpenAICompatibleProvider:
    """Create a Gemini provider (via OpenAI-compatible endpoint)."""
    return OpenAICompatibleProvider(
        provider_name="gemini",
        api_key=api_key,
        base_url=base_url,
        default_model=default_model,
        supported_models=[
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            "gemini-2.5-flash-lite",
            "gemini-3-flash-preview",
            "gemini-3-pro-preview",
        ],
        trace_writer=trace_writer,
        extra_headers=extra_headers,
        profile=profile or ProviderProfile(**PROFILES["gemini"].__dict__),
        default_temperature=default_temperature,
        max_retries=max_retries,
    )


def create_ollama_provider(
    base_url: str = "http://localhost:11434/v1",
    default_model: str = "llama3.2",
    trace_writer: TraceWriter | None = None,
    *,
    default_temperature: float | None = None,
    max_retries: int = 0,
    extra_headers: dict[str, str] | None = None,
    profile: ProviderProfile | None = None,
) -> OpenAICompatibleProvider:
    """Create an Ollama provider (local)."""
    return OpenAICompatibleProvider(
        provider_name="ollama",
        api_key="ollama",  # Ollama doesn't require a real API key
        base_url=base_url,
        default_model=default_model,
        trace_writer=trace_writer,
        extra_headers=extra_headers,
        profile=profile or ProviderProfile(**PROFILES["ollama"].__dict__),
        default_temperature=default_temperature,
        max_retries=max_retries,
    )


# ---------------------------------------------------------------------------
# Chinese provider factories
# ---------------------------------------------------------------------------


def create_kimi_provider(
    api_key: str,
    trace_writer: TraceWriter | None = None,
    *,
    base_url: str = "https://api.moonshot.cn/v1",
    default_model: str = "kimi-k2-0711-preview",
    default_temperature: float | None = None,
    max_retries: int = 0,
    extra_headers: dict[str, str] | None = None,
    profile: ProviderProfile | None = None,
) -> OpenAICompatibleProvider:
    """Create a Kimi (Moonshot) provider."""
    return OpenAICompatibleProvider(
        provider_name="kimi",
        api_key=api_key,
        base_url=base_url,
        default_model=default_model,
        supported_models=[
            "kimi-k2-0711-preview",
            "kimi-k2-thinking",
            "kimi-for-coding",
            "moonshot-v1-8k",
            "moonshot-v1-32k",
            "moonshot-v1-128k",
        ],
        trace_writer=trace_writer,
        extra_headers=extra_headers,
        profile=profile or ProviderProfile(**PROFILES["kimi"].__dict__),
        default_temperature=default_temperature,
        max_retries=max_retries,
    )


def create_glm_provider(
    api_key: str,
    trace_writer: TraceWriter | None = None,
    *,
    base_url: str = "https://open.bigmodel.cn/api/paas/v4",
    default_model: str = "glm-4.5-flash",
    default_temperature: float | None = None,
    max_retries: int = 0,
    extra_headers: dict[str, str] | None = None,
    profile: ProviderProfile | None = None,
) -> OpenAICompatibleProvider:
    """Create a GLM (Zhipu AI) provider."""
    return OpenAICompatibleProvider(
        provider_name="glm",
        api_key=api_key,
        base_url=base_url,
        default_model=default_model,
        supported_models=["glm-4.5-flash", "glm-4.5", "glm-4-flash", "glm-4-plus"],
        trace_writer=trace_writer,
        extra_headers=extra_headers,
        profile=profile or ProviderProfile(**PROFILES["glm"].__dict__),
        default_temperature=default_temperature,
        max_retries=max_retries,
    )


def create_minimax_provider(
    api_key: str,
    trace_writer: TraceWriter | None = None,
    *,
    base_url: str = "https://api.minimax.chat/v1",
    default_model: str = "abab6.5s-chat",
    default_temperature: float | None = None,
    max_retries: int = 0,
    extra_headers: dict[str, str] | None = None,
    profile: ProviderProfile | None = None,
) -> OpenAICompatibleProvider:
    """Create a MiniMax provider."""
    return OpenAICompatibleProvider(
        provider_name="minimax",
        api_key=api_key,
        base_url=base_url,
        default_model=default_model,
        supported_models=["abab6.5s-chat", "abab6.5-chat", "abab5.5-chat"],
        trace_writer=trace_writer,
        extra_headers=extra_headers,
        profile=profile or ProviderProfile(**PROFILES["minimax"].__dict__),
        default_temperature=default_temperature,
        max_retries=max_retries,
    )
