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
import logging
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
)
from arcana.contracts.llm import (
    ToolCallRequest as ToolCallRequest,
)
from arcana.contracts.trace import EventType, TraceContext, TraceEvent
from arcana.gateway.base import (
    AuthenticationError as AuthenticationError,
)
from arcana.gateway.base import (
    ModelGateway,
    ProviderError,
)
from arcana.gateway.base import (
    ModelNotFoundError as ModelNotFoundError,
)
from arcana.gateway.providers._openai_compat_helpers import (
    _TOOL_CALL_START_RE as _TOOL_CALL_START_RE,
)
from arcana.gateway.providers._openai_compat_helpers import (
    APIConnectionError as APIConnectionError,
)
from arcana.gateway.providers._openai_compat_helpers import (
    APIStatusError as APIStatusError,
)
from arcana.gateway.providers._openai_compat_helpers import (
    APITimeoutError as APITimeoutError,
)
from arcana.gateway.providers._openai_compat_helpers import (
    BadRequestError as BadRequestError,
)
from arcana.gateway.providers._openai_compat_helpers import (
    RateLimitError as RateLimitError,
)
from arcana.gateway.providers._openai_compat_helpers import (
    _convert_content_blocks_openai as _convert_content_blocks_openai,
)
from arcana.gateway.providers._openai_compat_helpers import (
    _extract_balanced_objects as _extract_balanced_objects,
)
from arcana.gateway.providers._openai_compat_helpers import (
    apply_max_tokens,
    apply_response_format,
    build_text_tools_messages,
    convert_messages_openai,
    extract_extra_content,
    extract_usage,
    is_tool_capability_error,
    map_openai_error,
    parse_completion_response,
)
from arcana.gateway.providers._openai_compat_helpers import (
    parse_text_tool_calls as parse_text_tool_calls,
)
from arcana.gateway.providers._openai_stream import (
    StreamDecodeState,
    emit_response_as_stream_chunks,
    iter_openai_stream,
)
from arcana.trace.writer import TraceWriter
from arcana.utils.hashing import canonical_hash

try:
    from openai import AsyncOpenAI
    from openai import AuthenticationError as OpenAIAuthenticationError

    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    AsyncOpenAI = None  # type: ignore[assignment,misc]
    OpenAIAuthenticationError = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)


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
        return convert_messages_openai(messages)

    @staticmethod
    def _extract_extra_content(tc: Any) -> dict[str, Any] | None:
        """Extract provider-specific tool-call metadata (e.g. Gemini 3 thought_signature)."""
        return extract_extra_content(tc)

    def _effective_temperature(self, config: ModelConfig) -> float | None:
        if config.temperature is not None:
            return config.temperature
        return self._default_temperature

    @staticmethod
    def _apply_max_tokens(params: dict[str, Any], config: ModelConfig) -> None:
        """Set ``max_completion_tokens`` for OpenAI reasoning models, else ``max_tokens``."""
        apply_max_tokens(params, config)

    def _map_openai_error(self, exc: Exception, config: ModelConfig) -> ProviderError:
        """Map an OpenAI SDK exception to Arcana's ``ProviderError`` hierarchy."""
        return map_openai_error(
            exc,
            config,
            provider_name=self._provider_name,
            supported_models=self._supported_models,
        )

    def _apply_response_format(
        self,
        params: dict[str, Any],
        request: LLMRequest,
    ) -> None:
        """Apply response_format to API params, auto-downgrading if needed."""
        apply_response_format(
            params,
            request,
            supports_json_schema=self.profile.json_schema,
        )

    @staticmethod
    def _extract_usage(raw_usage: Any) -> TokenUsage:
        """Convert an OpenAI-compatible usage object into ``TokenUsage``."""
        return extract_usage(raw_usage)

    def _write_llm_trace(
        self,
        trace_ctx: TraceContext | None,
        *,
        request_digest: str,
        content: str | None,
        usage: TokenUsage,
        model: str,
        used_text_tools: bool = False,
    ) -> None:
        """Record an ``LLM_CALL`` trace event when tracing is enabled."""
        if not (self.trace_writer and trace_ctx):
            return
        response_digest = canonical_hash(
            {
                "content": content,
                "usage": usage.model_dump(),
            }
        )
        metadata: dict[str, Any] = {"provider": self.provider_name}
        # F5: a silent capability downgrade is exactly the kind of theater
        # the constitution forbids — leave an evidence marker when the
        # prompt-based tool fallback was used, so degradation is a counted,
        # gateable signal rather than only a log line.
        if used_text_tools:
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
            model=model,
            metadata=metadata,
        )
        self.trace_writer.write(event)

    async def generate(
        self,
        request: LLMRequest,
        config: ModelConfig,
        trace_ctx: TraceContext | None = None,
    ) -> LLMResponse:
        """Generate a response from the LLM."""
        messages = self._convert_messages(request.messages)
        request_digest = canonical_hash(
            {
                "messages": messages,
                "config": config.model_dump(),
            }
        )

        try:
            params: dict[str, Any] = {
                "model": config.model_id,
                "messages": messages,
            }
            self._apply_max_tokens(params, config)
            effective_temp = self._effective_temperature(config)
            if effective_temp is not None:
                params["temperature"] = effective_temp

            if config.seed is not None:
                params["seed"] = config.seed

            self._apply_response_format(params, request)

            # Add tools if supported; otherwise use text-based fallback
            use_text_tools = False
            if request.tools:
                if self.profile.tool_calls:
                    params["tools"] = request.tools
                else:
                    use_text_tools = True

            if config.extra_params:
                params.update(config.extra_params)

            if use_text_tools:
                # Profile says no native tools — go straight to text fallback
                response = await self._generate_with_text_tools(
                    request, config, messages,
                )
            else:
                response = await self.client.chat.completions.create(
                    **params, timeout=config.timeout_ms / 1000,
                )

        except BadRequestError as e:
            has_tools = bool(request.tools) and self.profile.tool_calls
            if is_tool_capability_error(e, has_tools=has_tools):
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

        llm_response = parse_completion_response(
            response, use_text_tools=use_text_tools,
        )
        self._write_llm_trace(
            trace_ctx,
            request_digest=request_digest,
            content=llm_response.content,
            usage=llm_response.usage,
            model=llm_response.model,
            used_text_tools=use_text_tools,
        )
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
        clean_messages = build_text_tools_messages(request.tools, messages)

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
            async for chunk in emit_response_as_stream_chunks(resp):
                yield chunk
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

        state = StreamDecodeState(stream_model=config.model_id)
        try:
            async for stream_chunk in iter_openai_stream(stream_response, state):
                yield stream_chunk
        except Exception as e:
            raise self._map_openai_error(e, config) from e

        # Log LLM_CALL trace event for streaming calls (parity with generate())
        usage_for_trace = state.final_usage or TokenUsage(
            prompt_tokens=0, completion_tokens=0, total_tokens=0
        )
        self._write_llm_trace(
            trace_ctx,
            request_digest=request_digest,
            content="".join(state.text_parts) if state.text_parts else None,
            usage=usage_for_trace,
            model=state.stream_model,
        )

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
