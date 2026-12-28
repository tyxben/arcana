"""Internal SSE stream chunk decoding for ``OpenAICompatibleProvider``.

Extracted from ``openai_compatible.py`` to isolate incremental SSE delta
state management (tool-call index accumulation, cached usage tracking,
Gemini ``extra_content`` forwarding, and degraded text-tool streaming parity).

Layering: gateway provider internal helper — must NEVER import ``arcana.sdk``
or ``arcana.runtime_core`` at runtime (AST Redline 3).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from arcana.contracts.llm import LLMResponse, StreamChunk, TokenUsage
from arcana.gateway.providers._openai_compat_helpers import (
    extract_extra_content,
    extract_usage,
)


@dataclass
class StreamDecodeState:
    """Mutable decoding state accumulated across OpenAI SSE stream chunks."""

    stream_model: str
    tool_call_state: dict[int | None, dict[str, str]] = field(default_factory=dict)
    text_parts: list[str] = field(default_factory=list)
    final_usage: TokenUsage | None = None


def decode_stream_chunk(chunk: Any, state: StreamDecodeState) -> list[StreamChunk]:
    """Decode one OpenAI SSE chunk into zero or more ``StreamChunk`` items.

    Updates ``state`` in place with observed model ID, text fragments,
    incremental tool-call ID/name tracking, and token usage.
    """
    emitted: list[StreamChunk] = []

    if getattr(chunk, "model", None):
        state.stream_model = chunk.model

    # Extract usage whenever present — OpenAI sends a final usage-only
    # chunk with empty `choices`, whereas DeepSeek/others attach `usage`
    # directly to the final choice chunk alongside `finish_reason`.
    raw_usage = getattr(chunk, "usage", None)
    chunk_usage = extract_usage(raw_usage) if raw_usage else None
    if chunk_usage is not None:
        state.final_usage = chunk_usage

    # Usage-only chunk (typically the last one with stream_options)
    if not chunk.choices:
        if chunk_usage is not None:
            emitted.append(StreamChunk(type="usage", usage=chunk_usage))
        return emitted

    choice = chunk.choices[0]
    delta = choice.delta

    # Text content
    if delta.content:
        state.text_parts.append(delta.content)
        emitted.append(StreamChunk(type="text_delta", text=delta.content))

    # Tool call deltas (accumulated by index; preserves extra_content)
    if delta.tool_calls:
        for tc_delta in delta.tool_calls:
            idx = tc_delta.index
            if idx not in state.tool_call_state:
                state.tool_call_state[idx] = {"id": "", "name": ""}
            entry = state.tool_call_state[idx]
            if tc_delta.id:
                entry["id"] = tc_delta.id
            if tc_delta.function and tc_delta.function.name:
                entry["name"] = tc_delta.function.name
            emitted.append(
                StreamChunk(
                    type="tool_call_delta",
                    tool_call_id=entry["id"] or None,
                    tool_name=entry["name"] or None,
                    arguments_delta=(
                        tc_delta.function.arguments
                        if tc_delta.function and tc_delta.function.arguments
                        else None
                    ),
                    extra_content=extract_extra_content(tc_delta),
                )
            )

    # Finish reason signals end of this choice
    if choice.finish_reason:
        emitted.append(
            StreamChunk(
                type="done",
                usage=chunk_usage,
                metadata={
                    "finish_reason": choice.finish_reason,
                    "model": state.stream_model,
                },
            )
        )
    elif chunk_usage is not None:
        emitted.append(StreamChunk(type="usage", usage=chunk_usage))

    return emitted


async def iter_openai_stream(
    stream_response: Any,
    state: StreamDecodeState,
) -> AsyncIterator[StreamChunk]:
    """Iterate an OpenAI async stream and yield decoded ``StreamChunk`` items."""
    async for chunk in stream_response:
        for stream_chunk in decode_stream_chunk(chunk, state):
            yield stream_chunk


async def emit_response_as_stream_chunks(
    resp: LLMResponse,
) -> AsyncIterator[StreamChunk]:
    """Re-emit a non-streaming ``LLMResponse`` as a stream of chunks.

    Used for prompt-based tool fallback parity (finding F2) when a provider
    lacks native tool-calling support.
    """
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
