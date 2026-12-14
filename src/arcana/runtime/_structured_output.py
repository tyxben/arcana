"""Single canonical structured-output parser & validator (v1.4.1 M3).

Replaces the three duplicated JSON parsing / ``strip_code_fences`` / Pydantic
validation implementations previously spread across ``_session.py``,
``runtime_core.py``, and ``runtime/conversation.py``.

Layering: L1 (``arcana.runtime``) — imports only stdlib, Pydantic, and L0
``arcana.utils.text``.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from arcana.utils.text import strip_code_fences


@dataclass(frozen=True)
class StructuredParseOutcome:
    """Result of parsing & validating raw LLM output against a Pydantic model."""

    model: BaseModel | None = None
    error: Exception | None = None
    cleaned_raw: Any = None

    @property
    def ok(self) -> bool:
        return self.model is not None


def clean_completion_markers(raw_output: Any) -> Any:
    """Strip ``[DONE]`` / ``[done]`` markers and surrounding whitespace from strings."""
    if isinstance(raw_output, str):
        return raw_output.replace("[DONE]", "").replace("[done]", "").strip()
    return raw_output


def try_parse_json_object(
    text: str,
    *,
    required_keys: set[str] | frozenset[str] | None = None,
) -> dict[str, Any] | None:
    """Try parsing ``text`` (after stripping ``<think>`` and code fences) as a JSON dict.

    Returns the parsed dict if it is a JSON object containing all
    ``required_keys`` (when provided), otherwise ``None``.
    """
    cleaned = clean_completion_markers(text)
    if not isinstance(cleaned, str) or not cleaned:
        return None
    try:
        parsed = json.loads(strip_code_fences(cleaned))
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    if required_keys and not required_keys.issubset(parsed.keys()):
        return None
    return parsed


async def validate_structured_output(
    raw_output: Any,
    response_format: type[BaseModel],
    *,
    on_parse_error: Callable[..., Any] | None = None,
) -> StructuredParseOutcome:
    """Parse and validate ``raw_output`` against ``response_format``.

    Single canonical path shared by ``Session.run()`` and ``Runtime.stream()``
    so both entry points always agree on ``completed`` vs ``failed`` status and
    parsed model payload.
    """
    cleaned = clean_completion_markers(raw_output)
    parsed_json: Any = None
    parse_error: Exception | None = None

    if isinstance(cleaned, dict):
        parsed_json = cleaned
    elif isinstance(cleaned, str):
        try:
            parsed_json = json.loads(strip_code_fences(cleaned))
        except json.JSONDecodeError as exc:
            parse_error = exc
    else:
        parse_error = TypeError(
            f"Expected str or dict, got {type(cleaned).__name__}"
        )

    parsed_model: BaseModel | None = None
    if parsed_json is not None:
        try:
            parsed_model = response_format.model_validate(parsed_json)
        except (ValidationError, Exception) as exc:
            parse_error = exc

    if parsed_model is None and on_parse_error is not None and parse_error is not None:
        try:
            recovered = on_parse_error(cleaned, parse_error)
            if inspect.isawaitable(recovered):
                recovered = await recovered
            elif asyncio.iscoroutinefunction(on_parse_error):
                recovered = await recovered
            if isinstance(recovered, response_format):
                parsed_model = recovered
            elif isinstance(recovered, dict):
                parsed_model = response_format.model_validate(recovered)
        except Exception as cb_exc:
            parse_error = cb_exc

    return StructuredParseOutcome(
        model=parsed_model,
        error=None if parsed_model is not None else parse_error,
        cleaned_raw=cleaned,
    )
