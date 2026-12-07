"""Internal multimodal content-block builder.

Lives below ``arcana._session``, ``arcana._chat_session``, ``arcana.runtime_core``,
and ``arcana.sdk`` and depends only on L0 contracts (``arcana.contracts.llm``).
Public callers should continue importing ``build_content_blocks`` from
``arcana.sdk``.
"""

from __future__ import annotations

import base64
import mimetypes
import os

from arcana.contracts.llm import ContentBlock

_MIME_FALLBACK = "image/png"


def _detect_mime(path: str) -> str:
    """Detect MIME type from a file path, falling back to image/png."""
    mime, _ = mimetypes.guess_type(path)
    return mime or _MIME_FALLBACK


def build_content_blocks(
    text: str,
    images: list[str] | None = None,
) -> str | list[ContentBlock]:
    """Build message content from text and optional images.

    When *images* is empty or ``None``, returns plain ``str`` for maximum
    backward compatibility. Otherwise returns a ``list[ContentBlock]``
    with one text block followed by one ``image_url`` block per image.

    Each image string can be:

    * An HTTP(S) URL -- used directly.
    * A local file path -- read, base64-encoded, MIME-type detected.
    * Raw data (anything else) -- assumed to be a ``data:`` URI or base64.

    The output uses the **OpenAI-compatible** ``image_url`` block format
    which is the canonical multimodal format in Arcana. Provider-specific
    gateways (e.g. Anthropic) convert internally.
    """
    if not images:
        return text

    blocks: list[ContentBlock] = [ContentBlock(type="text", text=text)]

    for img in images:
        if img.startswith(("http://", "https://")):
            blocks.append(
                ContentBlock(type="image_url", image_url={"url": img})
            )
        elif os.path.isfile(img):
            mime = _detect_mime(img)
            with open(img, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("ascii")
            data_uri = f"data:{mime};base64,{b64}"
            blocks.append(
                ContentBlock(type="image_url", image_url={"url": data_uri})
            )
        else:
            # Assume it's already a data URI or raw base64
            blocks.append(
                ContentBlock(type="image_url", image_url={"url": img})
            )

    return blocks
