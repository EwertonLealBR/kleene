"""Deterministic, zero-dependency content and argument hashing."""

from __future__ import annotations

import hashlib
import json
from typing import Any

# Standard multimodal/text content block types whose transient per-call `id`
# (e.g., LangChain `lc_<uuid>`) is stripped before digesting content.
_STANDARD_BLOCK_TYPES = frozenset(
    {
        "text",
        "image",
        "image_url",
        "audio",
        "video",
        "file",
        "reasoning",
        "tool_call",
        "tool_call_chunk",
        "tool_use",
        "non_standard",
    }
)


def canonical_json_sha256(value: Any) -> str:
    """Return a deterministic SHA-256 hex digest over canonical compact JSON."""
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _strip_transient_block_id(item: Any) -> Any:
    if not isinstance(item, dict):
        return item
    block_type = item.get("type")
    if isinstance(block_type, str) and block_type in _STANDARD_BLOCK_TYPES and "id" in item:
        return {k: v for k, v in item.items() if k != "id"}
    return item


def content_sha256(content: Any) -> str:
    """Return a deterministic SHA-256 hex digest over tool/message content.

    Uses ``json.dumps(..., sort_keys=True, allow_nan=False)`` after stripping
    transient standard-block ``id`` fields, matching standard JSON content
    fingerprinting without importing any framework.
    """
    target: Any = [_strip_transient_block_id(item) for item in content] if isinstance(content, list) else content
    try:
        encoded = json.dumps(target, sort_keys=True, allow_nan=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
    except (TypeError, ValueError):
        return canonical_json_sha256(target)
