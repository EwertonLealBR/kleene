"""Real LangGraph 1.x adapter for Kleene (zero DeerFlow dependencies).

Plugs directly into ``langgraph.prebuilt.ToolNode(tools, wrap_tool_call=..., awrap_tool_call=...)``
and wraps any ``StateGraph`` model invocation without mutating messages or altering behavior.
"""

from __future__ import annotations

import itertools
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from kleene.hashing import canonical_json_sha256, content_sha256
from kleene.schema import (
    CoverageGap,
    EvidenceBundle,
    JsonlTraceSink,
    ModelPhysicalRecord,
    ObservedMessage,
    ObservedToolCall,
    ToolRawRecord,
    ToolVisibleRecord,
    TransformDecl,
    VerificationReport,
)
from kleene.verifier import KleeneVerifier

KLEENE_TOOL_TRANSFORMS_KEY = "kleene_tool_transforms"
KLEENE_PROVENANCE_KEY = "kleene_synthetic_placeholder"
_KNOWN_TRANSFORM_KEYS = (KLEENE_TOOL_TRANSFORMS_KEY, "deerflow_tool_transforms")


def mark_tool_transform(
    message: ToolMessage,
    *,
    kind: str,
    by: str,
    source_content: Any,
    version: str = "1",
) -> ToolMessage:
    """Stamp a declared transform entry onto a ``ToolMessage`` copy."""
    new_kwargs = dict(getattr(message, "additional_kwargs", None) or {})
    trail = list(new_kwargs.get(KLEENE_TOOL_TRANSFORMS_KEY) or [])
    trail.append(
        {
            "kind": kind,
            "by": by,
            "version": version,
            "source_sha256": content_sha256(source_content),
        }
    )
    new_kwargs[KLEENE_TOOL_TRANSFORMS_KEY] = trail
    return message.model_copy(update={"additional_kwargs": new_kwargs})


def _extract_transforms(msg: Any) -> tuple[tuple[TransformDecl, ...], str | None]:
    kwargs = getattr(msg, "additional_kwargs", None)
    if not isinstance(kwargs, dict):
        return (), None
    decls: list[TransformDecl] = []
    first_source: str | None = None
    for key in _KNOWN_TRANSFORM_KEYS:
        raw_trail = kwargs.get(key)
        if not isinstance(raw_trail, list):
            continue
        for entry in raw_trail:
            if not isinstance(entry, dict) or not isinstance(entry.get("kind"), str):
                continue
            src = entry.get("source_sha256")
            if first_source is None and isinstance(src, str) and len(src) == 64:
                first_source = src
            decls.append(
                TransformDecl(
                    kind=entry["kind"],
                    by=str(entry.get("by", "unknown")),
                    version=str(entry.get("version", "1")),
                    source_sha256=src if isinstance(src, str) else None,
                )
            )
    return tuple(decls), first_source


def _extract_tool_messages(result: ToolMessage | Command) -> list[ToolMessage]:
    if isinstance(result, ToolMessage):
        return [result]
    if isinstance(result, Command) and isinstance(result.update, dict):
        msgs = result.update.get("messages")
        if isinstance(msgs, list):
            return [m for m in msgs if isinstance(m, ToolMessage)]
    return []


def _extract_call_fields(request: Any) -> tuple[str, str, str]:
    tc = getattr(request, "tool_call", None)
    if isinstance(tc, dict):
        tc_id = str(tc.get("id") or "")
        name = str(tc.get("name") or "")
        args = tc.get("args", {})
    else:
        tc_id, name, args = "", "", {}
    return tc_id, name, canonical_json_sha256(args if isinstance(args, dict) else {})


@dataclass
class LangGraphKleene:
    """Attach Kleene observation directly to a LangGraph ``ToolNode`` + ``StateGraph``."""

    run_id: str = "langgraph-run"
    caller: str = "agent"
    trace_path: str | Path | None = None
    mount_tool_raw: bool = True
    mount_tool_visible: bool = True
    mount_model_physical: bool = True
    bundle: EvidenceBundle = field(default_factory=lambda: EvidenceBundle(framework="langgraph"))
    _sink: JsonlTraceSink | None = field(default=None, init=False, repr=False)
    _exec_counter: itertools.count[int] = field(default_factory=lambda: itertools.count(1), init=False, repr=False)
    _logical_counter: itertools.count[int] = field(default_factory=lambda: itertools.count(1), init=False, repr=False)

    def __post_init__(self) -> None:
        if self.mount_tool_raw:
            self.bundle.mounted_stages.add("tool_raw")
        if self.mount_tool_visible:
            self.bundle.mounted_stages.add("tool_visible")
        if self.mount_model_physical:
            self.bundle.mounted_stages.add("model_physical")
        if self.trace_path is not None:
            self._sink = JsonlTraceSink(self.trace_path, framework="langgraph")
            self._sink.write_meta(self.bundle.mounted_stages)

    def record_coverage_gap(self, code: str, message: str, *, details: dict[str, Any] | None = None) -> None:
        gap = CoverageGap(code=code, message=message, details=dict(details or {}))
        self.bundle.coverage_gaps.append(gap)
        if self._sink is not None:
            self._sink.write_coverage_gap(gap)

    def _record_raw(self, seq: int, request: Any, result: ToolMessage | Command) -> None:
        if not self.mount_tool_raw:
            return
        tc_id, name, args_hash = _extract_call_fields(request)
        tool_msgs = _extract_tool_messages(result)
        if not tool_msgs:
            return
        msg = tool_msgs[0]
        rec = ToolRawRecord(
            run_id=self.run_id,
            caller=self.caller,
            exec_seq=seq,
            tool_call_id=str(msg.tool_call_id or tc_id),
            tool_name=str(msg.name or name),
            args_sha256=args_hash,
            raw_sha256=content_sha256(msg.content),
            status=str(getattr(msg, "status", None) or "success"),
        )
        self.bundle.tool_raw.append(rec)
        if self._sink is not None:
            self._sink.write_tool_raw(rec)

    def _record_visible(self, seq: int, request: Any, result: ToolMessage | Command) -> None:
        if not self.mount_tool_visible:
            return
        tc_id, name, _ = _extract_call_fields(request)
        tool_msgs = _extract_tool_messages(result)
        if not tool_msgs:
            return
        msg = tool_msgs[0]
        transforms, src_sha = _extract_transforms(msg)
        rec = ToolVisibleRecord(
            run_id=self.run_id,
            caller=self.caller,
            exec_seq=seq,
            tool_call_id=str(msg.tool_call_id or tc_id),
            tool_name=str(msg.name or name),
            visible_sha256=content_sha256(msg.content),
            source_sha256=src_sha,
            transforms=transforms,
            status=str(getattr(msg, "status", None) or "success"),
        )
        self.bundle.tool_visible.append(rec)
        if self._sink is not None:
            self._sink.write_tool_visible(rec)

    def make_wrap_tool_call(
        self,
        *,
        post_processor: Callable[[Any, ToolMessage | Command], ToolMessage | Command] | None = None,
    ) -> Callable[[Any, Callable[[Any], ToolMessage | Command]], ToolMessage | Command]:
        """Return a ``ToolNode(wrap_tool_call=...)`` hook capturing both ``TOOL_RAW`` and ``TOOL_VISIBLE``."""

        def _wrap(request: Any, handler: Callable[[Any], ToolMessage | Command]) -> ToolMessage | Command:
            seq = next(self._exec_counter)
            raw_result = handler(request)
            self._record_raw(seq, request, raw_result)
            visible_result = post_processor(request, raw_result) if post_processor is not None else raw_result
            self._record_visible(seq, request, visible_result)
            return visible_result

        return _wrap

    def make_awrap_tool_call(
        self,
        *,
        post_processor: Callable[[Any, ToolMessage | Command], ToolMessage | Command | Awaitable[ToolMessage | Command]]
        | None = None,
    ) -> Callable[[Any, Callable[[Any], Awaitable[ToolMessage | Command]]], Awaitable[ToolMessage | Command]]:
        """Return an async ``ToolNode(awrap_tool_call=...)`` hook capturing ``TOOL_RAW`` and ``TOOL_VISIBLE``."""

        async def _awrap(
            request: Any,
            handler: Callable[[Any], Awaitable[ToolMessage | Command]],
        ) -> ToolMessage | Command:
            seq = next(self._exec_counter)
            raw_result = await handler(request)
            self._record_raw(seq, request, raw_result)
            if post_processor is None:
                visible_result = raw_result
            else:
                maybe = post_processor(request, raw_result)
                visible_result = await maybe if hasattr(maybe, "__await__") else maybe
            self._record_visible(seq, request, visible_result)
            return visible_result

        return _awrap

    def observe_model_messages(
        self,
        messages: Sequence[Any],
        *,
        logical_call: int | None = None,
        attempt: int = 1,
    ) -> None:
        """Record the exact message list handed to the LLM provider at ``MODEL_PHYSICAL``."""
        if not self.mount_model_physical:
            return
        call_num = logical_call if logical_call is not None else next(self._logical_counter)
        observed: list[ObservedMessage] = []
        for idx, msg in enumerate(messages):
            role = str(getattr(msg, "type", "unknown"))
            if isinstance(msg, AIMessage):
                calls = tuple(
                    ObservedToolCall(
                        position=pos,
                        tool_call_id=str(tc.get("id") or ""),
                        tool_name=str(tc.get("name") or ""),
                        args_sha256=canonical_json_sha256(
                            tc.get("args", {}) if isinstance(tc.get("args"), dict) else {}
                        ),
                    )
                    for pos, tc in enumerate(msg.tool_calls or ())
                    if isinstance(tc, dict)
                )
                observed.append(
                    ObservedMessage(
                        index=idx,
                        role="ai",
                        content_sha256=content_sha256(msg.content),
                        tool_calls=calls,
                    )
                )
            elif isinstance(msg, ToolMessage):
                transforms, src_sha = _extract_transforms(msg)
                kwargs = getattr(msg, "additional_kwargs", None) or {}
                observed.append(
                    ObservedMessage(
                        index=idx,
                        role="tool",
                        content_sha256=content_sha256(msg.content),
                        tool_call_id=str(msg.tool_call_id or ""),
                        tool_name=str(msg.name or ""),
                        source_sha256=src_sha,
                        transforms=transforms,
                        is_interrupted_placeholder=bool(kwargs.get(KLEENE_PROVENANCE_KEY)),
                    )
                )
            else:
                observed.append(
                    ObservedMessage(
                        index=idx,
                        role=role,
                        content_sha256=content_sha256(getattr(msg, "content", "")),
                    )
                )
        rec = ModelPhysicalRecord(
            run_id=self.run_id,
            caller=self.caller,
            logical_call=call_num,
            attempt=attempt,
            messages=tuple(observed),
        )
        self.bundle.model_physical.append(rec)
        if self._sink is not None:
            self._sink.write_model_physical(rec)

    def wrap_model_invoke(self, model: Any) -> Callable[[Sequence[Any]], Any]:
        """Return a read-only callable wrapping ``model.invoke(messages)``."""

        def _invoke(messages: Sequence[Any]) -> Any:
            self.observe_model_messages(messages)
            return model.invoke(messages)

        return _invoke

    def verify(self) -> VerificationReport:
        """Verify all collected evidence immediately in-process."""
        return KleeneVerifier().verify(self.bundle)
