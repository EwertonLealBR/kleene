"""Framework-agnostic evidence schema and portable ``kleene.v1`` JSONL serialization."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "kleene.v1"


class Verdict(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class TransformDecl:
    kind: str
    by: str
    version: str = "1"
    source_sha256: str | None = None


@dataclass(frozen=True)
class CoverageGap:
    """Explicit record of an unobserved or unsupported runtime boundary (forces UNKNOWN unless FAIL)."""

    code: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolRawRecord:
    run_id: str
    caller: str
    exec_seq: int
    tool_call_id: str
    tool_name: str
    args_sha256: str
    raw_sha256: str
    status: str = "success"


@dataclass(frozen=True)
class ToolVisibleRecord:
    run_id: str
    caller: str
    exec_seq: int
    tool_call_id: str
    tool_name: str
    visible_sha256: str
    source_sha256: str | None = None
    transforms: tuple[TransformDecl, ...] = ()
    status: str = "success"


@dataclass(frozen=True)
class ObservedToolCall:
    position: int
    tool_call_id: str
    tool_name: str
    args_sha256: str
    args_elided: bool = False


@dataclass(frozen=True)
class ObservedMessage:
    index: int
    role: str
    content_sha256: str
    tool_calls: tuple[ObservedToolCall, ...] = ()
    tool_call_id: str | None = None
    tool_name: str | None = None
    source_sha256: str | None = None
    transforms: tuple[TransformDecl, ...] = ()
    is_interrupted_placeholder: bool = False


@dataclass(frozen=True)
class ModelPhysicalRecord:
    run_id: str
    caller: str
    logical_call: int
    attempt: int
    messages: tuple[ObservedMessage, ...]


@dataclass(frozen=True)
class Finding:
    code: str
    severity: str  # "FAIL" | "UNKNOWN"
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VerificationReport:
    verdict: Verdict
    findings: tuple[Finding, ...]
    stats: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "verdict": self.verdict.value,
            "stats": dict(self.stats),
            "findings": [asdict(f) for f in self.findings],
        }

    def format_text(self) -> str:
        lines = [
            f"Kleene Verdict: {self.verdict.value}",
            (
                f"Observed: tool_raw={self.stats.get('tool_raw', 0)}, "
                f"tool_visible={self.stats.get('tool_visible', 0)}, "
                f"model_physical={self.stats.get('model_physical', 0)}, "
                f"coverage_gaps={self.stats.get('coverage_gaps', 0)}"
            ),
        ]
        if not self.findings:
            lines.append("Findings: none")
        else:
            lines.append(f"Findings ({len(self.findings)}):")
            for finding in self.findings:
                lines.append(f"  - [{finding.severity}] {finding.code}: {finding.message}")
        return "\n".join(lines)


@dataclass
class EvidenceBundle:
    """Framework-agnostic observation stream collected from any agent runtime."""

    tool_raw: list[ToolRawRecord] = field(default_factory=list)
    tool_visible: list[ToolVisibleRecord] = field(default_factory=list)
    model_physical: list[ModelPhysicalRecord] = field(default_factory=list)
    coverage_gaps: list[CoverageGap] = field(default_factory=list)
    mounted_stages: set[str] = field(default_factory=set)
    framework: str = "generic"


def _encode_record(kind: str, payload: dict[str, Any]) -> str:
    return json.dumps({"schema_version": SCHEMA_VERSION, "record_type": kind, "data": payload}, ensure_ascii=False)


class JsonlTraceSink:
    """Append-only JSONL trace writer safe for live streaming during agent runs."""

    def __init__(self, path: str | Path, *, framework: str = "generic") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._framework = framework

    def write_meta(self, mounted_stages: set[str], *, framework: str | None = None) -> None:
        fw = framework or self._framework
        line = _encode_record("meta", {"framework": fw, "mounted_stages": sorted(mounted_stages)})
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def write_tool_raw(self, record: ToolRawRecord) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(_encode_record("tool_raw", asdict(record)) + "\n")

    def write_tool_visible(self, record: ToolVisibleRecord) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(_encode_record("tool_visible", asdict(record)) + "\n")

    def write_model_physical(self, record: ModelPhysicalRecord) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(_encode_record("model_physical", asdict(record)) + "\n")

    def write_coverage_gap(self, gap: CoverageGap) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(_encode_record("coverage_gap", asdict(gap)) + "\n")


def write_jsonl(bundle: EvidenceBundle, path: str | Path) -> Path:
    """Serialize a full ``EvidenceBundle`` into portable ``kleene.v1`` JSONL."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        _encode_record(
            "meta",
            {"framework": bundle.framework, "mounted_stages": sorted(bundle.mounted_stages)},
        )
    ]
    for raw in bundle.tool_raw:
        lines.append(_encode_record("tool_raw", asdict(raw)))
    for vis in bundle.tool_visible:
        lines.append(_encode_record("tool_visible", asdict(vis)))
    for req in bundle.model_physical:
        lines.append(_encode_record("model_physical", asdict(req)))
    for gap in bundle.coverage_gaps:
        lines.append(_encode_record("coverage_gap", asdict(gap)))
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def _decode_transforms(items: list[dict[str, Any]] | None) -> tuple[TransformDecl, ...]:
    if not items:
        return ()
    return tuple(
        TransformDecl(
            kind=str(item["kind"]),
            by=str(item.get("by", "unknown")),
            version=str(item.get("version", "1")),
            source_sha256=item.get("source_sha256"),
        )
        for item in items
    )


def read_jsonl(path: str | Path) -> EvidenceBundle:
    """Load a portable ``kleene.v1`` JSONL trace into an ``EvidenceBundle``."""
    source = Path(path)
    bundle = EvidenceBundle()
    for line_no, raw_line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        envelope = json.loads(stripped)
        if envelope.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"{source}:{line_no}: unsupported schema_version {envelope.get('schema_version')!r}")
        rec_type = envelope.get("record_type")
        data = envelope.get("data")
        if not isinstance(data, dict):
            raise ValueError(f"{source}:{line_no}: expected dict data payload")

        if rec_type == "meta":
            if isinstance(data.get("framework"), str):
                bundle.framework = data["framework"]
            stages = data.get("mounted_stages")
            if isinstance(stages, list):
                bundle.mounted_stages.update(str(s) for s in stages)
        elif rec_type == "tool_raw":
            bundle.tool_raw.append(ToolRawRecord(**data))
        elif rec_type == "tool_visible":
            bundle.tool_visible.append(
                ToolVisibleRecord(
                    run_id=data["run_id"],
                    caller=data["caller"],
                    exec_seq=int(data["exec_seq"]),
                    tool_call_id=data["tool_call_id"],
                    tool_name=data["tool_name"],
                    visible_sha256=data["visible_sha256"],
                    source_sha256=data.get("source_sha256"),
                    transforms=_decode_transforms(data.get("transforms")),
                    status=data.get("status", "success"),
                )
            )
        elif rec_type == "model_physical":
            msgs = []
            for m in data.get("messages", ()):
                calls = tuple(
                    ObservedToolCall(
                        position=int(c["position"]),
                        tool_call_id=c["tool_call_id"],
                        tool_name=c["tool_name"],
                        args_sha256=c["args_sha256"],
                        args_elided=bool(c.get("args_elided", False)),
                    )
                    for c in m.get("tool_calls", ())
                )
                msgs.append(
                    ObservedMessage(
                        index=int(m["index"]),
                        role=m["role"],
                        content_sha256=m["content_sha256"],
                        tool_calls=calls,
                        tool_call_id=m.get("tool_call_id"),
                        tool_name=m.get("tool_name"),
                        source_sha256=m.get("source_sha256"),
                        transforms=_decode_transforms(m.get("transforms")),
                        is_interrupted_placeholder=bool(m.get("is_interrupted_placeholder", False)),
                    )
                )
            bundle.model_physical.append(
                ModelPhysicalRecord(
                    run_id=data["run_id"],
                    caller=data["caller"],
                    logical_call=int(data["logical_call"]),
                    attempt=int(data["attempt"]),
                    messages=tuple(msgs),
                )
            )
        elif rec_type == "coverage_gap":
            bundle.coverage_gaps.append(
                CoverageGap(
                    code=str(data["code"]),
                    message=str(data["message"]),
                    details=dict(data.get("details") or {}),
                )
            )
        else:
            raise ValueError(f"{source}:{line_no}: unknown record_type {rec_type!r}")
    return bundle
