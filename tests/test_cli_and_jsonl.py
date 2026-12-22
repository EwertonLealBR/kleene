"""Tests for portable kleene.v1 JSONL round-trip (incl. coverage_gaps) and CLI exit codes."""

from __future__ import annotations

import json
from pathlib import Path

from kleene import (
    CoverageGap,
    EvidenceBundle,
    ModelPhysicalRecord,
    ObservedMessage,
    ObservedToolCall,
    ToolRawRecord,
    ToolVisibleRecord,
    TransformDecl,
    canonical_json_sha256,
    content_sha256,
    read_jsonl,
    write_jsonl,
)
from kleene.cli import main as cli_main


def test_jsonl_round_trip_and_cli_exit_codes(tmp_path: Path, capsys) -> None:
    args_a = canonical_json_sha256({"path": "/a.txt"})
    args_b = canonical_json_sha256({"path": "/b.txt"})
    raw_h = content_sha256("RAW_DATA")
    vis_h = content_sha256("PREVIEW_DATA")
    decl = (TransformDecl(kind="truncated", by="budget", source_sha256=raw_h),)

    # 1) PASS trace -> exit 0
    ok_bundle = EvidenceBundle(mounted_stages={"tool_raw", "tool_visible", "model_physical"}, framework="custom")
    ok_bundle.tool_raw.append(ToolRawRecord("r1", "lead", 1, "c1", "bash", args_a, raw_h))
    ok_bundle.tool_visible.append(
        ToolVisibleRecord("r1", "lead", 1, "c1", "bash", vis_h, source_sha256=raw_h, transforms=decl)
    )
    ok_bundle.model_physical.append(
        ModelPhysicalRecord(
            "r1",
            "lead",
            1,
            1,
            (
                ObservedMessage(0, "ai", content_sha256(""), tool_calls=(ObservedToolCall(0, "c1", "bash", args_a),)),
                ObservedMessage(
                    1,
                    "tool",
                    vis_h,
                    tool_call_id="c1",
                    tool_name="bash",
                    source_sha256=raw_h,
                    transforms=decl,
                ),
            ),
        )
    )
    ok_path = write_jsonl(ok_bundle, tmp_path / "ok.jsonl")
    assert read_jsonl(ok_path) == ok_bundle

    assert cli_main(["verify", str(ok_path), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "PASS"
    assert payload["findings"] == []

    # 2) FAIL trace (swapped args) -> exit 1
    bad_bundle = EvidenceBundle(mounted_stages={"tool_raw", "tool_visible", "model_physical"}, framework="custom")
    bad_bundle.tool_raw.append(ToolRawRecord("r2", "lead", 1, "c1", "bash", args_a, raw_h))
    bad_bundle.tool_visible.append(ToolVisibleRecord("r2", "lead", 1, "c1", "bash", raw_h))
    bad_bundle.model_physical.append(
        ModelPhysicalRecord(
            "r2",
            "lead",
            1,
            1,
            (
                ObservedMessage(0, "ai", content_sha256(""), tool_calls=(ObservedToolCall(0, "c1", "bash", args_b),)),
                ObservedMessage(1, "tool", raw_h, tool_call_id="c1", tool_name="bash"),
            ),
        )
    )
    bad_path = write_jsonl(bad_bundle, tmp_path / "bad.jsonl")
    assert cli_main(["verify", str(bad_path), "--format", "json"]) == 1
    bad_payload = json.loads(capsys.readouterr().out)
    assert bad_payload["verdict"] == "FAIL"
    assert bad_payload["findings"][0]["code"] == "ARGS_RESULT_MISMATCH"

    # 3) UNKNOWN trace (coverage gap serialized through JSONL) -> exit 2
    unk_bundle = EvidenceBundle(mounted_stages={"tool_raw", "tool_visible", "model_physical"}, framework="custom")
    unk_bundle.model_physical.append(
        ModelPhysicalRecord("r3", "lead", 1, 1, (ObservedMessage(0, "human", content_sha256("hi")),))
    )
    unk_bundle.coverage_gaps.append(CoverageGap(code="COMPACTION_UNSUPPORTED", message="Compaction occurred"))
    unk_path = write_jsonl(unk_bundle, tmp_path / "unk.jsonl")
    assert read_jsonl(unk_path) == unk_bundle
    assert cli_main(["verify", str(unk_path)]) == 2
    assert "Kleene Verdict: UNKNOWN" in capsys.readouterr().out

    # 4) inspect subcommand -> exit 0
    assert cli_main(["inspect", str(unk_path)]) == 0
    insp = json.loads(capsys.readouterr().out)
    assert insp["framework"] == "custom"
    assert insp["coverage_gaps"] == ["COMPACTION_UNSUPPORTED"]
