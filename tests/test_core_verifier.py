"""Pure-stdlib unit tests for Kleene core (zero framework imports)."""

from __future__ import annotations

from kleene import (
    CoverageGap,
    EvidenceBundle,
    KleeneVerifier,
    ModelPhysicalRecord,
    ObservedMessage,
    ObservedToolCall,
    ToolRawRecord,
    ToolVisibleRecord,
    TransformDecl,
    Verdict,
    canonical_json_sha256,
    content_sha256,
)


def _base_bundle() -> EvidenceBundle:
    return EvidenceBundle(mounted_stages={"tool_raw", "tool_visible", "model_physical"})


def test_content_sha256_strips_transient_standard_block_ids() -> None:
    a = [{"type": "text", "text": "hello", "id": "lc_1111"}]
    b = [{"type": "text", "text": "hello", "id": "lc_2222"}]
    assert content_sha256(a) == content_sha256(b)

    c = [{"type": "custom_record", "id": "1"}]
    d = [{"type": "custom_record", "id": "2"}]
    assert content_sha256(c) != content_sha256(d)


def test_pass_on_clean_parallel_execution() -> None:
    bundle = _base_bundle()
    args_a = canonical_json_sha256({"path": "/a"})
    args_b = canonical_json_sha256({"path": "/b"})
    out_a = content_sha256("A_BODY")
    out_b = content_sha256("B_BODY")

    bundle.tool_raw.extend(
        [
            ToolRawRecord("r1", "agent", 1, "c1", "read_file", args_a, out_a),
            ToolRawRecord("r1", "agent", 2, "c2", "read_file", args_b, out_b),
        ]
    )
    bundle.tool_visible.extend(
        [
            ToolVisibleRecord("r1", "agent", 1, "c1", "read_file", out_a),
            ToolVisibleRecord("r1", "agent", 2, "c2", "read_file", out_b),
        ]
    )
    bundle.model_physical.append(
        ModelPhysicalRecord(
            "r1",
            "agent",
            1,
            1,
            (
                ObservedMessage(
                    0,
                    "ai",
                    content_sha256(""),
                    tool_calls=(
                        ObservedToolCall(0, "c1", "read_file", args_a),
                        ObservedToolCall(1, "c2", "read_file", args_b),
                    ),
                ),
                ObservedMessage(1, "tool", out_a, tool_call_id="c1", tool_name="read_file"),
                ObservedMessage(2, "tool", out_b, tool_call_id="c2", tool_name="read_file"),
            ),
        )
    )
    report = KleeneVerifier().verify(bundle)
    assert report.verdict is Verdict.PASS
    assert report.findings == ()


def test_fail_on_undeclared_transform_and_pass_on_declared_transform() -> None:
    args_h = canonical_json_sha256({"cmd": "cat big"})
    raw_h = content_sha256("VERY_LONG_OUTPUT")
    vis_h = content_sha256("TRUNCATED_PREVIEW")

    bad = _base_bundle()
    bad.tool_raw.append(ToolRawRecord("r1", "agent", 1, "c1", "bash", args_h, raw_h))
    bad.tool_visible.append(ToolVisibleRecord("r1", "agent", 1, "c1", "bash", vis_h))
    bad.model_physical.append(
        ModelPhysicalRecord(
            "r1",
            "agent",
            1,
            1,
            (
                ObservedMessage(0, "ai", content_sha256(""), tool_calls=(ObservedToolCall(0, "c1", "bash", args_h),)),
                ObservedMessage(1, "tool", vis_h, tool_call_id="c1", tool_name="bash"),
            ),
        )
    )
    bad_report = KleeneVerifier().verify(bad)
    assert bad_report.verdict is Verdict.FAIL
    assert [f.code for f in bad_report.findings] == ["UNDECLARED_TRANSFORM"]

    good = _base_bundle()
    decl = (TransformDecl(kind="truncated", by="budget", source_sha256=raw_h),)
    good.tool_raw.append(ToolRawRecord("r1", "agent", 1, "c1", "bash", args_h, raw_h))
    good.tool_visible.append(
        ToolVisibleRecord("r1", "agent", 1, "c1", "bash", vis_h, source_sha256=raw_h, transforms=decl)
    )
    good.model_physical.append(
        ModelPhysicalRecord(
            "r1",
            "agent",
            1,
            1,
            (
                ObservedMessage(0, "ai", content_sha256(""), tool_calls=(ObservedToolCall(0, "c1", "bash", args_h),)),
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
    good_report = KleeneVerifier().verify(good)
    assert good_report.verdict is Verdict.PASS


def test_k3_semantics_coverage_gap_yields_unknown_unless_violation_proven() -> None:
    args_a = canonical_json_sha256({"path": "/a"})
    args_b = canonical_json_sha256({"path": "/b"})
    out_a = content_sha256("A_BODY")

    # Clean execution + unsupported compaction gap -> UNKNOWN (never misleading PASS)
    compacted = _base_bundle()
    compacted.tool_raw.append(ToolRawRecord("r1", "agent", 1, "c1", "read_file", args_a, out_a))
    compacted.tool_visible.append(ToolVisibleRecord("r1", "agent", 1, "c1", "read_file", out_a))
    compacted.model_physical.append(
        ModelPhysicalRecord("r1", "agent", 1, 1, (ObservedMessage(0, "human", content_sha256("summary")),))
    )
    compacted.coverage_gaps.append(
        CoverageGap(code="COMPACTION_UNSUPPORTED", message="Context compaction occurred during run.")
    )
    r_unk = KleeneVerifier().verify(compacted)
    assert r_unk.verdict is Verdict.UNKNOWN
    assert [f.code for f in r_unk.findings] == ["COMPACTION_UNSUPPORTED"]

    # Proven violation + coverage gap -> FAIL (Kleene K3: False AND Unknown == False)
    violated = _base_bundle()
    violated.tool_raw.append(ToolRawRecord("r1", "agent", 1, "c1", "read_file", args_a, out_a))
    violated.tool_visible.append(ToolVisibleRecord("r1", "agent", 1, "c1", "read_file", out_a))
    violated.model_physical.append(
        ModelPhysicalRecord(
            "r1",
            "agent",
            1,
            1,
            (
                ObservedMessage(
                    0, "ai", content_sha256(""), tool_calls=(ObservedToolCall(0, "c1", "read_file", args_b),)
                ),
                ObservedMessage(1, "tool", out_a, tool_call_id="c1", tool_name="read_file"),
            ),
        )
    )
    violated.coverage_gaps.append(CoverageGap(code="SUBAGENT_UNSUPPORTED", message="Subagent run not yet verified."))
    r_fail = KleeneVerifier().verify(violated)
    assert r_fail.verdict is Verdict.FAIL
    assert {"ARGS_RESULT_MISMATCH", "SUBAGENT_UNSUPPORTED"} <= {f.code for f in r_fail.findings}


def test_unknown_when_observer_stage_or_counterpart_missing() -> None:
    missing_stage = EvidenceBundle(mounted_stages={"tool_visible", "model_physical"})
    r1 = KleeneVerifier().verify(missing_stage)
    assert r1.verdict is Verdict.UNKNOWN
    assert [f.code for f in r1.findings] == ["MISSING_OBSERVER_STAGE"]

    incomplete_pair = _base_bundle()
    args_h = canonical_json_sha256({"x": 1})
    out_h = content_sha256("ok")
    incomplete_pair.tool_raw.append(ToolRawRecord("r1", "agent", 1, "c1", "t", args_h, out_h))
    incomplete_pair.model_physical.append(
        ModelPhysicalRecord(
            "r1",
            "agent",
            1,
            1,
            (
                ObservedMessage(0, "ai", content_sha256(""), tool_calls=(ObservedToolCall(0, "c1", "t", args_h),)),
                ObservedMessage(1, "tool", out_h, tool_call_id="c1", tool_name="t"),
            ),
        )
    )
    r2 = KleeneVerifier().verify(incomplete_pair)
    assert r2.verdict is Verdict.UNKNOWN
    assert "INCOMPLETE_TOOL_OBSERVATION" in {f.code for f in r2.findings}


def test_unmatched_tool_message_cannot_hide_in_a_complete_request() -> None:
    bundle = _base_bundle()
    args = canonical_json_sha256({})
    out = content_sha256("ok")
    bundle.tool_raw.append(ToolRawRecord("r", "agent", 1, "a", "read", args, out))
    bundle.tool_visible.append(ToolVisibleRecord("r", "agent", 1, "a", "read", out))
    ai = ObservedMessage(0, "ai", content_sha256(""), tool_calls=(ObservedToolCall(0, "a", "read", args),))
    result = ObservedMessage(1, "tool", out, tool_call_id="a", tool_name="read")

    for extra_id in ("a", "other"):
        extra = ObservedMessage(2, "tool", out, tool_call_id=extra_id, tool_name="read")
        bundle.model_physical[:] = [ModelPhysicalRecord("r", "agent", 1, 1, (ai, result, extra))]
        report = KleeneVerifier().verify(bundle)
        assert report.verdict is Verdict.UNKNOWN
        assert [f.code for f in report.findings] == ["UNMATCHED_TOOL_RESULT"]
        assert report.findings[0].details["tool_msg_index"] == 2


def test_standalone_tool_result_is_unknown() -> None:
    bundle = _base_bundle()
    result = ObservedMessage(0, "tool", content_sha256("ok"), tool_call_id="a", tool_name="read")
    bundle.model_physical.append(ModelPhysicalRecord("r", "agent", 1, 1, (result,)))
    report = KleeneVerifier().verify(bundle)
    assert report.verdict is Verdict.UNKNOWN
    assert [f.code for f in report.findings] == ["UNMATCHED_TOOL_RESULT"]


def test_unanswered_call_is_unknown_unless_missing_delivery_is_proven() -> None:
    bundle = _base_bundle()
    args = canonical_json_sha256({})
    ai = ObservedMessage(0, "ai", content_sha256(""), tool_calls=(ObservedToolCall(0, "a", "read", args),))
    bundle.model_physical.append(ModelPhysicalRecord("r", "agent", 1, 1, (ai,)))
    report = KleeneVerifier().verify(bundle)
    assert report.verdict is Verdict.UNKNOWN
    assert [f.code for f in report.findings] == ["UNMATCHED_TOOL_CALL"]

    out = content_sha256("ok")
    bundle.tool_raw.append(ToolRawRecord("r", "agent", 1, "a", "read", args, out))
    bundle.tool_visible.append(ToolVisibleRecord("r", "agent", 1, "a", "read", out))
    report = KleeneVerifier().verify(bundle)
    assert report.verdict is Verdict.FAIL
    assert "EXECUTED_RESULT_MISSING_FROM_MODEL_REQUEST" in {f.code for f in report.findings}
