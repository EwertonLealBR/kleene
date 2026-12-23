"""Core three-valued (Kleene K3) consistency verifier.

Verifies four cross-stage invariants over an ``EvidenceBundle``:
  1. Transform legality (``TOOL_RAW`` -> ``TOOL_VISIBLE``)
  2. Call identity and args-result binding (``TOOL_VISIBLE`` -> ``MODEL_PHYSICAL``)
  3. Executed result delivery / no silent displacement by interrupted placeholders
  4. Retry binding consistency across physical attempts of one logical model call

Three-valued verdict semantics (Kleene strong logic K3):
  - Any proven invariant violation -> ``FAIL`` (even if coverage gaps also exist).
  - No violation, but missing required stage, incomplete pair, unobserved tool result,
    or recorded ``CoverageGap`` (e.g. unsupported compaction or subagent scope) -> ``UNKNOWN``.
  - Complete observation coverage and all invariants satisfied -> ``PASS``.
"""

from __future__ import annotations

from kleene.schema import (
    EvidenceBundle,
    Finding,
    ObservedMessage,
    ObservedToolCall,
    ToolRawRecord,
    ToolVisibleRecord,
    Verdict,
    VerificationReport,
)


class KleeneVerifier:
    """Evaluates cross-stage tool-call and context consistency invariants."""

    REQUIRED_STAGES = frozenset({"tool_raw", "tool_visible", "model_physical"})

    def verify(self, bundle: EvidenceBundle) -> VerificationReport:
        findings: list[Finding] = []

        # Surface any explicit runtime coverage gaps (e.g. compaction or subagent scope
        # until supported) so incomplete coverage can never yield a misleading PASS.
        for gap in bundle.coverage_gaps:
            findings.append(
                Finding(
                    code=gap.code,
                    severity="UNKNOWN",
                    message=gap.message,
                    details=dict(gap.details),
                )
            )

        missing_stages = sorted(self.REQUIRED_STAGES - bundle.mounted_stages)
        if missing_stages:
            findings.append(
                Finding(
                    code="MISSING_OBSERVER_STAGE",
                    severity="UNKNOWN",
                    message=f"Required observer stage(s) not mounted: {', '.join(missing_stages)}",
                    details={"missing_stages": missing_stages},
                )
            )
            return VerificationReport(
                verdict=Verdict.UNKNOWN,
                findings=tuple(findings),
                stats=self._stats(bundle),
            )

        if not bundle.model_physical:
            findings.append(
                Finding(
                    code="NO_MODEL_PHYSICAL_OBSERVED",
                    severity="UNKNOWN",
                    message="No MODEL_PHYSICAL request was observed.",
                )
            )
            return VerificationReport(
                verdict=Verdict.UNKNOWN,
                findings=tuple(findings),
                stats=self._stats(bundle),
            )

        raw_by_seq = {r.exec_seq: r for r in bundle.tool_raw}
        vis_by_seq = {v.exec_seq: v for v in bundle.tool_visible}
        all_seqs = sorted(set(raw_by_seq) | set(vis_by_seq))

        paired_execs: list[tuple[ToolRawRecord, ToolVisibleRecord]] = []
        for seq in all_seqs:
            raw = raw_by_seq.get(seq)
            vis = vis_by_seq.get(seq)
            if raw is None or vis is None:
                findings.append(
                    Finding(
                        code="INCOMPLETE_TOOL_OBSERVATION",
                        severity="UNKNOWN",
                        message=(
                            f"Execution seq={seq} missing {'TOOL_RAW' if raw is None else 'TOOL_VISIBLE'} record."
                        ),
                        details={"exec_seq": seq, "has_raw": raw is not None, "has_visible": vis is not None},
                    )
                )
                continue

            # Invariant 1: Transform legality (TOOL_RAW -> TOOL_VISIBLE)
            if vis.tool_call_id != raw.tool_call_id or vis.tool_name != raw.tool_name:
                findings.append(
                    Finding(
                        code="TOOL_STAGE_IDENTITY_DRIFT",
                        severity="FAIL",
                        message=(
                            f"TOOL_RAW ({raw.tool_call_id}/{raw.tool_name}) diverged from "
                            f"TOOL_VISIBLE ({vis.tool_call_id}/{vis.tool_name})."
                        ),
                        details={"exec_seq": seq},
                    )
                )
            elif vis.visible_sha256 != raw.raw_sha256:
                if not vis.transforms or vis.source_sha256 != raw.raw_sha256:
                    findings.append(
                        Finding(
                            code="UNDECLARED_TRANSFORM",
                            severity="FAIL",
                            message=(
                                f"Tool result for call={raw.tool_call_id} ({raw.tool_name}) changed between "
                                "TOOL_RAW and TOOL_VISIBLE without a declared transform matching raw_sha256."
                            ),
                            details={
                                "exec_seq": seq,
                                "tool_call_id": raw.tool_call_id,
                                "raw_sha256": raw.raw_sha256[:12],
                                "visible_sha256": vis.visible_sha256[:12],
                                "declared_source_sha256": vis.source_sha256[:12] if vis.source_sha256 else None,
                                "transform_count": len(vis.transforms),
                            },
                        )
                    )
            paired_execs.append((raw, vis))

        execs_by_id: dict[str, list[tuple[ToolRawRecord, ToolVisibleRecord]]] = {}
        for pair in paired_execs:
            execs_by_id.setdefault(pair[0].tool_call_id, []).append(pair)

        logical_call_bindings: dict[tuple[str, int], list[tuple[int, int, str, str, str]]] = {}
        ordered_reqs = sorted(bundle.model_physical, key=lambda r: (r.logical_call, r.attempt))

        for req in ordered_reqs:
            bindings, unmatched_results = self._extract_request_pairs(req.messages)
            req_signature: list[tuple[int, int, str, str, str]] = []

            for result in unmatched_results:
                findings.append(
                    Finding(
                        code="UNMATCHED_TOOL_RESULT",
                        severity="UNKNOWN",
                        message=f"No available AI call matches the tool result at msg[{result.index}].",
                        details={
                            "logical_call": req.logical_call,
                            "attempt": req.attempt,
                            "tool_msg_index": result.index,
                        },
                    )
                )

            for ai_idx, ai_call, tool_msg in bindings:
                if tool_msg is None:
                    findings.append(
                        Finding(
                            code="UNMATCHED_TOOL_CALL",
                            severity="UNKNOWN",
                            message=f"No matching tool result for call {ai_call.position} at msg[{ai_idx}].",
                            details={
                                "logical_call": req.logical_call,
                                "attempt": req.attempt,
                                "ai_msg_index": ai_idx,
                                "call_position": ai_call.position,
                            },
                        )
                    )
                    continue
                req_signature.append(
                    (ai_idx, ai_call.position, ai_call.tool_call_id, ai_call.args_sha256, tool_msg.content_sha256)
                )

                candidates = execs_by_id.get(ai_call.tool_call_id, [])
                if tool_msg.is_interrupted_placeholder:
                    # Invariant 3: an executed call matching this AI call's name+args must not be displaced.
                    for raw, _ in candidates:
                        if raw.tool_name == ai_call.tool_name and raw.args_sha256 == ai_call.args_sha256:
                            findings.append(
                                Finding(
                                    code="EXECUTED_CALL_REPLACED_WITH_PLACEHOLDER",
                                    severity="FAIL",
                                    message=(
                                        f"Executed call {ai_call.tool_call_id} ({ai_call.tool_name}) at msg[{ai_idx}] "
                                        "was replaced by an interrupted placeholder in MODEL_PHYSICAL."
                                    ),
                                    details={
                                        "logical_call": req.logical_call,
                                        "attempt": req.attempt,
                                        "ai_msg_index": ai_idx,
                                        "tool_call_id": ai_call.tool_call_id,
                                        "exec_seq": raw.exec_seq,
                                    },
                                )
                            )
                    continue

                if not candidates:
                    findings.append(
                        Finding(
                            code="UNOBSERVED_TOOL_RESULT_IN_REQUEST",
                            severity="UNKNOWN",
                            message=(
                                f"MODEL_PHYSICAL carries a tool result for {ai_call.tool_call_id} "
                                f"({ai_call.tool_name}) with no matching TOOL_RAW/TOOL_VISIBLE observation."
                            ),
                            details={"logical_call": req.logical_call, "tool_call_id": ai_call.tool_call_id},
                        )
                    )
                    continue

                content_matches = [
                    (raw, vis)
                    for raw, vis in candidates
                    if vis.visible_sha256 == tool_msg.content_sha256
                    or (tool_msg.source_sha256 is not None and raw.raw_sha256 == tool_msg.source_sha256)
                ]
                if not content_matches:
                    findings.append(
                        Finding(
                            code="REQUEST_TOOL_RESULT_DRIFT",
                            severity="FAIL",
                            message=(
                                f"ToolMessage for call={ai_call.tool_call_id} in MODEL_PHYSICAL does not match "
                                "any observed TOOL_VISIBLE digest or declared source_sha256."
                            ),
                            details={
                                "logical_call": req.logical_call,
                                "ai_msg_index": ai_idx,
                                "tool_call_id": ai_call.tool_call_id,
                                "delivered_sha256": tool_msg.content_sha256[:12],
                            },
                        )
                    )
                    continue

                # Invariant 2: Args-Result & Tool-Name Binding
                exact_binding = any(
                    raw.tool_name == ai_call.tool_name
                    and (ai_call.args_elided or raw.args_sha256 == ai_call.args_sha256)
                    for raw, _ in content_matches
                )
                if not exact_binding:
                    matched_raw = content_matches[0][0]
                    findings.append(
                        Finding(
                            code="ARGS_RESULT_MISMATCH",
                            severity="FAIL",
                            message=(
                                f"Tool result from exec_seq={matched_raw.exec_seq} ({matched_raw.tool_name}, "
                                f"args={matched_raw.args_sha256[:12]}) was bound to AI call at msg[{ai_idx}] "
                                f"({ai_call.tool_name}, args={ai_call.args_sha256[:12]}) for id={ai_call.tool_call_id}."
                            ),
                            details={
                                "logical_call": req.logical_call,
                                "attempt": req.attempt,
                                "ai_msg_index": ai_idx,
                                "tool_call_id": ai_call.tool_call_id,
                                "expected_args_sha256": ai_call.args_sha256[:12],
                                "actual_exec_args_sha256": matched_raw.args_sha256[:12],
                                "exec_seq": matched_raw.exec_seq,
                            },
                        )
                    )

            # Invariant 4: Retry consistency across physical attempts of the same logical_call
            lkey = (req.caller, req.logical_call)
            if lkey in logical_call_bindings and logical_call_bindings[lkey] != req_signature:
                findings.append(
                    Finding(
                        code="RETRY_BINDING_DRIFT",
                        severity="FAIL",
                        message=f"Tool call/result bindings changed across retries of logical_call={req.logical_call}.",
                        details={"logical_call": req.logical_call, "attempt": req.attempt},
                    )
                )
            else:
                logical_call_bindings[lkey] = req_signature

        # If a compaction coverage gap occurred, earlier executed calls may legitimately have been
        # compacted out of the final MODEL_PHYSICAL request — avoid turning compaction into false FAIL.
        has_compaction_gap = any(g.code == "COMPACTION_UNSUPPORTED" for g in bundle.coverage_gaps)
        if not has_compaction_gap:
            latest_req = ordered_reqs[-1]
            latest_pairs, _ = self._extract_request_pairs(latest_req.messages)
            delivered_pairs = [
                (
                    ai_call.tool_call_id,
                    ai_call.tool_name,
                    ai_call.args_sha256,
                    ai_call.args_elided,
                    tool_msg.content_sha256,
                    tool_msg.source_sha256,
                )
                for _, ai_call, tool_msg in latest_pairs
                if tool_msg is not None and not tool_msg.is_interrupted_placeholder
            ]
            for raw, vis in paired_execs:
                found = any(
                    tc_id == raw.tool_call_id
                    and name == raw.tool_name
                    and (elided or args_h == raw.args_sha256)
                    and (content_h == vis.visible_sha256 or (src_h is not None and src_h == raw.raw_sha256))
                    for tc_id, name, args_h, elided, content_h, src_h in delivered_pairs
                )
                if not found and not any(
                    f.severity == "FAIL" and f.details.get("exec_seq") == raw.exec_seq for f in findings
                ):
                    findings.append(
                        Finding(
                            code="EXECUTED_RESULT_MISSING_FROM_MODEL_REQUEST",
                            severity="FAIL",
                            message=(
                                f"Observed execution seq={raw.exec_seq} ({raw.tool_call_id}/{raw.tool_name}) "
                                "was not delivered with matching args in final MODEL_PHYSICAL."
                            ),
                            details={"exec_seq": raw.exec_seq, "tool_call_id": raw.tool_call_id},
                        )
                    )

        if any(f.severity == "FAIL" for f in findings):
            verdict = Verdict.FAIL
        elif any(f.severity == "UNKNOWN" for f in findings):
            verdict = Verdict.UNKNOWN
        else:
            verdict = Verdict.PASS
        return VerificationReport(verdict=verdict, findings=tuple(findings), stats=self._stats(bundle))

    @staticmethod
    def _extract_request_pairs(
        messages: tuple[ObservedMessage, ...],
    ) -> tuple[list[tuple[int, ObservedToolCall, ObservedMessage | None]], list[ObservedMessage]]:
        result: list[tuple[int, ObservedToolCall, ObservedMessage | None]] = []
        unmatched: list[ObservedMessage] = []
        i = 0
        n = len(messages)
        while i < n:
            msg = messages[i]
            if msg.role == "ai" and msg.tool_calls:
                j = i + 1
                following_tools: list[ObservedMessage] = []
                while j < n and messages[j].role == "tool":
                    following_tools.append(messages[j])
                    j += 1
                used: set[int] = set()
                for call in msg.tool_calls:
                    matched_tm: ObservedMessage | None = None
                    for k, tm in enumerate(following_tools):
                        if k not in used and tm.tool_call_id == call.tool_call_id:
                            matched_tm = tm
                            used.add(k)
                            break
                    result.append((msg.index, call, matched_tm))
                unmatched.extend(tm for k, tm in enumerate(following_tools) if k not in used)
                i = j
            else:
                if msg.role == "tool":
                    unmatched.append(msg)
                i += 1
        return result, unmatched

    @staticmethod
    def _stats(bundle: EvidenceBundle) -> dict[str, int]:
        return {
            "tool_raw": len(bundle.tool_raw),
            "tool_visible": len(bundle.tool_visible),
            "model_physical": len(bundle.model_physical),
            "coverage_gaps": len(bundle.coverage_gaps),
        }
