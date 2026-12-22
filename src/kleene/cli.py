"""Command-line interface for verifying and inspecting Kleene JSONL traces."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from kleene.schema import Verdict, read_jsonl
from kleene.verifier import KleeneVerifier

EXIT_CODES = {
    Verdict.PASS: 0,
    Verdict.FAIL: 1,
    Verdict.UNKNOWN: 2,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kleene",
        description="Verify cross-stage tool-call and context consistency of AI agent traces.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    verify_cmd = sub.add_parser("verify", help="Verify a kleene.v1 JSONL trace file.")
    verify_cmd.add_argument("trace", help="Path to a kleene.v1 JSONL trace file.")
    verify_cmd.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text).",
    )

    inspect_cmd = sub.add_parser("inspect", help="Print a structural summary of a trace file.")
    inspect_cmd.add_argument("trace", help="Path to a kleene.v1 JSONL trace file.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    bundle = read_jsonl(args.trace)
    if args.command == "inspect":
        summary = {
            "framework": bundle.framework,
            "mounted_stages": sorted(bundle.mounted_stages),
            "counts": {
                "tool_raw": len(bundle.tool_raw),
                "tool_visible": len(bundle.tool_visible),
                "model_physical": len(bundle.model_physical),
                "coverage_gaps": len(bundle.coverage_gaps),
            },
            "coverage_gaps": [g.code for g in bundle.coverage_gaps],
            "tools": [
                {
                    "exec_seq": r.exec_seq,
                    "tool_call_id": r.tool_call_id,
                    "tool_name": r.tool_name,
                    "args_sha256": r.args_sha256[:12],
                    "raw_sha256": r.raw_sha256[:12],
                }
                for r in bundle.tool_raw
            ],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    report = KleeneVerifier().verify(bundle)
    if args.format == "json":
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(report.format_text())
    return EXIT_CODES[report.verdict]


if __name__ == "__main__":
    raise SystemExit(main())
