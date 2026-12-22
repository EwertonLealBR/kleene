# Kleene

**Three-valued runtime verifier for AI agents (`PASS` / `FAIL` / `UNKNOWN`).**

Named after Stephen Cole Kleene's strong three-valued logic ($K_3$), `kleene` treats incomplete observation honestly:
- **`FAIL`** (`False`): at least one invariant violation is proven with a concrete counterexample (`False ∧ Unknown = False`).
- **`UNKNOWN`** (`Unknown`): no violation was proven, **and** observation coverage is incomplete (missing stage, unrecorded compaction, unsupported subagent scope, or unobserved tool result) — never downgraded to a misleading `PASS`.
- **`PASS`** (`True`): all required observation boundaries are complete and all invariants hold.

## Core Invariants

1. **Transform legality (`TOOL_RAW` → `TOOL_VISIBLE`)**: any byte change between raw execution and visible tool output must carry a declared transform whose `source_sha256` matches `raw_sha256`.
2. **Call identity & args-result binding (`TOOL_VISIBLE` → `MODEL_PHYSICAL`)**: each delivered `ToolMessage` must match an observed execution digest (or declared `source_sha256`) **and** agree on both `tool_name` and `args_sha256` with its paired `AIMessage` call.
3. **No silent displacement**: an executed tool call must not be displaced by a synthetic interrupted placeholder or silently dropped from the final physical request.
4. **Retry consistency**: multiple physical attempts of one logical model call must preserve identical call-result bindings.

## Zero-Dependency Core & CLI

The `kleene` core has **zero runtime dependencies** (Python 3.12+ standard library only) and uses a digest-only portable `kleene.v1` JSONL trace format (no raw prompt or tool text persisted by default):

```bash
pip install kleene
kleene verify trace.jsonl                 # exit 0=PASS, 1=FAIL, 2=UNKNOWN
kleene verify trace.jsonl --format json   # machine-readable CI report
kleene inspect trace.jsonl                # structural summary
```

## Runtime Adapters

- **LangGraph 1.x** (`pip install "kleene[langgraph]"`): `kleene.adapters.langgraph.LangGraphKleene` plugs directly into `langgraph.prebuilt.ToolNode(wrap_tool_call=...)` and wraps any `StateGraph` model invocation.
- **DeerFlow**: maintained separately in `deerflow-extension-kleene` so the DeerFlow integration evolves independently with `deerflow-extension-api`.
