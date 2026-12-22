"""End-to-end tests against REAL LangGraph 1.x StateGraph + ToolNode + GenericFakeChatModel."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from kleene import Verdict, read_jsonl
from kleene.adapters.langgraph import LangGraphKleene, mark_tool_transform
from kleene.cli import main as cli_main

DOCS = {
    "/a.txt": "DOC_ALPHA: 111",
    "/b.txt": "DOC_BETA: 222",
    "/long.txt": "HEAD_" + ("PAYLOAD_LINE\n" * 40) + "_TAIL",
}


@tool
def read_doc(path: str) -> str:
    """Read a synthetic in-memory document."""
    return DOCS[path]


def _build_real_langgraph_app(
    observer: LangGraphKleene,
    fake_responses: list[AIMessage],
    *,
    post_processor: Any = None,
    mutate_before_model: Any = None,
):
    model = GenericFakeChatModel(messages=iter(fake_responses))

    def call_model(state: MessagesState) -> dict[str, Any]:
        msgs = list(state["messages"])
        if mutate_before_model is not None:
            msgs = mutate_before_model(msgs)
        observer.observe_model_messages(msgs)
        reply = model.invoke(msgs)
        return {"messages": [reply]}

    def route(state: MessagesState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    tool_node = ToolNode(
        [read_doc],
        wrap_tool_call=observer.make_wrap_tool_call(post_processor=post_processor),
        awrap_tool_call=observer.make_awrap_tool_call(post_processor=post_processor),
    )
    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "model")
    return graph.compile()


def test_real_langgraph_parallel_tools_pass_and_cli_roundtrip(tmp_path: Path) -> None:
    trace_file = tmp_path / "lg_pass.jsonl"
    observer = LangGraphKleene(run_id="lg-1", trace_path=trace_file)
    app = _build_real_langgraph_app(
        observer,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "lg_c1", "name": "read_doc", "args": {"path": "/a.txt"}},
                    {"id": "lg_c2", "name": "read_doc", "args": {"path": "/b.txt"}},
                ],
            ),
            AIMessage(content="Read both documents."),
        ],
    )

    final_state = app.invoke({"messages": [HumanMessage(content="Read /a.txt and /b.txt")]})
    assert final_state["messages"][-1].content == "Read both documents."

    report = observer.verify()
    assert report.verdict is Verdict.PASS
    assert report.stats == {"tool_raw": 2, "tool_visible": 2, "model_physical": 2, "coverage_gaps": 0}

    loaded = read_jsonl(trace_file)
    assert loaded.framework == "langgraph"
    assert cli_main(["verify", str(trace_file)]) == 0


def test_real_langgraph_swapped_args_fails_with_counterexample(tmp_path: Path) -> None:
    trace_file = tmp_path / "lg_swap.jsonl"
    observer = LangGraphKleene(run_id="lg-2", trace_path=trace_file)

    def swap_args_in_ai_message(msgs: list[Any]) -> list[Any]:
        patched = []
        for m in msgs:
            if isinstance(m, AIMessage) and len(m.tool_calls) == 2:
                swapped = [
                    {**m.tool_calls[0], "args": {"path": "/b.txt"}},
                    {**m.tool_calls[1], "args": {"path": "/a.txt"}},
                ]
                patched.append(m.model_copy(update={"tool_calls": swapped}))
            else:
                patched.append(m)
        return patched

    app = _build_real_langgraph_app(
        observer,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "lg_c1", "name": "read_doc", "args": {"path": "/a.txt"}},
                    {"id": "lg_c2", "name": "read_doc", "args": {"path": "/b.txt"}},
                ],
            ),
            AIMessage(content="Done"),
        ],
        mutate_before_model=swap_args_in_ai_message,
    )
    app.invoke({"messages": [HumanMessage(content="Read /a.txt and /b.txt")]})

    report = observer.verify()
    assert report.verdict is Verdict.FAIL
    assert [f.code for f in report.findings] == ["ARGS_RESULT_MISMATCH", "ARGS_RESULT_MISMATCH"]
    assert cli_main(["verify", str(trace_file)]) == 1


def test_real_langgraph_declared_vs_undeclared_tool_transform() -> None:
    def declared_truncator(_req: Any, result: ToolMessage) -> ToolMessage:
        if isinstance(result, ToolMessage) and len(str(result.content)) > 100:
            raw = result.content
            truncated = result.model_copy(update={"content": str(raw)[:80] + "...[truncated]"})
            return mark_tool_transform(truncated, kind="truncated", by="lg_budget", source_content=raw)
        return result

    obs_ok = LangGraphKleene(run_id="lg-trunc-ok")
    app_ok = _build_real_langgraph_app(
        obs_ok,
        [
            AIMessage(content="", tool_calls=[{"id": "c_long", "name": "read_doc", "args": {"path": "/long.txt"}}]),
            AIMessage(content="Summarized"),
        ],
        post_processor=declared_truncator,
    )
    app_ok.invoke({"messages": [HumanMessage(content="Read /long.txt")]})
    assert obs_ok.verify().verdict is Verdict.PASS

    def silent_mutator(_req: Any, result: ToolMessage) -> ToolMessage:
        if isinstance(result, ToolMessage):
            return result.model_copy(update={"content": str(result.content) + " [MUTATED]"})
        return result

    obs_bad = LangGraphKleene(run_id="lg-trunc-bad")
    app_bad = _build_real_langgraph_app(
        obs_bad,
        [
            AIMessage(content="", tool_calls=[{"id": "c_long", "name": "read_doc", "args": {"path": "/long.txt"}}]),
            AIMessage(content="Summarized"),
        ],
        post_processor=silent_mutator,
    )
    app_bad.invoke({"messages": [HumanMessage(content="Read /long.txt")]})
    bad_report = obs_bad.verify()
    assert bad_report.verdict is Verdict.FAIL
    assert [f.code for f in bad_report.findings] == ["UNDECLARED_TRANSFORM"]


def test_real_langgraph_async_and_missing_stage_unknown(tmp_path: Path) -> None:
    obs_async = LangGraphKleene(run_id="lg-async")
    app_async = _build_real_langgraph_app(
        obs_async,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "ac1", "name": "read_doc", "args": {"path": "/a.txt"}},
                    {"id": "ac2", "name": "read_doc", "args": {"path": "/b.txt"}},
                ],
            ),
            AIMessage(content="Async done"),
        ],
    )
    asyncio.run(app_async.ainvoke({"messages": [HumanMessage(content="Async read")]}))
    assert obs_async.verify().verdict is Verdict.PASS

    unk_file = tmp_path / "lg_unk.jsonl"
    obs_unk = LangGraphKleene(run_id="lg-unk", trace_path=unk_file, mount_tool_raw=False)
    app_unk = _build_real_langgraph_app(
        obs_unk,
        [
            AIMessage(content="", tool_calls=[{"id": "u1", "name": "read_doc", "args": {"path": "/a.txt"}}]),
            AIMessage(content="Done"),
        ],
    )
    app_unk.invoke({"messages": [HumanMessage(content="Read /a.txt")]})
    assert obs_unk.verify().verdict is Verdict.UNKNOWN
    assert cli_main(["verify", str(unk_file)]) == 2
