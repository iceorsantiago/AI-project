"""StackScout agent: LangGraph workflow (R7) with router (R5), parallel analysis (R4),
structured output (R9) and a retry loop when the LLM returns invalid JSON.

Run:  python src/graph.py "<specimen folder>"
"""
from __future__ import annotations

import json
import sys
import time
from typing import Literal, TypedDict

from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_ollama import ChatOllama
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

import tools
from prompts import QUESTION_PROMPT, REPORT_PROMPT, ROUTER_PROMPT

MODEL = "qwen3:4b-instruct-2507-q4_K_M"
# R11: deterministic settings for routing, balanced settings for text generation
router_llm = ChatOllama(model=MODEL, temperature=0.1, top_p=0.9, top_k=20)
writer_llm = ChatOllama(model=MODEL, temperature=0.6, top_p=0.9, top_k=40)


class RouteDecision(BaseModel):
    route: Literal["stack", "ask", "reshoot"]
    confidence: float = Field(ge=0, le=1)
    reasons: list[str]


parser = PydanticOutputParser(pydantic_object=RouteDecision)
router_chain = ROUTER_PROMPT.partial(format_instructions=parser.get_format_instructions()) | router_llm | parser
question_chain = QUESTION_PROMPT | writer_llm | StrOutputParser()      # R3 sequential chain
report_chain = REPORT_PROMPT | writer_llm | StrOutputParser()

# R4: three measurements of one series computed in parallel and combined
analyze_series = RunnableParallel(
    exif=RunnableLambda(tools.exif_stats),
    focus=RunnableLambda(tools.focus_stats),
    motion=RunnableLambda(tools.motion_stats),
) | RunnableLambda(lambda r: {**r["exif"], **r["focus"], **r["motion"]})


class State(TypedDict, total=False):
    folder: str
    series: list
    features: list
    idx: int
    retries: int
    decisions: list
    report: str


def segment(state: State) -> State:
    shots = tools.read_shots(state["folder"])
    series = [s for s in tools.split_series(shots) if len(s) >= 3]
    print(f"[segment] {len(shots)} shots -> {len(series)} series")
    return {"series": series, "idx": 0, "retries": 0, "decisions": []}


def analyze(state: State) -> State:
    feats = analyze_series.batch(state["series"])
    for i, f in enumerate(feats):
        print(f"[analyze] S{i+1:02d} {f}")
    return {"features": feats}


def route(state: State) -> State:
    i = state["idx"]
    sid = f"S{i+1:02d}"
    try:
        d = router_chain.invoke({"series_id": sid, "features": json.dumps(state["features"][i])})
    except Exception as e:  # invalid JSON -> retry loop
        print(f"[route] {sid} invalid output ({type(e).__name__}), retry {state['retries']+1}")
        return {"retries": state["retries"] + 1}
    print(f"[route] {sid} -> {d.route} ({d.confidence}) {d.reasons}")
    dec = {"series": sid, "shots": state["features"][i]["n_shots"], **d.model_dump()}
    return {"decisions": state["decisions"] + [dec], "retries": 0}


def after_route(state: State) -> str:
    if 0 < state["retries"] <= 2:
        return "route"                       # retry loop
    if state["retries"] > 2:
        return "skip"
    return state["decisions"][-1]["route"]   # 3 routes


def stack(state: State) -> State:
    last = state["decisions"][-1]
    last["action"] = "PICOLAY queued"
    return {}


def ask(state: State) -> State:
    last = state["decisions"][-1]
    i = state["idx"]
    last["question"] = question_chain.invoke(
        {"series_id": last["series"], "features": state["features"][i], "reasons": last["reasons"]})
    print(f"[ask] {last['series']}: {last['question']}")
    return {}


def reshoot(state: State) -> State:
    state["decisions"][-1]["action"] = "added to reshoot list"
    return {}


def skip(state: State) -> State:
    return {"retries": 0}


def next_series(state: State) -> State:
    return {"idx": state["idx"] + 1}


def more(state: State) -> str:
    return "route" if state["idx"] < len(state["series"]) else "report"


def report(state: State) -> State:
    txt = report_chain.invoke({"specimen": state["folder"],
                               "decisions": json.dumps(state["decisions"], ensure_ascii=False, indent=1)})
    return {"report": txt}


def build():
    g = StateGraph(State)
    for name, fn in [("segment", segment), ("analyze", analyze), ("route", route), ("stack", stack),
                     ("ask", ask), ("reshoot", reshoot), ("skip", skip), ("next", next_series),
                     ("report", report)]:
        g.add_node(name, fn)
    g.set_entry_point("segment")
    g.add_edge("segment", "analyze")
    g.add_edge("analyze", "route")
    g.add_conditional_edges("route", after_route,
                            {"stack": "stack", "ask": "ask", "reshoot": "reshoot", "route": "route", "skip": "skip"})
    for n in ("stack", "ask", "reshoot", "skip"):
        g.add_edge(n, "next")
    g.add_conditional_edges("next", more, {"route": "route", "report": "report"})
    g.add_edge("report", END)
    return g.compile()


if __name__ == "__main__":
    folder = sys.argv[1]
    t0 = time.time()
    out = build().invoke({"folder": folder}, {"recursion_limit": 200})
    print("\n=== REPORT ===\n" + out["report"])
    print(f"\n[done in {time.time()-t0:.0f}s]")
