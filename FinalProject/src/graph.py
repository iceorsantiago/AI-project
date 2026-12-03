"""StackScout agent: LangGraph workflow (R7) with router (R5), parallel analysis (R4),
structured output (R9), vector memory (R6), human-in-the-loop (R12) and a retry loop
when the LLM returns invalid JSON.

Run:  python src/graph.py "<specimen folder>" [--interactive]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from typing import Literal, TypedDict

from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

import tools
from memory import DecisionMemory
from prompts import QUESTION_PROMPT, REPORT_PROMPT, router_prompt

MODEL = os.environ.get("STACKSCOUT_MODEL", "qwen2.5:7b")

# R11: per-node inference parameters (justified in the report, measured in E1)
#   router: deterministic -> the same series must always get the same route
#   writer: balanced      -> fluent, slightly varied questions and reports
PARAMS = {
    "deterministic": dict(temperature=0.1, top_p=0.9, top_k=20),
    "balanced": dict(temperature=0.6, top_p=0.9, top_k=40),
    "creative": dict(temperature=1.0, top_p=0.95, top_k=100),
}


def llm(config: str = "deterministic", model: str = MODEL) -> ChatOllama:
    return ChatOllama(model=model, num_ctx=4096, **PARAMS[config])


class RouteDecision(BaseModel):
    reasoning: str = Field(default="", description="step-by-step checks (only when asked to reason)")
    route: Literal["stack", "ask", "reshoot"]
    confidence: float = Field(ge=0, le=1)
    reasons: list[str]


parser = PydanticOutputParser(pydantic_object=RouteDecision)


def make_router(strategy: str = "few", config: str = "deterministic"):
    """R3 sequential LCEL chain: prompt | llm | Pydantic parser (R9)."""
    return router_prompt(strategy).partial(format_instructions=parser.get_format_instructions()) \
        | llm(config) | parser


def _clean(text: str) -> str:
    """Drop a run-on into a new chat turn, non-Latin script fragments and Markdown code fences."""
    cjk = re.compile(r"[\u3000-\u9fff\uac00-\ud7af]")
    parts = [p for p in re.split(r"\n\s*(?:user|assistant)\s*\n", text) if p.strip()] or [text]
    text = next((p for p in parts if not cjk.search(p)), parts[0])
    text = re.sub(r"[\u3000-\u9fff\uac00-\ud7af]+[^\n]*", "", text)
    text = re.sub(r"^```[a-z]*\n?|\n?```$", "", text.strip())
    return text.strip()


writer_llm = llm("balanced").bind(stop=["<|im_end|>", "<|im_start|>", "\nuser\n"])
question_chain = QUESTION_PROMPT | writer_llm | StrOutputParser() | RunnableLambda(_clean)
report_chain = REPORT_PROMPT | writer_llm | StrOutputParser() | RunnableLambda(_clean)

# R4: three measurements of one series computed in parallel and combined
analyze_series = RunnableParallel(
    exif=RunnableLambda(tools.exif_stats),
    focus=RunnableLambda(tools.focus_stats),
    motion=RunnableLambda(tools.motion_stats),
) | RunnableLambda(lambda r: {**r["exif"], **r["focus"], **r["motion"]})

MAX_RETRIES = 2


class State(TypedDict, total=False):
    folder: str
    series_ids: list
    series: list
    features: list
    idx: int
    retries: int
    error: str
    decisions: list
    report: str
    interactive: bool


def build(router=None, memory: DecisionMemory | None = None, checkpointer=None, verbose: bool = True):
    router = router or make_router()
    log = print if verbose else (lambda *a, **k: None)

    def segment(state: State) -> State:
        if state.get("series"):                      # series given directly (evaluation)
            return {"idx": 0, "retries": 0, "decisions": []}
        found = tools.discover_series(state["folder"])
        log(f"[segment] {len(found)} series")
        return {"series_ids": [s for s, _ in found], "series": [sh for _, sh in found],
                "idx": 0, "retries": 0, "decisions": []}

    def analyze(state: State) -> State:
        if state.get("features"):                    # measurements cached (evaluation)
            return {}
        feats = analyze_series.batch(state["series"])
        for sid, f in zip(state["series_ids"], feats):
            log(f"[analyze] {sid} {f}")
        return {"features": feats}

    def has_series(state: State) -> str:
        return "route" if state.get("series") else "report"

    def route(state: State) -> State:
        i = state["idx"]
        sid, feats = state["series_ids"][i], state["features"][i]
        mem = memory.recall(feats) if memory else "none"
        if state.get("error"):                       # retry: show the model its own mistake
            mem += f"\n\nYour previous answer was invalid ({state['error']}). Reply with ONLY the JSON object."
        try:
            d = router.invoke({"series_id": sid, "features": json.dumps(feats), "memory": mem})
        except Exception as e:                       # invalid JSON -> retry loop
            err = f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"
            log(f"[route] {sid} invalid output ({err}), retry {state['retries'] + 1}")
            return {"retries": state["retries"] + 1, "error": err}
        log(f"[route] {sid} -> {d.route} ({d.confidence}) {d.reasons}")
        dec = {"series": sid, "shots": feats["n_shots"], "route": d.route, "confidence": d.confidence,
               "reasons": d.reasons, "attempts": state["retries"] + 1}
        # Memory keeps only labelled decisions (the biologist's answers, seeded examples).
        # Storing the agent's own guesses made its mistakes self-reinforcing (see eval failure log).
        return {"decisions": state["decisions"] + [dec], "retries": 0, "error": ""}

    def after_route(state: State) -> str:
        if state["retries"] > MAX_RETRIES:
            return "skip"
        if state["retries"] > 0:
            return "route"                           # retry loop
        return state["decisions"][-1]["route"]       # 3 routes

    def _update_last(state: State, **kw) -> State:
        return {"decisions": state["decisions"][:-1] + [{**state["decisions"][-1], **kw}]}

    def stack(state: State) -> State:
        return _update_last(state, action="queued for PICOLAY")

    def reshoot(state: State) -> State:
        return _update_last(state, action="added to reshoot list")

    def ask(state: State) -> State:
        last, i = state["decisions"][-1], state["idx"]
        q = question_chain.invoke({"series_id": last["series"], "features": state["features"][i],
                                   "reasons": last["reasons"]})
        log(f"[ask] {last['series']}: {q}")
        return _update_last(state, question=q, action="waiting for the biologist")

    def after_ask(state: State) -> str:
        return "human" if state.get("interactive") else "next"

    def human(state: State) -> State:                # R12: human in the loop (graph pauses here)
        last, i = state["decisions"][-1], state["idx"]
        answer = str(interrupt({"series": last["series"], "question": last["question"]})).strip()
        choice, _, note = answer.partition(":")
        choice = choice.strip().lower()
        note = note.strip()
        if choice == "pending":
            return _update_last(state, human_answer=answer.lower(), final_route="ask",
                                action="pending human review")

        final = "stack" if choice.startswith(("s", "a", "y")) else "reshoot"   # stack/apilar/yes
        if memory:
            memory.remember(state["features"][i], final, "biologist", note=note)
        log(f"[human] {last['series']}: biologist -> {final}")
        return _update_last(state, human_answer=answer.lower(), final_route=final, biologist_note=note,
                            action="queued for PICOLAY" if final == "stack" else "added to reshoot list")

    def skip(state: State) -> State:
        sid = state["series_ids"][state["idx"]]
        dec = {"series": sid, "route": "error", "action": "router failed 3 times, check by hand",
               "error": state.get("error", "")}
        return {"decisions": state["decisions"] + [dec], "retries": 0, "error": ""}

    def next_series(state: State) -> State:
        return {"idx": state["idx"] + 1}

    def more(state: State) -> str:
        return "route" if state["idx"] < len(state["series"]) else "report"

    def report(state: State) -> State:
        if not state.get("decisions"):
            return {"report": "No usable series (>= 3 JPGs) found."}
        view = [{"series": d["series"], "route": d.get("final_route", d["route"]),
                 "decided_by": "biologist" if "final_route" in d else "agent",
                 "action": d.get("action", ""), "reasons": d.get("reasons", [d.get("error", "")])}
                for d in state["decisions"]]
        txt = report_chain.invoke({"specimen": state["folder"],
                                   "decisions": json.dumps(view, ensure_ascii=False, indent=1)})
        return {"report": txt}

    g = StateGraph(State)
    for name, fn in [("segment", segment), ("analyze", analyze), ("route", route), ("stack", stack),
                     ("ask", ask), ("reshoot", reshoot), ("skip", skip), ("human", human), ("next", next_series),
                     ("report", report)]:
        g.add_node(name, fn)
    g.set_entry_point("segment")
    g.add_edge("segment", "analyze")
    g.add_conditional_edges("analyze", has_series, {"route": "route", "report": "report"})
    g.add_conditional_edges("route", after_route,
                            {"stack": "stack", "ask": "ask", "reshoot": "reshoot", "route": "route", "skip": "skip"})
    g.add_conditional_edges("ask", after_ask, {"human": "human", "next": "next"})
    for n in ("stack", "reshoot", "skip", "human"):
        g.add_edge(n, "next")
    g.add_conditional_edges("next", more, {"route": "route", "report": "report"})
    g.add_edge("report", END)
    return g.compile(checkpointer=checkpointer)


def main():
    ap = argparse.ArgumentParser(description="StackScout: triage focus-stacking series of one specimen")
    ap.add_argument("folder", help="specimen folder (one sub-folder per series, or JPGs split by time)")
    ap.add_argument("--interactive", action="store_true", help="ask the biologist about doubtful series")
    a = ap.parse_args()
    t0 = time.time()
    graph = build(memory=DecisionMemory(), checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "cli"}, "recursion_limit": 500}
    out = graph.invoke({"folder": a.folder, "interactive": a.interactive}, cfg)
    while "__interrupt__" in out:                    # resume after each human answer
        q = out["__interrupt__"][0].value
        ans = input(f"\n[{q['series']}] {q['question']}\n  stack / reshoot > ")
        out = graph.invoke(Command(resume=ans), cfg)
    print("\n=== REPORT ===\n" + out["report"])
    print(f"\n[done in {time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
