"""Experiments E1-E3 on the fixed test set (eval/test_cases.json). Results go to eval/results/.

E1  inference parameters: router (few-shot) with deterministic / balanced / creative, 3 runs each
E2  prompting strategies: zero-shot vs few-shot vs chain-of-thought (deterministic)
E3  agent strategies: plain LCEL chain (one call, no retry, no memory) vs the LangGraph agent
    (retry loop + vector memory + question/report nodes)

  python eval/run_experiments.py [--runs 3] [--only E1,E2,E3] [--limit N]
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from langchain_core.callbacks import BaseCallbackHandler  # noqa: E402

import graph as G  # noqa: E402
from memory import DecisionMemory  # noqa: E402

OUT = ROOT / "eval" / "results"
ROUTES = ("stack", "ask", "reshoot")


class CallCounter(BaseCallbackHandler):
    def __init__(self):
        self.n = 0

    def on_chat_model_start(self, *a, **k):
        self.n += 1


def route_once(chain, case):
    """One router call. -> (route or 'invalid', seconds, error)"""
    t = time.time()
    try:
        d = chain.invoke({"series_id": case["id"], "features": json.dumps(case["features"]), "memory": "none"})
        return d.route, time.time() - t, ""
    except Exception as e:
        return "invalid", time.time() - t, f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"


def accuracy(preds, cases):
    return sum(p == c["expected"] for p, c in zip(preds, cases)) / len(cases)


def confusion(preds, cases) -> str:
    cols = ROUTES + ("invalid",)
    lines = ["| expected \\ predicted | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for r in ROUTES:
        cnt = Counter(p for p, c in zip(preds, cases) if c["expected"] == r)
        lines.append(f"| {r} | " + " | ".join(str(cnt[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def e1(cases, runs, md, preds_log):
    rows = []
    for cfg in ("deterministic", "balanced", "creative"):
        chain = G.make_router("few", cfg)
        all_preds, lat, inval = [], [], 0
        for r in range(runs):
            preds = []
            for c in cases:
                p, s, err = route_once(chain, c)
                preds.append(p)
                lat.append(s)
                inval += p == "invalid"
                preds_log.append({"exp": "E1", "config": cfg, "run": r + 1, "case": c["id"],
                                  "expected": c["expected"], "pred": p, "s": round(s, 2), "error": err})
            all_preds.append(preds)
            print(f"[E1] {cfg} run {r + 1}: acc {accuracy(preds, cases):.2f}")
        accs = [accuracy(p, cases) for p in all_preds]
        consistent = sum(len({run[i] for run in all_preds}) == 1 for i in range(len(cases))) / len(cases)
        p = G.PARAMS[cfg]
        rows.append({"config": cfg, "temperature": p["temperature"], "top_p": p["top_p"], "top_k": p["top_k"],
                     "acc_mean": round(st.mean(accs), 3), "acc_sd": round(st.pstdev(accs), 3),
                     "acc_runs": " / ".join(f"{a:.2f}" for a in accs),
                     "consistency_3_runs": round(consistent, 3), "invalid_json": inval,
                     "latency_s": round(st.mean(lat), 2)})
        if cfg == "deterministic":
            md.append("### E1 confusion matrix (deterministic, run 1)\n\n" + confusion(all_preds[0], cases) + "\n")
    write_csv("e1_parameters.csv", rows)
    md.insert(0, "## E1: Inference parameters (router, few-shot, %d runs)\n\n" % runs + table(rows) + "\n")


def e2(cases, md, preds_log):
    rows = []
    for strat in ("zero", "few", "cot"):
        chain = G.make_router(strat, "deterministic")
        preds, lat, inval = [], [], 0
        for c in cases:
            p, s, err = route_once(chain, c)
            preds.append(p)
            lat.append(s)
            inval += p == "invalid"
            preds_log.append({"exp": "E2", "config": strat, "run": 1, "case": c["id"],
                              "expected": c["expected"], "pred": p, "s": round(s, 2), "error": err})
        rows.append({"strategy": {"zero": "zero-shot", "few": "few-shot (3 ex.)", "cot": "chain-of-thought"}[strat],
                     "accuracy": round(accuracy(preds, cases), 3), "invalid_json": inval,
                     "latency_s": round(st.mean(lat), 2)})
        print(f"[E2] {strat}: acc {rows[-1]['accuracy']:.2f}, {rows[-1]['latency_s']} s")
    write_csv("e2_prompting.csv", rows)
    md.append("## E2: Prompting strategies (router, deterministic)\n\n" + table(rows) + "\n")


def e3(cases, md, preds_log, traces):
    rows = []
    # A: plain chain
    chain, cb = G.make_router("few", "deterministic"), CallCounter()
    preds, lat = [], []
    for c in cases:
        t = time.time()
        try:
            p = chain.invoke({"series_id": c["id"], "features": json.dumps(c["features"]), "memory": "none"},
                             {"callbacks": [cb]}).route
        except Exception:
            p = "invalid"
        lat.append(time.time() - t)
        preds.append(p)
        preds_log.append({"exp": "E3", "config": "chain", "run": 1, "case": c["id"],
                          "expected": c["expected"], "pred": p, "s": round(lat[-1], 2), "error": ""})
    rows.append({"design": "A: LCEL chain (router only)", "success_rate": round(accuracy(preds, cases), 3),
                 "llm_calls_per_case": round(cb.n / len(cases), 2), "latency_s": round(st.mean(lat), 2)})
    print(f"[E3] chain: {rows[-1]}")

    # B: LangGraph agent, fresh vector memory that fills up as it goes
    mem_path = OUT / "e3_memory.json"
    mem_path.unlink(missing_ok=True)
    memory = DecisionMemory(mem_path)
    for ex in json.loads((ROOT / "eval" / "fewshot.json").read_text()):   # held-out labelled cases
        memory.remember(ex["input"], ex["output"]["route"], "labelled")
    agent = G.build(memory=memory, verbose=False)
    cb, preds, lat = CallCounter(), [], []
    for c in cases:
        t, visited, state = time.time(), [], {}
        inp = {"folder": c["id"], "series_ids": [c["id"]], "series": [c["files"]], "features": [c["features"]]}
        for upd in agent.stream(inp, {"callbacks": [cb], "recursion_limit": 50}, stream_mode="updates"):
            for node, val in upd.items():
                visited.append(node)
                state.update(val or {})
        lat.append(time.time() - t)
        d = (state.get("decisions") or [{"route": "invalid"}])[0]
        p = d["route"]
        preds.append(p)
        preds_log.append({"exp": "E3", "config": "agent", "run": 1, "case": c["id"],
                          "expected": c["expected"], "pred": p, "s": round(lat[-1], 2), "error": ""})
        if p != c["expected"] or d.get("attempts", 1) > 1 or p == "error":
            traces.append({"case": c["id"], "expected": c["expected"], "features": c["features"],
                           "nodes": visited, "decision": d})
    rows.append({"design": "B: LangGraph agent (retry + memory + ask/report)",
                 "success_rate": round(accuracy(preds, cases), 3),
                 "llm_calls_per_case": round(cb.n / len(cases), 2), "latency_s": round(st.mean(lat), 2)})
    print(f"[E3] agent: {rows[-1]}")
    write_csv("e3_agents.csv", rows)
    md.append("## E3: Agent strategies\n\n" + table(rows) + "\n")


def table(rows) -> str:
    keys = list(rows[0])
    return "\n".join(["| " + " | ".join(keys) + " |", "|---" * len(keys) + "|"] +
                     ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--only", default="E1,E2,E3")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cases = json.loads((ROOT / "eval" / "test_cases.json").read_text())
    if a.limit:
        cases = cases[: a.limit]
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{len(cases)} cases, model {G.MODEL}: " + str(Counter(c["expected"] for c in cases)))
    t0, preds_log, traces, sections = time.time(), [], [], {}
    for exp in a.only.split(","):
        md = []
        if exp == "E1":
            e1(cases, a.runs, md, preds_log)
        elif exp == "E2":
            e2(cases, md, preds_log)
        elif exp == "E3":
            e3(cases, md, preds_log, traces)
        sections[exp] = "\n".join(md)
    with (OUT / "predictions.jsonl").open("w") as fh:
        fh.writelines(json.dumps(p) + "\n" for p in preds_log)
    (OUT / "e3_agent_failures.json").write_text(json.dumps(traces, indent=1))
    head = (f"# StackScout results\n\nModel `{G.MODEL}` via Ollama. {len(cases)} test cases "
            f"({dict(Counter(c['expected'] for c in cases))}). Total time {time.time() - t0:.0f} s.\n\n")
    (OUT / "results.md").write_text(head + "\n".join(sections[e] for e in sections))
    print(f"\nwritten to {OUT}/results.md ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
