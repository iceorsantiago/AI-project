"""Prompt templates (R1) with few-shot examples and a chain-of-thought variant (R2).

The router prompt comes in three strategies, compared in experiment E2:
  zero  - instructions only
  few   - instructions + >= 3 worked examples
  cot   - instructions + examples + explicit step-by-step checks written into a `reasoning` field
"""
import json
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate

# Few-shot examples. If eval/fewshot.json exists (examples measured on held-out series that are
# NOT in the test set, written by eval/make_test_cases.py), those replace these defaults.
_DEFAULT_EXAMPLES = [
    ({"n_shots": 37, "sharp_shots": 30, "blurry_shots": 7, "coverage": 0.71, "jumps": 0},
     {"route": "stack", "confidence": 0.9, "reasons": ["complete focus sweep", "no movement between shots"]}),
    ({"n_shots": 27, "sharp_shots": 12, "blurry_shots": 15, "coverage": 0.48, "jumps": 2},
     {"route": "ask", "confidence": 0.6, "reasons": ["two large jumps: specimen moved or two views are mixed"]}),
    ({"n_shots": 6, "sharp_shots": 1, "blurry_shots": 5, "coverage": 0.20, "jumps": 0},
     {"route": "reshoot", "confidence": 0.85, "reasons": ["too few shots", "most of the body is never in focus"]}),
]
_FEWSHOT_FILE = Path(__file__).resolve().parent.parent / "eval" / "fewshot.json"


def _examples() -> list:
    if _FEWSHOT_FILE.exists():
        return [(e["input"], e["output"]) for e in json.loads(_FEWSHOT_FILE.read_text())]
    return _DEFAULT_EXAMPLES


def _examples_text() -> str:
    lines = ["Examples:"]
    for inp, out in _examples():
        # braces doubled: the text goes inside a ChatPromptTemplate
        lines.append("Input: " + json.dumps(inp).replace("{", "{{").replace("}", "}}"))
        lines.append("Output: " + json.dumps(out).replace("{", "{{").replace("}", "}}"))
    return "\n".join(lines) + "\n"


TASK = ("You triage focus-stacking photo series of insects before they are stacked in PICOLAY.\n"
        "Decide one route: 'stack' (series is complete and steady), 'ask' (doubtful, e.g. large "
        "jumps between frames: the specimen moved or two views are mixed, so ask the biologist), "
        "'reshoot' (unusable: too few shots or most of the body never in focus).\n")

COT = ("Think step by step before deciding, and write these checks in the 'reasoning' field:\n"
       "1. Are there enough shots for a full focus sweep (roughly 10 or more)?\n"
       "2. Is the coverage high, i.e. most of the subject is sharp in some shot?\n"
       "3. Are there large jumps between consecutive frames?\n"
       "Then pick the route that follows from those checks.\n")


def router_prompt(strategy: str = "few") -> ChatPromptTemplate:
    system = TASK
    if strategy in ("few", "cot"):
        system += _examples_text()
    if strategy == "cot":
        system += COT
    system += "\nAnswer ONLY with JSON matching this format:\n{format_instructions}"
    return ChatPromptTemplate.from_messages([
        ("system", system),
        ("human", "Similar past decisions (memory):\n{memory}\n\nSeries {series_id} measurements: {features}"),
    ])


ROUTER_PROMPT = router_prompt("few")

QUESTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You write a short question in Spanish for a biologist about a doubtful photo series. "
     "Explain the doubt in one sentence and offer two options: stack it anyway, or reshoot. "
     "Plain text, max 3 lines."),
    ("human", "Series {series_id}: {features}. Router reasons: {reasons}"),
])

REPORT_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You write a triage report in Spanish for a biologist. For each series give its route and, "
     "for 'reshoot' or 'ask', what to do next. Use a short Markdown list, one line per series."),
    ("human", "Specimen: {specimen}\nDecisions:\n{decisions}"),
])
