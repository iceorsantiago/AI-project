"""Prompt templates (R1) with few-shot examples (R2)."""
from langchain_core.prompts import ChatPromptTemplate

# Few-shot examples taken from the biologist's real decisions (development specimens).
FEW_SHOT = """Examples:
Input: {{"n_shots": 37, "sharp_shots": 30, "blurry_shots": 7, "coverage": 0.71, "jumps": 0}}
Output: {{"route": "stack", "confidence": 0.9, "reasons": ["complete focus sweep", "no movement between shots"]}}

Input: {{"n_shots": 27, "sharp_shots": 12, "blurry_shots": 15, "coverage": 0.48, "jumps": 2}}
Output: {{"route": "ask", "confidence": 0.6, "reasons": ["two large jumps: specimen moved or two views are mixed"]}}

Input: {{"n_shots": 6, "sharp_shots": 1, "blurry_shots": 5, "coverage": 0.20, "jumps": 0}}
Output: {{"route": "reshoot", "confidence": 0.85, "reasons": ["too few shots", "most of the body is never in focus"]}}
"""

ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You triage focus-stacking photo series of insects before they are stacked in PICOLAY.\n"
     "Decide one route: 'stack' (series is complete and steady), 'ask' (doubtful: ask the biologist), "
     "'reshoot' (unusable).\n" + FEW_SHOT +
     "\nAnswer ONLY with JSON matching this format:\n{format_instructions}"),
    ("human", "Series {series_id} measurements: {features}"),
])

QUESTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You write a short question in Spanish for a biologist about a doubtful photo series. "
     "Explain the doubt in one sentence and offer two options. Plain text, max 3 lines."),
    ("human", "Series {series_id}: {features}. Router reasons: {reasons}"),
])

REPORT_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You write a triage report in Spanish for a biologist. For each series give its route and, "
     "for 'reshoot' or 'ask', what to do next. Use a short Markdown list."),
    ("human", "Specimen: {specimen}\nDecisions:\n{decisions}"),
])
