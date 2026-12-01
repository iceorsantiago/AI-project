# StackScout

Agent that triages focus-stacking photo series (insect macrophotography) before stacking in PICOLAY.

## Run
```
ollama pull qwen3:4b-instruct-2507-q4_K_M
pip install -r requirements.txt
python src/graph.py "<specimen folder with JPGs>"
```

## Status (prototype)
- `src/tools.py`: EXIF reader, series split by time gaps, sharpness/focus coverage, motion jumps (R8)
- `src/prompts.py`: router (few-shot), question and report ChatPromptTemplates (R1, R2)
- `src/graph.py`: LangGraph StateGraph with RunnableParallel analysis (R4), LLM router with 3 routes
  stack / ask / reshoot (R5), Pydantic JSON output (R9), retry loop on invalid JSON (R7),
  per-node temperature/top-p/top-k (R11), Qwen3 4B via Ollama (R10)
- Pending: vector memory (R6), human-in-the-loop interrupt (R12), PICOLAY call, eval set and E1–E3, Streamlit UI
