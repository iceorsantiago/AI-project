# StackScout

LLM agent that triages focus-stacking photo series (insect macrophotography) before they are
stacked in PICOLAY: each series goes to **stack**, **ask** the biologist, or **reshoot**.
Runs fully local: `qwen2.5:7b` (Q4) and `embeddinggemma` through Ollama.

## Run (4 commands)
```
ollama pull qwen2.5:7b && ollama pull embeddinggemma
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/graph.py "<specimen folder>" --interactive
.venv/bin/python eval/run_experiments.py            # E1-E3 on eval/test_cases.json
```
A specimen folder holds one sub-folder of JPGs per series, or loose JPGs that are split into
series by EXIF time (a pause > 20 s starts a new series). Use another model with
`STACKSCOUT_MODEL=<ollama model>`.

## Browser interface

With Ollama running and the dependencies installed, start Streamlit from the project root:

```powershell
python -m streamlit run src/app.py --server.address 127.0.0.1
```

Choose a specimen folder or paste its path. Review the photos when a series needs a human
decision, then download the report or decision table. Both the browser and command-line
interfaces reuse human decisions from the local `memory.json` file.

## Workflow (LangGraph, `src/graph.py`)
```
segment → analyze ─(no series)──────────────────────────────► report → END
              │                                                 ▲
              ▼                                                 │
            route ──invalid JSON (≤2 retries)──► route          │
              ├── stack ───────────────┐                        │
              ├── ask ──(interactive)─► human (interrupt) ─┐    │
              ├── reshoot ─────────────┤                   │    │
              └── skip (3 failures) ───┴──────► next ◄─────┘ ───┘ (more series → route)
```

| Req. | Where |
|---|---|
| R1 prompt templates | `src/prompts.py`: router, question, report `ChatPromptTemplate`s (system role, variables, output format) |
| R2 few-shot / CoT | router prompt with 3 examples (`eval/fewshot.json`, held-out series) and a chain-of-thought variant |
| R3 sequential chain | `prompt | ChatOllama | PydanticOutputParser` (router), `prompt | ChatOllama | StrOutputParser` (question, report) |
| R4 parallel chain | `analyze_series`: `RunnableParallel(exif, focus, motion)` merged into one feature dict |
| R5 router | conditional edge `after_route` with 3 routes (stack / ask / reshoot) |
| R6 memory | `src/memory.py`: vector memory (LangChain `InMemoryVectorStore` + `embeddinggemma`, saved to `memory.json`); stores only labelled decisions (the biologist’s answers); the router sees the 3 most similar. Storing its own guesses made errors self-reinforcing (see `eval/results/results.md`) |
| R7 LangGraph | typed `State`, 10 nodes, conditional edges, loop over series and a retry loop on invalid JSON |
| R8 tools | `src/tools.py`: EXIF reader, series split, sharpness/focus coverage, motion jumps |
| R9 structured output | Pydantic `RouteDecision` validated by `PydanticOutputParser` |
| R10 open LLM | Qwen2.5 7B Q4 via Ollama, no paid APIs |
| R11 parameters | router deterministic (T 0.1, top-p 0.9, top-k 20): same series → same route; question/report balanced (T 0.6, 0.9, 40): natural text for a person. Measured in E1 |
| R12 advanced | human-in-the-loop: LangGraph `interrupt` in the `human` node, resumed with `Command(resume=...)` |
| R13 UI | Streamlit (`src/app.py`) and CLI (`--interactive`) |

## Evaluation (`eval/`)
- `make_test_cases.py <data folder>` builds the test set from real series: each real series
  (expected `stack`, or the label in `data/labels.csv`), its first few frames only (`reshoot`)
  and half of it mixed with another series (`ask`). The first series' cases become the few-shot
  examples and are not in the test set.
- `run_experiments.py`: E1 parameters (3 configs × 3 runs), E2 zero-shot / few-shot / CoT,
  E3 plain chain vs. LangGraph agent. Tables in `eval/results/results.md`, every prediction in
  `predictions.jsonl`, agent traces of wrong or retried cases in `e3_agent_failures.json`.

See `AI_USAGE.md` for the AI-usage log.
