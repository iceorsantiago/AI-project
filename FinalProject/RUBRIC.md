# Project specification and rubric: Intelligent Agent with LangChain and LangGraph

Copied from the course's project specification (given to us as JSON). StackScout is an Option B
("Bring Your Own Idea") project; the one-page proposal had to be approved before development.

## Minimum technical requirements

Every Required item must be present; a missing one costs points even if the agent works.

| ID | Requirement | Minimum evidence | Level |
|---|---|---|---|
| R1 | Prompt templates | At least 3 ChatPromptTemplates with system role, variables and output format instructions | Required |
| R2 | Few-shot or CoT prompting | One prompt with >= 3 examples or explicit step-by-step reasoning | Required |
| R3 | Sequential chain | A multi-step LCEL chain (prompt \| llm \| parser \| ...) | Required |
| R4 | Parallel chain | RunnableParallel running >= 2 branches whose results are combined | Required |
| R5 | Router | RunnableBranch or a LangGraph conditional edge with >= 3 routes | Required |
| R6 | Memory | Conversation memory (buffer or summary) or vector memory (Chroma/FAISS) used across turns | Required |
| R7 | LangGraph workflow | StateGraph with typed state, >= 4 nodes, conditional edges and at least one loop or retry | Required |
| R8 | Tool use | >= 1 tool the agent calls: custom Python function, SQL query, API or code execution | Required |
| R9 | Structured output | At least one step returns validated JSON (Pydantic model or JSON parser) | Required |
| R10 | Open LLM | All inference with open-weight models via Ollama, LM Studio or HF Transformers; no paid APIs | Required |
| R11 | Parameter tuning | Temperature, top-p and top-k set deliberately per node and justified (Section 4) | Required |
| R12 | Advanced technique | One of: RAG, planner-executor, self-reflection/critique loop, human-in-the-loop, multi-agent | Required (choose 1) |
| R13 | User interface | Streamlit, Gradio or a clean CLI | Optional (bonus) |

## Reference architecture

Environment <-> LLM reasoning <-> Tools/Actions <-> Output. The diagram is a template: rename and
replace nodes, but keep a router, at least one tool node, a check or retry loop, and shared state.
Every node reads and writes the shared graph state; each node may use a different model or
different inference parameters.

## Experiments and evaluation

Three small experiments on a fixed test set, reported in tables. The goal is to show why the design
choices were made, not state-of-the-art scores.

- Test set: >= 15 cases, each with inputs plus expected output or a grading criterion; must cover every route.
- E1 Inference parameters: the same node with >= 3 configurations. Report accuracy or a quality score and consistency across 3 repeated runs.
  - Deterministic: temperature 0.0–0.2, top-p 0.9, top-k 20 (routing, extraction, SQL)
  - Balanced: temperature 0.5–0.7, top-p 0.9, top-k 40 (explanations, summaries)
  - Creative: temperature 0.9–1.2, top-p 0.95, top-k 100 (brainstorming, varied exercises)
- E2 Prompting strategies: zero-shot vs few-shot vs chain-of-thought on the same task. Report accuracy and average latency.
- E3 Agent strategies: two designs (e.g. simple chain vs LangGraph agent, with vs without reflection or memory). Report success rate, number of LLM calls and latency.
- Debugging evidence: at least one documented failure with the input, the trace of nodes visited (printed state or LangSmith/Langfuse trace), the cause and the fix.

## Constraints and rules

- Teams of 1–2; in two-person teams both members must be able to explain any part of the code.
- Open-weight models only, 1B–8B parameters recommended, Q4/Q5 quantization (e.g. Qwen2.5, Llama 3.x, Gemma, Phi). A smaller routing model and a larger generation model is allowed.
- Must run on a laptop with 8–16 GB RAM or free Google Colab; do not design around a GPU you do not have.
- Data: public, synthetic or your own; no personal or confidential data without permission.
- Generative AI is allowed for coding and writing. Keep a short AI-usage log: tool used, what it produced, what you changed. You are responsible for every line you submit.
- Keep it small and working: a simple agent that runs end to end scores higher than an ambitious one that does not run.

## Deliverables

1. Code repository (GitHub or ZIP): README.md explaining how to install the model, install dependencies, and run the agent in under 5 commands.
2. Technical report: scientific paper style, 4–6 pages, PDF, IEEE two-column template (LaTeX/Overleaf or Word). Sections: Abstract (max 200 words); I. Introduction (problem, motivation); II. Related Work; III. System Design (architecture diagram, LangGraph state, nodes and edges, prompts, tools, models); IV. Experimental Setup (test set, metrics, parameter configurations); V. Results (E1–E3 tables, figures); VI. Discussion (failure analysis, limitations); VII. Conclusions and Future Work; References (IEEE style). Appendix: AI-usage log (not counted in the page limit).
3. Demo video, 3–5 minutes: the agent solving at least 3 test cases, including one test case for each main route.
4. Oral defense, 10 minutes per team: a short demo, questions on the code, and possibly a small live change (add a route, change a prompt, swap the model).

Suggested layout: `README.md`, `requirements.txt`, `src/{prompts,chains,tools,graph,app}.py`, `data/`, `eval/{test_cases.json,experiments.ipynb}`, `report/`.

## Timeline

Two weekends. Day 01: choose option (Option B proposal due before the first weekend); environment and model running, R1–R4 and R8 working in isolation. Day 02: LangGraph end to end with router and memory; test set, E1–E3, debugging, advanced technique. Day 03: report, video, code cleanup, README. Following week: oral defense.

## Grading rubric (maximum 10)

| Criterion | Description | Points |
|---|---|---|
| Functionality | The agent runs end to end on the test cases and solves the stated problem | 2.0 |
| Prompt engineering | Quality of templates, few-shot/CoT design, clear output formats (R1, R2, R9) | 1.0 |
| LangChain chains | Correct sequential, parallel, router and memory components (R3–R6) | 1.5 |
| LangGraph workflow | State design, nodes, conditional edges, loops, tool integration (R7, R8) | 1.5 |
| Advanced technique | Correct and useful implementation of the chosen technique (R12) | 0.5 |
| Experiments and evaluation | E1–E3 executed, parameters justified, results analyzed, failure documented (R11) | 1.5 |
| Paper and code quality | Clear report, readable code, working README, AI-usage log | 1.0 |
| Oral defense | Each member explains the design and code; live change completed | 1.0 |
| User interface (optional) | UI (R13), originality of an Option B project, exceptional analysis | 0.5 |

Penalty: a team whose members cannot explain their own code in the defense may have the
Functionality and LangGraph scores reduced, whatever the quality of the submission.
