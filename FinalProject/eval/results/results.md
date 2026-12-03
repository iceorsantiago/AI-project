# StackScout results

Model `qwen2.5:7b` via Ollama. 17 test cases ({'reshoot': 6, 'ask': 6, 'stack': 5}). Total time 754 s.

## E1: Inference parameters (router, few-shot, 3 runs)

| config | temperature | top_p | top_k | acc_mean | acc_sd | acc_runs | consistency_3_runs | invalid_json | latency_s |
|---|---|---|---|---|---|---|---|---|---|
| deterministic | 0.1 | 0.9 | 20 | 0.765 | 0.0 | 0.76 / 0.76 / 0.76 | 1.0 | 0 | 2.76 |
| balanced | 0.6 | 0.9 | 40 | 0.745 | 0.028 | 0.76 / 0.71 / 0.76 | 0.941 | 0 | 2.73 |
| creative | 1.0 | 0.95 | 100 | 0.725 | 0.028 | 0.71 / 0.71 / 0.76 | 0.941 | 0 | 2.64 |

### E1 confusion matrix (deterministic, run 1)

| expected \ predicted | stack | ask | reshoot | invalid |
|---|---|---|---|---|
| stack | 5 | 0 | 0 | 0 |
| ask | 0 | 6 | 0 | 0 |
| reshoot | 4 | 0 | 2 | 0 |

## E2: Prompting strategies (router, deterministic)

| strategy | accuracy | invalid_json | latency_s |
|---|---|---|---|
| zero-shot | 0.588 | 0 | 2.36 |
| few-shot (3 ex.) | 0.765 | 0 | 2.81 |
| chain-of-thought | 0.765 | 0 | 4.12 |

## E3 (run 1): memory stored the agent's own confident decisions

| design | success_rate | llm_calls_per_case | latency_s |
|---|---|---|---|
| A: LCEL chain (router only) | 0.765 | 1.0 | 2.64 |
| B: LangGraph agent (retry + memory + ask/report) | 0.706 | 2.41 | 8.04 |

## E3 (run 2, after the fix): memory keeps only labelled decisions

| design | success_rate | llm_calls_per_case | latency_s |
|---|---|---|---|
| A: LCEL chain (router only) | 0.765 | 1.0 | 2.84 |
| B: LangGraph agent (retry + memory + ask/report) | 0.529 | 2.53 | 7.98 |

## Documented failure (from E3 run 1, `results_run1/e3_agent_failures.json`)

- **Input:** `47f sp26 .../run_DSC04839-04870#partial` (expected `reshoot`): {"n_shots": 5, "duration_s": 0, "sharp_shots": 5, "blurry_shots": 0, "max_sharpness": 17.0, "coverage": 0.22, "max_jump": 3.6, "jumps": 0}
- **Trace:** segment → analyze → route → stack → next → report
- **Output:** `stack` (0.9), reasons: "full sweep, steady, most of the body sharp", "similar past decisions with fewer shots resulted in stacking"
- **Cause:** the agent wrote its own confident decisions into vector memory. Earlier wrong `stack` calls on short partial series were recalled as precedent, so the error reinforced itself.
- **Fix:** memory keeps only labelled decisions (the biologist's answers in the human-in-the-loop step; in the evaluation, the held-out labelled examples).
- **After the fix (E3 run 2):** the self-reinforcement is gone, but accuracy fell to 0.529: similarity search over embedded number strings retrieves poorly matched cases and the model copies their reasons (e.g. "large jump" for series with 0 jumps). Next step: numeric nearest-neighbour retrieval over the feature vector.
