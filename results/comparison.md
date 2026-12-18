# ShelfWatch evaluation: v1 baseline vs v2 snapshot-first

- Model: `qwen3:4b-q4_K_M` (local Ollama, open-weight; marginal API cost $0.00)
- Generated: v1 2026-12-18T13:53:39+08:00 / v2 2026-12-18T13:53:46+08:00
- Same synthetic dataset (3 stores × 4 SKUs), same 3 questions, same grading code (`src/shelfwatch/eval.py`).
- Both runs were sent to a real Sentry project (`sentry_dsn_configured: true` in the JSON); each question is its own trace and conversation. The local capture test remains in `evidence/test.md`.

## Totals

| Metric | v1 baseline | v2 snapshot-first | Change |
|---|---:|---:|---:|
| Correct answers | 0/3 | 3/3 | +3 |
| Model calls | 17 | 6 | -64.7% |
| Tool calls | 51 | 3 | -94.1% |
| Failed tool calls (ToolArgumentError) | 17 | 0 | -17 |
| Input tokens (Ollama prompt_eval_count) | 40,436 | 7,489 | -81.5% |
| Output tokens | 2,105 | 353 | -83.2% |
| Total tokens | 42,541 | 7,842 | -81.6% |
| End-to-end latency (s) | 35.40 | 6.42 | -81.9% |

## Per question

| Question | Version | Correct | Model calls | Tool calls | Failed tools | Input tokens | Output tokens | Latency (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| q1_all | v1 | False | 6 | 32 | 12 | 22,407 | 1,469 | 24.48 |
| q2_north | v1 | False | 5 | 14 | 4 | 10,449 | 478 | 7.49 |
| q3_south_oat | v1 | False | 6 | 5 | 1 | 7,580 | 158 | 3.43 |
| q1_all | v2 | True | 2 | 1 | 0 | 2,501 | 212 | 3.16 |
| q2_north | v2 | True | 2 | 1 | 0 | 2,507 | 83 | 1.75 |
| q3_south_oat | v2 | True | 2 | 1 | 0 | 2,481 | 58 | 1.52 |

## What the traces showed

1. **Broken tool calls (v1).** The `get_sales_history` tool schema advertised `sku_id` while the Python handler expected `sku`. Every first call to that tool failed validation; the model retried with `sku` after reading the error. v1 recorded 17 failed tool calls across the 3 questions; v2 records 0.
2. **Chatty fan-out (v1).** The baseline was instructed to check every store and SKU, so it issued 51 tool calls and 17 model turns for 3 questions, growing the prompt on each turn to 40,436 input tokens. Most of the work was re-sending earlier tool output to the model.
3. **Model limitations cost accuracy (v1).** With the long tool history, the 3B/4B-class model also drifted from the requested JSON schema and produced wrong/hallucinated rows (0/3 graded correct).
4. **Fixes (v2).** Align the schema and handler on `sku` (alias `sku_id` kept for compatibility; unit test), add one compact read-only `get_reorder_snapshot` tool that returns all 12 rows plus a pre-filtered `at_risk` list, and instruct the model to answer only from the snapshot. Result: 6 model calls, 3 tool call, 0 tool errors, 7,842 tokens, 6.42s, 3/3 correct.

## Cost note

- Actual API spend: **$0.00** (local `qwen3:4b-q4_K_M` via Ollama; no hosted model API).
- Token counts come from Ollama's `prompt_eval_count` / `eval_count` per call and are written to Sentry as `gen_ai.usage.input_tokens` / `gen_ai.usage.output_tokens`.
- Illustrative only: if the same token volume ran on a hosted model at $0.10 / 1M input and $0.40 / 1M output tokens, v1 would cost about $0.00489 and v2 about $0.00089 for this 3-question suite. This is a token-proportional example, not a bill.
