# ShelfWatch — debugging a chatty stock-clerk agent with Sentry Agent Tracing

ShelfWatch is a **synthetic** stock-clerk agent for a fictional three-store coffee roastery. It answers questions such as "Which store-SKU pairs will stock out before their supplier's lead time arrives?" over 12 synthetic store-SKU rows.

This repository is the reproducible companion for a Sentry Agent Tracing Challenge entry. Read the published article on DEV: [51 Tool Calls for 3 Questions: Tracing a Local 4B Agent with Sentry](https://dev.to/senji_wu/51-tool-calls-for-3-questions-tracing-a-local-4b-agent-with-sentry-7oa). It shows a real before/after debugging story on a local open-weight model (`qwen3:4b-q4_K_M` via Ollama — no paid API, no real business data):

| Metric (3 questions) | v1 baseline | v2 snapshot-first |
|---|---:|---:|
| Correct answers | 0/3 | **3/3** |
| Model calls | 17 | **6** |
| Tool calls | 51 | **3** |
| Failed tool calls | 17 | **0** |
| Input / output tokens | 40,436 / 2,105 | **7,489 / 353** |
| Total tokens | 42,541 | **7,842** (-81.6%) |
| End-to-end latency | 35.40 s | **6.42 s** (-81.9%) |

Full tables and per-question numbers: [`results/comparison.md`](results/comparison.md). Raw runs: `results/eval_v1.json`, `results/eval_v2.json` (real runs, 2026-12-18).

**Demo:** [`demo/shelfwatch-demo.mp4`](demo/shelfwatch-demo.mp4) — a 52-second recording of a real local run (one v1 question, then the full v2 suite) with traces arriving in a separate `shelfwatch-demo` Sentry project.

> Requires Python 3.11+, `sentry-sdk` (see `requirements.txt`), and local Ollama with `qwen3:4b-q4_K_M`. The app is fully synthetic and needs no API key or login.

## What was broken in v1

1. **Schema/handler mismatch**: the `get_sales_history` tool schema advertised `sku_id`, while the Python handler required `sku`. The model's first calls failed validation (`ToolArgumentError`); Sentry tool spans would show `status: error` and `error.type: ToolArgumentError` (17 failed tool calls across 3 questions).
2. **Chatty fan-out**: the baseline prompt told the model to check every store and every SKU, so each question produced 5–6 model turns and 5–32 tool calls, re-sending earlier tool output each turn.
3. **Accuracy fell with context bloat**: the small model drifted from the requested JSON schema and hallucinated rows (0/3 correct).

## What changed in v2

- Aligned the tool schema and handler on `sku` (backward-compatible `sku_id` alias; unit test).
- Added one compact read-only batch tool, `get_reorder_snapshot()`, returning all 12 rows plus a pre-filtered `at_risk` list (no arguments to mis-set).
- Instructed the model to answer only from the snapshot, copying the `at_risk` flag instead of recomputing it.
- Result: 2 model calls and 1 tool call per question, 0 tool errors, 3/3 correct.

## Sentry Agent Tracing instrumentation

`src/shelfwatch/tracing.py` uses manual instrumentation for `sentry-sdk` 3.1.0:

- `invoke_agent ShelfWatch` (`sentry.op=gen_ai.invoke_agent`) — root span per question
- `chat qwen3:4b-q4_K_M` (`sentry.op=gen_ai.chat`) — model call with `gen_ai.request.model`, `gen_ai.input.messages` / `gen_ai.output.messages`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`
- `execute_tool <tool>` (`sentry.op=gen_ai.execute_tool`) — tool call with arguments/result; failures set `status=error`, `error.type`, `sentry.status.message`
- `sentry_sdk.ai.set_conversation_id("conv_<version>_<question>")` — groups runs in Sentry Conversations
- `sentry_sdk.new_trace()` — starts a fresh trace for every agent run

When `SENTRY_DSN` is unset, spans are no-ops. When set, spans stream to Sentry as span envelopes (`sentry.trace_lifecycle=stream`). The test suite verifies the emitted envelope against a local HTTP capture endpoint (no Sentry account needed): `tests/test_shelfwatch.py::SentryInstrumentationTests`.

```bash
python -m venv .venv
.venv/Scripts/pip install sentry-sdk
export SENTRY_DSN="https://<key>@<org>.ingest.<region>.sentry.io/<project>"
PYTHONPATH=src .venv/Scripts/python -m shelfwatch.eval --version v1 --out results/eval_v1.json
PYTHONPATH=src .venv/Scripts/python -m shelfwatch.eval --version v2 --out results/eval_v2.json
```

> The runs above were sent to a real Sentry Developer-plan project created on 2026-12-18. You need your own Sentry account/DSN and Ollama with `qwen3:4b-q4_K_M` pulled locally to reproduce.

## Run locally

Prerequisites: Python 3.11+, `sentry-sdk`, Ollama with `qwen3:4b-q4_K_M` (synthetic data only; no API key, no cost).

```bash
.venv/Scripts/python -X utf8 -m unittest discover -s tests -v
PYTHONPATH=src .venv/Scripts/python -X utf8 -m shelfwatch.eval --version v2 --out results/eval_v2.json
```

## Layout

- `src/shelfwatch/data.py` — synthetic dataset + deterministic risk rule
- `src/shelfwatch/tools.py` — tool schemas/handlers (v1 mismatch kept as baseline, v2 fixed + snapshot)
- `src/shelfwatch/llm.py` — stdlib Ollama `/api/chat` client (no OpenAI dependency)
- `src/shelfwatch/agent.py` — v1/v2 loops and prompts
- `src/shelfwatch/tracing.py` — manual Sentry Agent Tracing spans
- `src/shelfwatch/eval.py` — three-question suite, parser and grader
- `tests/test_shelfwatch.py` — 12 tests (rules, tools, grading, loop, Sentry envelope capture and per-run traces)
- `entry/article.md` — the DEV submission article; `entry/screenshots/` — real Sentry screenshots (from `shelfwatch-agent`)
- `demo/shelfwatch-demo.mp4` — 52-second demo recorded from a real run against the `shelfwatch-demo` Sentry project

## Limitations and honesty notes

- All names, stores, SKUs and sales figures are synthetic and generated in `data.py`; there is no company or personal data.
- The model is a local 4B model; token counts come from Ollama's `prompt_eval_count` / `eval_count`; actual hosted-API cost is $0.00. Illustrative per-token cost math is labelled as illustrative in `results/comparison.md`.
- Evaluation set has only 3 questions and the answers are graded exactly; it is a debugging demo, not a benchmark.
- The screenshots in `entry/article.md` come from the real Sentry project (`shelfwatch-agent`) populated by the runs above.

## License

MIT; see `LICENSE`. Code and synthetic data authored for this challenge on 2026-12-18.
