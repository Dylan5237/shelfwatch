---
title: "51 Tool Calls for 3 Questions: Tracing a Local 4B Agent with Sentry"
published: false
tags: devchallenge, sentrychallenge
---

*This is a submission for the [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02).*

## What I Built

**ShelfWatch** is a small stock-clerk AI agent for a fictional three-store coffee roastery. You ask it something like *"Which store-SKU pairs will stock out before their supplier's lead time arrives?"* and it has to return JSON based on 12 synthetic store-SKU rows.

I kept the stack minimal and local:

- **Model:** `qwen3:4b-q4_K_M`, an open-weight 4B model running in Ollama. No hosted model API, no API key, and **$0.00 actual API cost**.
- **Harness:** a ~200-line Python loop using the stdlib HTTP client to talk to Ollama (no LangChain or OpenAI SDK).
- **Data:** synthetic stores (`east`, `north`, `south`), SKUs (`espresso_beans`, `oat_milk`, `paper_cups`, `vanilla_syrup`), on-hand counts, 7 days of sales, and supplier lead times. Stockout risk is `floor(on_hand / avg_daily_sales) < lead_time_days`.
- **Evaluation:** three questions (all pairs, one store, one SKU), graded by exact JSON match against `data.expected_risks()`.

I wanted to see what happens in Sentry when a small local model runs inside a plain tool loop with a couple of subtle bugs in the setup.

## Demo

Watch the 52-second demo: [demo/shelfwatch-demo.mp4](https://github.com/Dylan5237/shelfwatch/blob/main/demo/shelfwatch-demo.mp4) — a real local run (one v1 question, then the full v2 suite) with the new traces sent to a separate Sentry project, `shelfwatch-demo`.

Run it locally (only Ollama is required):

```bash
PYTHONPATH=src .venv/Scripts/python -X utf8 -m shelfwatch.eval --version v2 --out results/eval_v2.json
```

No login or test credentials are needed to read the code or watch the demo. To run it yourself, you need Ollama with `qwen3:4b-q4_K_M` pulled.

## Code

Code is public on GitHub (MIT): [github.com/Dylan5237/shelfwatch](https://github.com/Dylan5237/shelfwatch)

Main files:

- `src/shelfwatch/tracing.py` — manual Sentry Agent Tracing instrumentation
- `src/shelfwatch/agent.py` — v1 baseline and v2 snapshot-first loops
- `src/shelfwatch/tools.py` — tool definitions and handlers (where the v1 mismatch lived)
- `src/shelfwatch/eval.py` — three-question suite and grader
- `results/comparison.md` — raw numbers from the runs

## How I Traced My Agent with Sentry

I used **`sentry-sdk` 3.1.0** with manual instrumentation, following the official Python manual-instrumentation guide.

```python
import sentry_sdk

sentry_sdk.init(
    dsn=os.environ["SENTRY_DSN"],
    traces_sample_rate=1.0,
    release="shelfwatch@0.1.0",
    data_collection={"gen_ai": {"inputs": True, "outputs": True}},
)
```

Each of the three evaluation questions runs as its own conversation and trace:

| Span | `sentry.op` / `gen_ai.operation.name` | Attributes set |
|---|---|---|
| Root: `invoke_agent ShelfWatch` | `gen_ai.invoke_agent` | `gen_ai.agent.name`, `gen_ai.input.messages`, `gen_ai.output.messages` |
| Model call: `chat <model>` | `gen_ai.chat` | `gen_ai.provider.name=ollama`, `gen_ai.request.model`, `gen_ai.input.messages`, `gen_ai.output.messages`, `gen_ai.response.id`, `gen_ai.response.finish_reasons`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.tool.definitions` |
| Tool call: `execute_tool <name>` | `gen_ai.execute_tool` | `gen_ai.tool.name`, `gen_ai.tool.description`, `gen_ai.tool.call.arguments`, `gen_ai.tool.call.result`; failed calls set `status=error`, `error.type`, `sentry.status.message` |

Messages use Sentry's `{role, parts}` format, with `tool_call` and `tool_call_response` parts linked by the model's call id, and the system prompt stored in `gen_ai.system_instructions`. Before any model call, each question sets `sentry_sdk.ai.set_conversation_id("conv_<version>_<question>")` so model and tool spans share `gen_ai.conversation.id`. Each run also calls `sentry_sdk.new_trace()` so the three questions don't get collapsed into a single trace.

Token counts come directly from Ollama's response (`prompt_eval_count` for input tokens, `eval_count` for output tokens) with no estimation.

**Verification:** `tests/test_shelfwatch.py::SentryInstrumentationTests` (12/12 tests passing) points the SDK at a local HTTP capture endpoint and checks that a real `sentry-sdk` run emits one `gen_ai.invoke_agent` root span (`is_segment: true`), three `gen_ai.chat` spans, and two `gen_ai.execute_tool` spans (one `ok`, one `error`), all under one trace id and one conversation id. A second test checks that two consecutive runs produce different trace ids. The actual evaluation runs below were sent to a real Sentry Developer-plan project (`shelfwatch-agent`).

## What the Traces Showed

### 1. How the agent performs

Local runs from 2026-12-18, three questions each, same synthetic data and grader, sent to Sentry (`results/comparison.md`):

| Metric (3 questions) | v1 baseline | v2 snapshot-first | Change |
|---|---:|---:|---:|
| Correct answers | 0/3 | **3/3** | +3 |
| Model calls | 17 | **6** | −64.7% |
| Tool calls | 51 | **3** | −94.1% |
| Failed tool calls | 17 | **0** | −17 |
| Input tokens | 40,436 | **7,489** | −81.5% |
| Output tokens | 2,105 | **353** | −83.2% |
| Total tokens | 42,541 | **7,842** | −81.6% |
| End-to-end latency | 35.40 s | **6.42 s** | −81.9% |

Per question, v1 took 3.43–24.48 s and 7,580–22,407 input tokens. v2 took 1.52–3.16 s and ~2,500 input tokens, almost all of it the fixed system prompt, tool definitions, and the 12-row snapshot.

**Cost.** Hosted-API spend is $0.00 since the model runs locally. For rough scale, at a hypothetical rate of $0.10 / 1M input and $0.40 / 1M output tokens, the three-question suite would work out to about $0.00489 on v1 and $0.00089 on v2.

### 2. What went wrong

**Bug A — parameter name mismatch.** The `get_sales_history` schema advertised `sku_id`, while the Python handler expected `sku`. The model sent `sku_id`, validation raised `ToolArgumentError`, and the error went back to the model as a tool result. Across the three v1 questions this happened **17 times** (12 failures on the first full-sweep question alone). Every failure burned an extra model turn and tokens just to pass the error back and retry.

**Bug B — chatty fan-out.** The v1 system prompt told the model to check every store and every SKU without reusing results. With three stores and four SKUs, question 1 triggered **32 tool calls across 6 model turns**: `list_stores`, three `get_inventory` calls, twelve `get_sales_history` calls, and twelve `get_supplier_lead_time` calls. Each turn re-sent the entire prior history, including verbose tool JSON (daily sales rows with per-day revenue, promo flags, and channel splits), pushing input tokens to 22,407 for a single question.

**Symptom C — output drift.** By the end of that long, noisy context, the 4B model ignored the requested output shape and hallucinated values (`"on_hand": 120`, wrong `at_risk` flags). All three v1 answers graded **incorrect**.

In the traces, Bug A shows up as a block of red error tool spans right before the retries, Bug B shows up as a staircase of model spans with rising input tokens on each turn, and Symptom C is right there in `gen_ai.output.messages` on the final chat span.

### 3. How I fixed it

1. **Align the schema and handler.** `get_sales_history` now advertises `sku`, and the handler accepts `sku_id` as a compatibility alias (covered by a test). Failed tool calls dropped from 17 to 0.
2. **Replace the fan-out with a batch tool.** I added a read-only `get_reorder_snapshot()` tool with no arguments. It returns the 12 compact rows (`store`, `sku`, `on_hand`, `avg_daily_sales`, `days_until_stockout`, `lead_time_days`, `at_risk`) plus a pre-filtered `at_risk` list. Doing the math deterministically server-side means the model copies fields instead of doing arithmetic over a long history.
3. **Require the snapshot up front.** The v2 prompt tells the model to call `get_reorder_snapshot` first and use the `at_risk` flag as returned. Earlier in development, the 4B model occasionally tried to answer straight from chat without calling any tool, so forcing one cheap snapshot call up front closed that loophole.

After those changes, each question takes two model calls and one tool call: **3/3 correct**, 7,842 total tokens, and 6.42 s across all three questions.

## Traces and Screenshots

All screenshots below were taken from `shelfwatch-agent` (24H window, all releases) right after the v1 and v2 runs.

**1. AI Agents dashboards.** AI Agents Overview shows 6 agent runs, 23 LLM calls, 50,383 tokens used, and 54 tool calls — matching the sum of v1 and v2 (42,541 + 7,842 = 50,383; 17 + 6 = 23 model calls; 51 + 3 = 54 tools).

![Sentry AI Agents Overview dashboard showing 6 agent runs, 23 LLM calls, 50,383 tokens and 54 tool calls](screenshots/01-ai-agents-overview.png)

AI Agents Model Details splits those 50,383 tokens into 47,925 input and 2,458 output tokens for `qwen3:4b-q4_K_M` (23 requests, 0 errors). AI Agents Tool Details shows 54 tool calls and 17 tool errors, all on `get_sales_history` (33 requests, 17 errors).

![Sentry AI Agents Model Details dashboard](screenshots/06-ai-agents-models.png)

![Sentry AI Agents Tool Details dashboard showing 54 tool calls and 17 errors on get_sales_history](screenshots/07-ai-agents-tools.png)

**2. The v1 trace for `conv_v1_q1_all`** (trace `742b9cf068f046cd9fbefb1717a6c8ac`) has 45 spans and runs 24.48 s: one `invoke_agent` root, 6 `chat` spans, their HTTP client spans, and 32 `execute_tool` spans. Most of the waterfall is that six-turn staircase of model calls:

![Sentry trace waterfall for conv_v1_q1_all with 45 spans and a 24.48 second root duration](screenshots/02-v1-trace-waterfall.png)

In **Agent Activity**, the first batch of `get_sales_history` calls shows up as red error rows passing `sku_id`, followed by successful calls passing `sku`.

![Sentry Agent Activity timeline for conv_v1_q1_all showing red failed get_sales_history calls with sku_id argument](screenshots/02b-v1-agent-activity.png)

Opening one of the failed spans shows `span.status=error`, `error.type=ToolArgumentError`, and the `span.status.message` returned to the model before it retried (`gen_ai.conversation.id=conv_v1_q1_all` is visible in the same panel):

![Sentry span detail for failed execute_tool get_sales_history showing ToolArgumentError](screenshots/03-tool-error-detail.png)

**3. The v2 trace for `conv_v2_q1_all`** (trace `1dc7153eab15499bb526fff411588055`) drops to 6 spans and 3.15 s: one `invoke_agent` root, two `chat` spans, and a single `execute_tool get_reorder_snapshot` call in between.

![Sentry trace waterfall for conv_v2_q1_all with 6 spans and one get_reorder_snapshot tool call](screenshots/04-v2-trace-waterfall.png)

**4. Conversations.** Sentry's **Agents → Conversations** view lists all six runs by `gen_ai.conversation.id`: the three v1 runs show 12, 4, and 1 errors, and the three v2 runs show 0 errors with the single `get_reorder_snapshot` call. One display quirk: the Conversations Timespan column doesn't match the trace root duration (it shows 13.00 s for `conv_v1_q1_all`, while the trace above is 24.48 s); the trace waterfall is the source for the latency numbers in this post.

![Sentry Agents Conversations list showing six conversations with errors 12, 4, 1, 0, 0, 0](screenshots/05-conversations.png)

## Bonus

- **Broken tool calls:** 17 failed `execute_tool get_sales_history` spans across v1, all `ToolArgumentError` from the `sku_id` vs. `sku` mismatch, down to 0 after aligning the schema and handler.
- **Wasted tokens:** 42,541 → 7,842 total tokens (−81.6%) by swapping the per-store/per-SKU fan-out for one compact snapshot. Input tokens dropped 81.5% once each turn stopped re-sending verbose daily-sales JSON.
- **Conversations:** each question sets its own `gen_ai.conversation.id` (`conv_v1_q1_all`, `conv_v2_q1_all`, …), so every multi-turn loop and retry sequence is replayable as one conversation in Sentry (all six appear above with errors 12, 4, 1, 0, 0, 0).

## Limitations

- This is a small debugging setup with three synthetic questions and exact-match grading, and the 4B model is sensitive to prompt wording. v2's accuracy relies on the snapshot pre-computing `at_risk`.
- Local latency depends on hardware, model load, and quantization; wall-clock seconds will vary on another machine, while call counts and token totals stay deterministic for these prompts.
- Screenshots were captured from `shelfwatch-agent` on 2026-12-18 and match the local run totals (50,383 = 42,541 + 7,842 tokens). Because the model runs locally at $0.00 API cost, Sentry's "Estimated Cost" and "Cost" fields are empty, and the 24H dashboard charts look sparse because all runs finished within about a minute.

## AI disclosure

I used AI-assisted tooling (Claude Code) to help write the code, run the tests, and draft this post; Gemini also gave copyediting feedback on the draft. All numbers come from the committed evaluation runs (`results/eval_v1.json`, `results/eval_v2.json`), and I reviewed the code and results before publishing.
