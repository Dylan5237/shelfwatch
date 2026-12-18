"""ShelfWatch agent loops: v1 (chatty baseline) and v2 (snapshot-first)."""
from __future__ import annotations

import json
import time
import uuid
from collections import Counter

from . import tracing
from .llm import OllamaClient, DEFAULT_MODEL
from .tools import ToolArgumentError, execute_tool, tool_definitions

RULE = (
    "Risk rule (use it exactly): days_until_stockout = floor(on_hand / avg_daily_sales); "
    "a store-SKU pair is at risk when days_until_stockout < lead_time_days."
)

SYSTEM_V1 = f"""You are ShelfWatch, a stock clerk agent for a fictional coffee roastery (synthetic data only).
{RULE}
Data-gathering procedure (follow it strictly):
1. Call list_stores once to get the store ids.
2. For EACH of the three stores (east, north, south), call get_inventory(store) to get its SKUs and on_hand units.
3. For EACH SKU at EACH store, call get_sales_history for that store and SKU, and get_supplier_lead_time for that SKU.
   Fetch fresh values for every store and SKU; do not reuse results from another store. You may issue several tool calls in one turn.
4. Do not answer until you have data for all three stores and all 12 store-SKU pairs.
5. Then reply with ONLY the final JSON the user asks for: a valid JSON array starting with [ and ending with ]. No markdown fences, no prose."""

SYSTEM_V2 = f"""You are ShelfWatch, a stock clerk agent for a fictional coffee roastery (synthetic data only).
{RULE}
Efficient procedure:
0. You have NO data until you call the tool. Your very first response MUST be a tool call to get_reorder_snapshot with {{}}. Never guess or invent numbers.
1. get_reorder_snapshot takes no arguments. It returns rows for every store and SKU, and a pre-filtered at_risk list (exactly the rows where at_risk is true).
2. Answer using the snapshot only. For "which pairs or SKUs are at risk" questions, return entries from the at_risk list (filter by store if the question names one). For a question about one specific pair, find its row in rows and copy at_risk, days_until_stockout and lead_time_days exactly. Never recompute at_risk yourself.
3. Reply with ONLY the JSON the user asks for. No markdown fences, no prose."""

VERSIONS = {
    "v1": {"system": SYSTEM_V1, "tools": "v1", "max_steps": 60, "label": "v1 baseline (sequential fan-out)"},
    "v2": {"system": SYSTEM_V2, "tools": "v2", "max_steps": 8, "label": "v2 snapshot-first"},
}


def run_agent(question: str, version: str = "v1", client: OllamaClient | None = None,
              conversation_id: str | None = None, agent_name: str = tracing.AGENT_NAME,
              model: str | None = None) -> dict:
    if version not in VERSIONS:
        raise ValueError(f"unknown version {version!r}")
    cfg = VERSIONS[version]
    client = client or OllamaClient(model=model or DEFAULT_MODEL)
    model_name = model or client.model
    conv_id = conversation_id or f"conv_{version}_{uuid.uuid4().hex[:8]}"
    tools = tool_definitions(cfg["tools"])
    tool_desc = {t["function"]["name"]: t["function"]["description"] for t in tools}

    messages: list[dict] = [
        {"role": "system", "content": cfg["system"]},
        {"role": "user", "content": question},
    ]
    tool_log: list[dict] = []
    metrics = {
        "model_calls": 0,
        "tool_calls": 0,
        "tool_errors": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "model_latency_s": 0.0,
    }
    steps = 0
    final_text = ""
    trace_id = None
    t0 = time.perf_counter()

    with tracing.agent_span(agent_name, question, conv_id) as root:
        trace_id = getattr(root, "trace_id", None)
        for step in range(1, cfg["max_steps"] + 1):
            steps = step
            with tracing.chat_span(agent_name, model_name, "ollama", messages, tools) as cspan:
                try:
                    result = client.chat(messages, tools)
                except Exception as exc:
                    try:
                        cspan.status = "error"
                        cspan.set_attribute("error.type", type(exc).__name__)
                    except Exception:
                        pass
                    raise
                tracing.finish_chat_span(cspan, result, model_name, "ollama")
            metrics["model_calls"] += 1
            metrics["input_tokens"] += int(result.input_tokens)
            metrics["output_tokens"] += int(result.output_tokens)
            metrics["model_latency_s"] = round(metrics["model_latency_s"] + result.latency_s, 3)

            if result.tool_calls:
                messages.append({"role": "assistant", "content": result.content or "", "tool_calls": result.tool_calls})
                for tc in result.tool_calls:
                    args = tc["arguments"] if isinstance(tc["arguments"], dict) else {"_raw": tc["arguments"]}
                    err = None
                    with tracing.tool_span(agent_name, tc["name"], tool_desc.get(tc["name"], ""), args) as tspan:
                        try:
                            out = execute_tool(tc["name"], args, cfg["tools"])
                            tracing.finish_tool_span(tspan, out)
                            content = json.dumps(out, ensure_ascii=False)
                        except ToolArgumentError as exc:
                            tracing.fail_tool_span(tspan, exc)
                            err = str(exc)
                            content = json.dumps({"error": err}, ensure_ascii=False)
                    metrics["tool_calls"] += 1
                    if err:
                        metrics["tool_errors"] += 1
                    tool_log.append({"step": step, "name": tc["name"], "arguments": args, "ok": not err, "error": err})
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "tool_name": tc["name"], "content": content})
                continue

            final_text = (result.content or "").strip()
            break
        tracing.finish_agent_span(root, final_text)

    elapsed = round(time.perf_counter() - t0, 3)
    sigs = Counter(json.dumps([t["name"], t["arguments"]], sort_keys=True, ensure_ascii=False) for t in tool_log)
    metrics["duplicate_tool_calls"] = sum(c - 1 for c in sigs.values() if c > 1)
    metrics["total_tokens"] = metrics["input_tokens"] + metrics["output_tokens"]
    return {
        "version": version,
        "label": cfg["label"],
        "model": model_name,
        "conversation_id": conv_id,
        "question": question,
        "answer": final_text,
        "steps": steps,
        "elapsed_s": elapsed,
        "metrics": metrics,
        "tool_breakdown": dict(Counter(t["name"] for t in tool_log)),
        "tool_log": tool_log,
        "trace_id": str(trace_id) if trace_id is not None else None,
    }
