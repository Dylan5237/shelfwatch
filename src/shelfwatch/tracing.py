"""Manual Sentry Agent Tracing instrumentation (sentry-sdk 3.x, gen_ai spans).

Attribute names follow docs.sentry.io/platforms/python/agent-tracing/manual-instrumentation/.
If no SENTRY_DSN is configured, sentry_sdk is not initialized and all spans are no-ops.
"""
from __future__ import annotations

import json
import os
from contextlib import contextmanager

import sentry_sdk
import sentry_sdk.ai

RELEASE = "shelfwatch@0.1.0"
AGENT_NAME = "ShelfWatch"


def init_sentry(dsn: str | None = None, environment: str | None = None) -> bool:
    dsn = dsn or os.getenv("SENTRY_DSN", "").strip()
    if not dsn:
        return False
    sentry_sdk.init(
        dsn=dsn,
        traces_sample_rate=1.0,
        environment=environment or os.getenv("SENTRY_ENVIRONMENT", "local"),
        release=RELEASE,
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
    )
    return True


def set_conversation(conversation_id: str) -> None:
    try:
        sentry_sdk.ai.set_conversation_id(conversation_id)
    except Exception:
        pass


def _text(content: str) -> dict:
    return {"type": "text", "content": content}


def to_sentry_messages(messages: list[dict]) -> list[dict]:
    """Convert internal messages to Sentry {role, parts} format (system excluded)."""
    out = []
    for m in messages:
        role = m["role"]
        if role == "system":
            continue
        if role == "user":
            out.append({"role": "user", "parts": [_text(m.get("content") or "")]})
        elif role == "assistant":
            parts = []
            if m.get("content"):
                parts.append(_text(m["content"]))
            for tc in m.get("tool_calls") or []:
                parts.append({"type": "tool_call", "id": tc["id"], "name": tc["name"], "arguments": tc["arguments"]})
            out.append({"role": "assistant", "parts": parts or [_text("")]})
        elif role == "tool":
            out.append({
                "role": "tool",
                "parts": [{
                    "type": "tool_call_response",
                    "id": m.get("tool_call_id", ""),
                    "name": m.get("tool_name", ""),
                    "content": m.get("content", ""),
                }],
            })
    return out


def output_message(content: str, tool_calls: list[dict] | None) -> dict:
    parts = []
    if content:
        parts.append(_text(content))
    for tc in tool_calls or []:
        parts.append({"type": "tool_call", "id": tc["id"], "name": tc["name"], "arguments": tc["arguments"]})
    return {"role": "assistant", "parts": parts or [_text("")]}


@contextmanager
def agent_span(agent_name: str, question: str, conversation_id: str):
    try:
        sentry_sdk.new_trace()
    except Exception:
        pass
    set_conversation(conversation_id)
    attrs = {
        "sentry.op": "gen_ai.invoke_agent",
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": agent_name,
        "gen_ai.input.messages": json.dumps([{"role": "user", "parts": [_text(question)]}], ensure_ascii=False),
    }
    with sentry_sdk.start_span(name=f"invoke_agent {agent_name}", attributes=attrs) as span:
        yield span


def finish_agent_span(span, final_text: str) -> None:
    try:
        span.set_attribute("gen_ai.output.messages", json.dumps([output_message(final_text, None)], ensure_ascii=False))
    except Exception:
        pass


@contextmanager
def chat_span(agent_name: str, model: str, provider: str, messages: list[dict], tools: list[dict] | None):
    system = "\n\n".join(m.get("content") or "" for m in messages if m["role"] == "system")
    attrs = {
        "sentry.op": "gen_ai.chat",
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": provider,
        "gen_ai.request.model": model,
        "gen_ai.agent.name": agent_name,
        "gen_ai.input.messages": json.dumps(to_sentry_messages(messages), ensure_ascii=False),
    }
    if system:
        attrs["gen_ai.system_instructions"] = system
    if tools:
        attrs["gen_ai.tool.definitions"] = json.dumps(
            [{"name": t["function"]["name"], "description": t["function"]["description"]} for t in tools],
            ensure_ascii=False,
        )
    with sentry_sdk.start_span(name=f"chat {model}", attributes=attrs) as span:
        yield span


def finish_chat_span(span, result, model: str, provider: str) -> None:
    try:
        span.set_attribute("gen_ai.response.model", model)
        span.set_attribute("gen_ai.response.id", result.response_id)
        span.set_attribute("gen_ai.response.finish_reasons", json.dumps([result.finish_reason or "stop"]))
        span.set_attribute("gen_ai.output.messages", json.dumps([output_message(result.content, result.tool_calls)], ensure_ascii=False))
        span.set_attribute("gen_ai.usage.input_tokens", int(result.input_tokens))
        span.set_attribute("gen_ai.usage.output_tokens", int(result.output_tokens))
    except Exception:
        pass


@contextmanager
def tool_span(agent_name: str, tool_name: str, description: str, arguments: dict):
    attrs = {
        "sentry.op": "gen_ai.execute_tool",
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.agent.name": agent_name,
        "gen_ai.tool.name": tool_name,
        "gen_ai.tool.description": description,
        "gen_ai.tool.call.arguments": json.dumps(arguments, ensure_ascii=False),
    }
    with sentry_sdk.start_span(name=f"execute_tool {tool_name}", attributes=attrs) as span:
        yield span


def finish_tool_span(span, result) -> None:
    try:
        text = json.dumps(result, ensure_ascii=False)
        span.set_attribute("gen_ai.tool.call.result", text[:12000])
    except Exception:
        pass


def fail_tool_span(span, exc: Exception) -> None:
    try:
        span.status = "error"
        span.set_attribute("error.type", type(exc).__name__)
        span.set_attribute("sentry.status.message", f"{type(exc).__name__}: {str(exc)[:400]}")
    except Exception:
        pass


def flush(timeout: float = 10.0) -> None:
    try:
        sentry_sdk.flush(timeout=timeout)
    except Exception:
        pass
