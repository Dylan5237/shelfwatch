"""Tiny stdlib HTTP client for a local Ollama chat model (no API key, no cost)."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

DEFAULT_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3:4b-q4_K_M"


@dataclass
class ChatResult:
    content: str
    tool_calls: list[dict] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    finish_reason: str = ""
    response_id: str = ""
    raw: dict = field(default_factory=dict)


def to_ollama_messages(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        role = m["role"]
        if role == "assistant" and m.get("tool_calls"):
            out.append({
                "role": "assistant",
                "content": m.get("content") or "",
                "tool_calls": [
                    {"function": {"name": tc["name"], "arguments": tc["arguments"]}}
                    for tc in m["tool_calls"]
                ],
            })
        elif role == "tool":
            out.append({"role": "tool", "tool_name": m.get("tool_name") or m.get("name", ""), "content": m["content"]})
        else:
            out.append({"role": role, "content": m.get("content") or ""})
    return out


class OllamaClient:
    def __init__(self, model: str = DEFAULT_MODEL, base_url: str = DEFAULT_BASE_URL, timeout: int = 180,
                 num_ctx: int = 8192, temperature: float = 0.0, seed: int = 42):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.seed = seed
        self.total_calls = 0

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResult:
        payload = {
            "model": self.model,
            "messages": to_ollama_messages(messages),
            "stream": False,
            "think": False,
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx, "seed": self.seed},
        }
        if tools:
            payload["tools"] = tools
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Ollama request failed ({self.base_url}, model {self.model}): {exc}") from exc
        latency = time.perf_counter() - t0
        self.total_calls += 1
        msg = raw.get("message") or {}
        tool_calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError:
                    args = {"_raw": args}
            tool_calls.append({
                "id": tc.get("id") or f"call_{self.total_calls}_{i}",
                "name": fn.get("name") or "unknown",
                "arguments": args,
            })
        return ChatResult(
            content=(msg.get("content") or "").strip(),
            tool_calls=tool_calls,
            input_tokens=int(raw.get("prompt_eval_count") or 0),
            output_tokens=int(raw.get("eval_count") or 0),
            latency_s=round(latency, 3),
            finish_reason=raw.get("done_reason") or "",
            response_id=raw.get("id") or f"ollama-{self.total_calls}",
            raw=raw,
        )
