"""Unit + instrumentation tests for ShelfWatch (no network to Sentry or Ollama required)."""
from __future__ import annotations

import gzip
import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from shelfwatch import data, tracing  # noqa: E402
from shelfwatch.agent import run_agent  # noqa: E402
from shelfwatch.eval import EVAL_SET, grade, parse_json_answer  # noqa: E402
from shelfwatch.llm import ChatResult  # noqa: E402
from shelfwatch.tools import ToolArgumentError, execute_tool, tool_definitions  # noqa: E402


class FakeClient:
    """Scripted client so the agent loop can be tested without Ollama."""
    model = "fake-model"

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def chat(self, messages, tools=None):
        self.calls += 1
        step = self.script[min(self.calls - 1, len(self.script) - 1)]
        return ChatResult(
            content=step.get("content", ""),
            tool_calls=step.get("tool_calls", []),
            input_tokens=step.get("in", 10),
            output_tokens=step.get("out", 5),
            latency_s=0.01,
            finish_reason="stop",
            response_id=f"fake-{self.calls}",
        )


class DataTests(unittest.TestCase):
    def test_expected_risks(self):
        risks = data.expected_risks()
        self.assertEqual(len(risks), 6)
        self.assertEqual(
            [(r["store"], r["sku"]) for r in risks],
            [("east", "paper_cups"), ("east", "vanilla_syrup"), ("north", "oat_milk"),
             ("north", "paper_cups"), ("south", "espresso_beans"), ("south", "vanilla_syrup")],
        )
        self.assertEqual(data.expected_risks("north"), [
            {"store": "north", "sku": "oat_milk", "days_until_stockout": 3, "lead_time_days": 4},
            {"store": "north", "sku": "paper_cups", "days_until_stockout": 2, "lead_time_days": 3},
        ])
        south_oat = data.risk_row("south", "oat_milk")
        self.assertEqual((south_oat["days_until_stockout"], south_oat["lead_time_days"], south_oat["at_risk"]), (8, 4, False))


class ToolTests(unittest.TestCase):
    def test_v1_schema_handler_mismatch(self):
        with self.assertRaises(ToolArgumentError) as ctx:
            execute_tool("get_sales_history", {"store": "north", "sku_id": "oat_milk"}, "v1")
        self.assertIn("sku_id", str(ctx.exception))
        ok = execute_tool("get_sales_history", {"store": "north", "sku": "oat_milk"}, "v1")
        self.assertEqual(ok["avg_daily_sales"], 6.0)

    def test_v2_accepts_sku_and_alias(self):
        a = execute_tool("get_sales_history", {"store": "north", "sku": "oat_milk"}, "v2")
        b = execute_tool("get_sales_history", {"store": "north", "sku_id": "oat_milk"}, "v2")
        self.assertEqual(a["avg_daily_sales"], b["avg_daily_sales"])

    def test_validation_errors(self):
        for args in [{"store": "west", "sku": "oat_milk"}, {"store": "north", "sku": "tea"}, {"store": "north", "sku": "oat_milk", "days": 30}]:
            with self.assertRaises(ToolArgumentError):
                execute_tool("get_sales_history", args, "v2")
        with self.assertRaises(ToolArgumentError):
            execute_tool("get_reorder_snapshot", {}, "v1")
        with self.assertRaises(ToolArgumentError):
            execute_tool("unknown_tool", {}, "v2")

    def test_snapshot(self):
        snap = execute_tool("get_reorder_snapshot", {}, "v2")
        self.assertEqual(len(snap["rows"]), 12)
        self.assertEqual(len(snap["at_risk"]), 6)
        self.assertTrue(all(r["at_risk"] for r in snap["at_risk"]))
        self.assertEqual(snap["days"], 7)

    def test_tool_definitions_differ(self):
        v1 = {t["function"]["name"]: t["function"] for t in tool_definitions("v1")}
        v2 = {t["function"]["name"]: t["function"] for t in tool_definitions("v2")}
        self.assertIn("sku_id", v1["get_sales_history"]["parameters"]["properties"])
        self.assertIn("sku", v2["get_sales_history"]["parameters"]["properties"])
        self.assertIn("get_reorder_snapshot", v2)
        self.assertNotIn("get_reorder_snapshot", v1)


class GradingTests(unittest.TestCase):
    def test_parse_and_grade(self):
        ans = '```json\n[{"store":"north","sku":"paper_cups","days_until_stockout":2,"lead_time_days":3}, {"store":"north","sku":"oat_milk","days_until_stockout":3,"lead_time_days":4}]\n```'
        g = grade("risk_list", ans, data.expected_risks("north"))
        self.assertTrue(g["correct"], g)
        g2 = grade("risk_list", '[{"store":"north","sku":"oat_milk","days_until_stockout":3,"lead_time_days":4}]', data.expected_risks("north"))
        self.assertFalse(g2["correct"])
        g3 = grade("risk_single", '{"store":"south","sku":"oat_milk","at_risk":false,"days_until_stockout":8,"lead_time_days":4}', EVAL_SET[2]["expected"])
        self.assertTrue(g3["correct"])
        with self.assertRaises(ValueError):
            parse_json_answer("no json here")

    def test_eval_set_matches_data(self):
        self.assertEqual(EVAL_SET[0]["expected"], data.expected_risks())
        self.assertEqual(EVAL_SET[1]["expected"], data.expected_risks("north"))


class AgentLoopTests(unittest.TestCase):
    def test_v2_happy_path_and_error_span(self):
        # first turn: model requests snapshot; second turn: model answers
        fake = FakeClient([
            {"tool_calls": [{"id": "c1", "name": "get_reorder_snapshot", "arguments": {}}], "in": 120, "out": 12},
            {"content": json.dumps(data.expected_risks("north"), ensure_ascii=False), "in": 300, "out": 40},
        ])
        out = run_agent("north risk?", version="v2", client=fake, conversation_id="conv_test_unit")
        self.assertEqual(out["steps"], 2)
        self.assertEqual(out["metrics"]["model_calls"], 2)
        self.assertEqual(out["metrics"]["tool_calls"], 1)
        self.assertEqual(out["metrics"]["tool_errors"], 0)
        self.assertEqual(out["metrics"]["total_tokens"], 120 + 12 + 300 + 40)
        self.assertTrue(grade("risk_list", out["answer"], data.expected_risks("north"))["correct"])

    def test_v1_error_is_counted(self):
        fake = FakeClient([
            {"tool_calls": [{"id": "c1", "name": "get_sales_history", "arguments": {"store": "north", "sku_id": "oat_milk"}}]},
            {"content": "[]"},
        ])
        out = run_agent("q", version="v1", client=fake, conversation_id="conv_test_unit2")
        self.assertEqual(out["metrics"]["tool_calls"], 1)
        self.assertEqual(out["metrics"]["tool_errors"], 1)
        self.assertFalse(out["tool_log"][0]["ok"])


class _CaptureHandler(BaseHTTPRequestHandler):
    captured: list = []

    def do_POST(self):
        n = int(self.headers.get("content-length", 0))
        body = self.rfile.read(n)
        if self.headers.get("content-encoding") == "gzip":
            body = gzip.decompress(body)
        type(self).captured.append((self.path, body.decode("utf-8", "replace")))
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *args):
        pass


class SentryInstrumentationTests(unittest.TestCase):
    def test_spans_are_emitted_with_gen_ai_attributes(self):
        # Real sentry-sdk 3.1 sending to a local HTTP capture endpoint (no Sentry account needed).
        srv = HTTPServer(("127.0.0.1", 0), _CaptureHandler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        _CaptureHandler.captured = []
        try:
            ok = tracing.init_sentry(dsn=f"http://publickey@127.0.0.1:{port}/1", environment="test")
            self.assertTrue(ok)
            fake = FakeClient([
                {"tool_calls": [{"id": "c1", "name": "get_sales_history", "arguments": {"store": "north", "sku_id": "oat_milk"}}], "in": 111, "out": 22},
                {"tool_calls": [{"id": "c2", "name": "get_sales_history", "arguments": {"store": "north", "sku": "oat_milk"}}], "in": 222, "out": 33},
                {"content": "[]", "in": 333, "out": 44},
            ])
            out = run_agent("test?", version="v1", client=fake, conversation_id="conv_capture_test", agent_name="ShelfWatch")
            tracing.flush(timeout=10)
        finally:
            srv.shutdown()
            srv.server_close()
        spans = []
        for path, body in _CaptureHandler.captured:
            self.assertIn("/api/1/envelope/", path)
            lines = body.splitlines()
            for line in lines:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("type") == "span" or obj.get("item_count") is not None and isinstance(obj.get("type"), str) and False:
                    continue
                if "items" in obj and isinstance(obj["items"], list):
                    spans.extend(obj["items"])
        self.assertGreaterEqual(len(spans), 6, f"expected spans, got {len(spans)}")
        ops = [s["attributes"].get("gen_ai.operation.name", {}).get("value") for s in spans]
        self.assertIn("invoke_agent", ops)
        self.assertIn("chat", ops)
        self.assertIn("execute_tool", ops)
        roots = [s for s in spans if s["attributes"].get("gen_ai.operation.name", {}).get("value") == "invoke_agent"]
        self.assertEqual(len(roots), 1)
        self.assertTrue(roots[0].get("is_segment"))
        chats = [s for s in spans if s["attributes"].get("gen_ai.operation.name", {}).get("value") == "chat"]
        self.assertEqual(len(chats), 3)
        self.assertTrue(all(s["attributes"].get("gen_ai.request.model", {}).get("value") == "fake-model" for s in chats))
        self.assertEqual(sum(s["attributes"].get("gen_ai.usage.input_tokens", {}).get("value", 0) for s in chats), 111 + 222 + 333)
        self.assertTrue(all(s["attributes"].get("gen_ai.conversation.id", {}).get("value") == "conv_capture_test" for s in spans))
        tools = [s for s in spans if s["attributes"].get("gen_ai.operation.name", {}).get("value") == "execute_tool"]
        self.assertEqual(len(tools), 2)
        self.assertEqual(sorted(s.get("status") for s in tools), ["error", "ok"])
        self.assertEqual(sum(1 for t in out["tool_log"] if not t["ok"]), 1)
        # every span is connected to the same trace
        self.assertEqual(len({s["trace_id"] for s in spans}), 1)

    def test_each_agent_run_starts_a_new_trace(self):
        srv = HTTPServer(("127.0.0.1", 0), _CaptureHandler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        _CaptureHandler.captured = []
        try:
            tracing.init_sentry(dsn=f"http://publickey@127.0.0.1:{port}/1", environment="test")
            run_agent("first?", version="v2", client=FakeClient([{"content": "[]"}]), conversation_id="conv_a")
            run_agent("second?", version="v2", client=FakeClient([{"content": "[]"}]), conversation_id="conv_b")
            tracing.flush(timeout=10)
        finally:
            srv.shutdown()
            srv.server_close()
        spans = []
        for _path, body in _CaptureHandler.captured:
            for line in body.splitlines():
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "items" in obj and isinstance(obj["items"], list):
                    spans.extend(obj["items"])
        roots = [s for s in spans if s["attributes"].get("gen_ai.operation.name", {}).get("value") == "invoke_agent"]
        self.assertEqual(len(roots), 2)
        self.assertEqual(len({s["trace_id"] for s in roots}), 2)
        self.assertEqual({s["attributes"].get("gen_ai.conversation.id", {}).get("value") for s in roots}, {"conv_a", "conv_b"})


if __name__ == "__main__":
    unittest.main()
