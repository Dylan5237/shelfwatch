"""Run the synthetic evaluation suite against a real local model and grade answers."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path

from . import data, tracing
from .agent import VERSIONS, run_agent
from .llm import DEFAULT_MODEL, OllamaClient

EVAL_SET = [
    {
        "id": "q1_all",
        "kind": "risk_list",
        "question": (
            "Which store-SKU pairs will stock out before their supplier's lead time arrives? "
            "Return a JSON array of objects {store, sku, days_until_stockout, lead_time_days} "
            "sorted by store then sku. Output JSON only."
        ),
        "expected": data.expected_risks(),
    },
    {
        "id": "q2_north",
        "kind": "risk_list",
        "question": (
            "At the north store only, which SKUs are at risk of stocking out before their supplier lead time arrives? "
            "Return a JSON array of objects {store, sku, days_until_stockout, lead_time_days} sorted by sku. Output JSON only."
        ),
        "expected": data.expected_risks("north"),
    },
    {
        "id": "q3_south_oat",
        "kind": "risk_single",
        "question": (
            "Is oat_milk at risk at the south store? Return one JSON object "
            "{store, sku, at_risk, days_until_stockout, lead_time_days}. Output JSON only."
        ),
        "expected": {"store": "south", "sku": "oat_milk", "at_risk": False, "days_until_stockout": 8, "lead_time_days": 4},
    },
]


def parse_json_answer(text: str):
    if not text:
        raise ValueError("empty answer")
    s = text.strip()
    if s.startswith("```"):
        lines = [ln for ln in s.splitlines() if not ln.strip().startswith("```")]
        s = "\n".join(lines).strip()
    starts = [i for i in (s.find("["), s.find("{")) if i >= 0]
    if not starts:
        raise ValueError("no JSON value found")
    start = min(starts)
    decoder = json.JSONDecoder()
    obj, _ = decoder.raw_decode(s[start:])
    return obj


def _as_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "false"):
        return v.strip().lower() == "true"
    raise ValueError("at_risk is not a boolean")


def grade(kind: str, answer_text: str, expected) -> dict:
    try:
        parsed = parse_json_answer(answer_text)
    except Exception as exc:
        return {"correct": False, "parsed": None, "error": f"could not parse JSON: {exc}"}
    try:
        if kind == "risk_list":
            if not isinstance(parsed, list):
                raise ValueError("expected a JSON array")
            got = []
            for item in parsed:
                if not isinstance(item, dict):
                    raise ValueError("array item is not an object")
                got.append({
                    "store": str(item["store"]).strip().lower(),
                    "sku": str(item["sku"]).strip().lower(),
                    "days_until_stockout": int(item["days_until_stockout"]),
                    "lead_time_days": int(item["lead_time_days"]),
                })
            got = sorted(got, key=lambda r: (r["store"], r["sku"]))
            exp = sorted(expected, key=lambda r: (r["store"], r["sku"]))
            ok = got == exp
            return {"correct": ok, "parsed": got, "error": None if ok else "risk list differs from expected"}
        if kind == "risk_single":
            if not isinstance(parsed, dict):
                raise ValueError("expected a JSON object")
            got = {
                "store": str(parsed["store"]).strip().lower(),
                "sku": str(parsed["sku"]).strip().lower(),
                "at_risk": _as_bool(parsed["at_risk"]),
                "days_until_stockout": int(parsed["days_until_stockout"]),
                "lead_time_days": int(parsed["lead_time_days"]),
            }
            ok = got == expected
            return {"correct": ok, "parsed": got, "error": None if ok else "object differs from expected"}
        raise ValueError(f"unknown kind {kind}")
    except Exception as exc:
        return {"correct": False, "parsed": parsed, "error": f"wrong shape: {exc}"}


def run_eval(version: str, model: str = DEFAULT_MODEL, out: Path | None = None,
             base_url: str | None = None, only: str | None = None) -> dict:
    client_kwargs = {"model": model}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OllamaClient(**client_kwargs)
    results = []
    for item in EVAL_SET:
        if only and item["id"] != only:
            continue
        conv = f"conv_{version}_{item['id']}"
        run = run_agent(item["question"], version=version, client=client, conversation_id=conv, model=model)
        g = grade(item["kind"], run["answer"], item["expected"])
        results.append({
            "id": item["id"],
            "conversation_id": conv,
            "question": item["question"],
            "expected": item["expected"],
            "answer": run["answer"],
            "grade": g,
            "steps": run["steps"],
            "elapsed_s": run["elapsed_s"],
            "metrics": run["metrics"],
            "tool_breakdown": run["tool_breakdown"],
            "tool_log": run["tool_log"],
            "trace_id": run["trace_id"],
        })
        m = run["metrics"]
        print(
            f"[{version}] {item['id']}: correct={g['correct']} elapsed={run['elapsed_s']}s "
            f"model_calls={m['model_calls']} tool_calls={m['tool_calls']} tool_errors={m['tool_errors']} "
            f"dups={m['duplicate_tool_calls']} in_tokens={m['input_tokens']} out_tokens={m['output_tokens']}"
            + (f" err={g['error']}" if g["error"] else "")
        )
    totals = {
        "questions": len(results),
        "correct": sum(1 for r in results if r["grade"]["correct"]),
        "model_calls": sum(r["metrics"]["model_calls"] for r in results),
        "tool_calls": sum(r["metrics"]["tool_calls"] for r in results),
        "tool_errors": sum(r["metrics"]["tool_errors"] for r in results),
        "duplicate_tool_calls": sum(r["metrics"]["duplicate_tool_calls"] for r in results),
        "input_tokens": sum(r["metrics"]["input_tokens"] for r in results),
        "output_tokens": sum(r["metrics"]["output_tokens"] for r in results),
        "total_tokens": sum(r["metrics"]["total_tokens"] for r in results),
        "elapsed_s": round(sum(r["elapsed_s"] for r in results), 3),
    }
    report = {
        "version": version,
        "model": model,
        "generated_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds"),
        "sentry_dsn_configured": bool(os.getenv("SENTRY_DSN")),
        "totals": totals,
        "results": results,
    }
    if out:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote", out)
    print("TOTALS", json.dumps(totals, ensure_ascii=False))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="ShelfWatch synthetic evaluation")
    ap.add_argument("--version", choices=sorted(VERSIONS), required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--only", default=None, help="run a single question id")
    args = ap.parse_args(argv)
    sentry_on = tracing.init_sentry()
    print("Sentry:", "initialized (SENTRY_DSN set)" if sentry_on else "not initialized (SENTRY_DSN not set; spans are no-ops)")
    run_eval(args.version, model=args.model, out=args.out, base_url=args.base_url, only=args.only)
    if sentry_on:
        tracing.flush()
        print("Sentry flush complete")


if __name__ == "__main__":
    main()
