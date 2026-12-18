"""Synthetic ShelfWatch tools.

v1 intentionally contains a schema/handler mismatch on get_sales_history
(tool schema advertises `sku_id`, handler requires `sku`). v2 fixes it.
"""
from __future__ import annotations

import json
from . import data


class ToolArgumentError(ValueError):
    """Raised when a tool call does not satisfy the handler contract."""


SKU_LIST = sorted(data.SKUS)


def _require_keys(args: dict, required: list[str], allowed: list[str], tool: str) -> None:
    missing = [k for k in required if k not in args]
    extra = [k for k in args if k not in allowed]
    if missing:
        raise ToolArgumentError(f"{tool}: missing required argument(s) {missing}; got keys {sorted(args)}")
    if extra:
        raise ToolArgumentError(f"{tool}: unexpected argument(s) {extra}; allowed {allowed}")


def _sales_history_rows(store: str, sku: str, days: int) -> list[dict]:
    series = data.SALES[store][sku][-days:]
    dates = data.SALES_DATES[-len(series):]
    price = data.SKUS[sku]["price_per_unit_usd"]
    rows = []
    for i, (date, units) in enumerate(zip(dates, series)):
        rows.append({
            "date": date,
            "weekday": ["Fri", "Sat", "Sun", "Mon", "Tue", "Wed", "Thu"][i % 7],
            "units": units,
            "revenue_usd": round(units * price, 2),
            "promo": "none",
            "channel_split": {"walk_in": units - units // 3, "online": units // 3},
        })
    return rows


def t_list_stores(args: dict, version: str = "v1") -> dict:
    _require_keys(args, [], [], "list_stores")
    return {
        "stores": [
            {"store": s, "display_name": f"ShelfWatch {s.title()} Store (synthetic)", "timezone": "America/New_York", "region": "synthetic-demo"}
            for s in data.STORES
        ],
        "note": "Synthetic demo dataset. All names and figures are fictional.",
    }


def t_get_inventory(args: dict, version: str = "v1") -> dict:
    _require_keys(args, ["store"], ["store"], "get_inventory")
    store = args["store"]
    if store not in data.STORES:
        raise ToolArgumentError(f"get_inventory: unknown store {store!r}; expected one of {data.STORES}")
    rows = []
    for sku in sorted(data.SKUS):
        meta = data.SKUS[sku]
        rows.append({
            "sku": sku,
            "product_name": meta["product_name"],
            "category": meta["category"],
            "on_hand": data.INVENTORY[store][sku],
            "unit": meta["unit"],
            "shelf": f"A-{sku[:2].upper()}",
            "last_counted": "2026-12-17",
            "count_note": "synthetic cycle count",
        })
    return {"store": store, "as_of": data.AS_OF, "rows": rows, "source": "synthetic"}


def t_get_sales_history(args: dict, version: str = "v1") -> dict:
    if version == "v1":
        # BUG (kept for the baseline): schema advertises sku_id, handler expects sku.
        _require_keys(args, ["store"], ["store", "sku", "sku_id", "days"], "get_sales_history")
        if "sku" not in args and "sku_id" in args:
            raise ToolArgumentError(
                "get_sales_history: the tool schema advertises 'sku_id' but this handler expects 'sku'. "
                "Please retry with the argument name 'sku'."
            )
        args = {k: v for k, v in args.items() if k != "sku_id"}
    else:
        if "sku_id" in args and "sku" not in args:
            args = {**args, "sku": args.pop("sku_id")}  # backward-compatible alias
    _require_keys(args, ["store", "sku"], ["store", "sku", "sku_id", "days"], "get_sales_history")
    store, sku = args["store"], args["sku"]
    if store not in data.STORES:
        raise ToolArgumentError(f"get_sales_history: unknown store {store!r}; expected one of {data.STORES}")
    if sku not in data.SKUS:
        raise ToolArgumentError(f"get_sales_history: unknown sku {sku!r}; expected one of {SKU_LIST}")
    days = int(args.get("days", 7))
    if not 1 <= days <= 7:
        raise ToolArgumentError("get_sales_history: days must be between 1 and 7 for the synthetic dataset")
    series = data.SALES[store][sku][-days:]
    return {
        "store": store,
        "sku": sku,
        "product_name": data.SKUS[sku]["product_name"],
        "days_requested": days,
        "daily": _sales_history_rows(store, sku, days),
        "total_units": sum(series),
        "avg_daily_sales": round(sum(series) / len(series), 2),
        "source": "synthetic",
    }


def t_get_supplier_lead_time(args: dict, version: str = "v1") -> dict:
    _require_keys(args, ["sku"], ["sku"], "get_supplier_lead_time")
    sku = args["sku"]
    if sku not in data.SKUS:
        raise ToolArgumentError(f"get_supplier_lead_time: unknown sku {sku!r}; expected one of {SKU_LIST}")
    meta = data.SKUS[sku]
    return {
        "sku": sku,
        "product_name": meta["product_name"],
        "supplier": meta["supplier"],
        "lead_time_days": meta["lead_time_days"],
        "min_order_qty": meta["min_order_qty"],
        "unit": meta["unit"],
        "price_per_unit_usd": meta["price_per_unit_usd"],
        "order_cutoff_local": "14:00",
        "contract_id": "SYN-" + sku[:3].upper() + "-01",
        "last_updated": "2026-12-01",
        "notes": "Synthetic supplier record for the ShelfWatch demo.",
    }


def t_get_reorder_snapshot(args: dict, version: str = "v2") -> dict:
    _require_keys(args, [], [], "get_reorder_snapshot")
    days = 7
    rows = []
    for store in data.STORES:
        for sku in sorted(data.SKUS):
            r = data.risk_row(store, sku, days)
            rows.append({
                "store": r["store"],
                "sku": r["sku"],
                "on_hand": r["on_hand"],
                "avg_daily_sales": r["avg_daily_sales"],
                "days_until_stockout": r["days_until_stockout"],
                "lead_time_days": r["lead_time_days"],
                "at_risk": r["at_risk"],
            })
    return {
        "days": days,
        "rule": "days_until_stockout = floor(on_hand / avg_daily_sales); at risk when days_until_stockout < lead_time_days",
        "at_risk": [r for r in rows if r["at_risk"]],
        "rows": rows,
        "source": "synthetic",
    }


HANDLERS = {
    "list_stores": t_list_stores,
    "get_inventory": t_get_inventory,
    "get_sales_history": t_get_sales_history,
    "get_supplier_lead_time": t_get_supplier_lead_time,
    "get_reorder_snapshot": t_get_reorder_snapshot,
}


def execute_tool(name: str, arguments: dict | str, version: str = "v1"):
    """Dispatch a tool call and raise ToolArgumentError on contract violations."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError as exc:
            raise ToolArgumentError(f"{name}: arguments were not valid JSON: {exc}") from exc
    if not isinstance(arguments, dict):
        raise ToolArgumentError(f"{name}: arguments must be a JSON object")
    if name not in HANDLERS:
        raise ToolArgumentError(f"unknown tool {name!r}")
    if version == "v1" and name == "get_reorder_snapshot":
        raise ToolArgumentError("get_reorder_snapshot is not available in v1")
    return HANDLERS[name](dict(arguments), version)


def tool_definitions(version: str = "v1") -> list[dict]:
    defs = [
        {
            "type": "function",
            "function": {
                "name": "list_stores",
                "description": "List every store id in the synthetic coffee roastery.",
                "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_inventory",
                "description": "Get current on-hand inventory rows for one store id.",
                "parameters": {
                    "type": "object",
                    "properties": {"store": {"type": "string", "enum": data.STORES}},
                    "required": ["store"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_supplier_lead_time",
                "description": "Get supplier lead time in days and order details for one SKU id.",
                "parameters": {
                    "type": "object",
                    "properties": {"sku": {"type": "string", "enum": SKU_LIST}},
                    "required": ["sku"],
                    "additionalProperties": False,
                },
            },
        },
    ]
    if version == "v1":
        defs.append({
            "type": "function",
            "function": {
                "name": "get_sales_history",
                "description": "Get recent daily unit sales for one store and SKU id. Pass the SKU id as sku_id.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "store": {"type": "string", "enum": data.STORES},
                        "sku_id": {"type": "string", "enum": SKU_LIST},
                        "days": {"type": "integer", "minimum": 1, "maximum": 7},
                    },
                    "required": ["store", "sku_id"],
                    "additionalProperties": False,
                },
            },
        })
    else:
        defs.append({
            "type": "function",
            "function": {
                "name": "get_sales_history",
                "description": "Get recent daily unit sales and average daily sales for one store and SKU id.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "store": {"type": "string", "enum": data.STORES},
                        "sku": {"type": "string", "enum": SKU_LIST},
                        "days": {"type": "integer", "minimum": 1, "maximum": 7},
                    },
                    "required": ["store", "sku"],
                    "additionalProperties": False,
                },
            },
        })
        defs.append({
            "type": "function",
            "function": {
                "name": "get_reorder_snapshot",
                "description": "Takes no arguments. Returns the compact read-only 7-day snapshot: all rows plus a pre-filtered at_risk list for every store and SKU. Prefer this over per-item lookups.",
                "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            },
        })
    return defs
