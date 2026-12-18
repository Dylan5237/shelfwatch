"""Synthetic dataset for ShelfWatch. No real business, customer, or company data."""
from __future__ import annotations

import math

STORES = ["east", "north", "south"]

SKUS = {
    "espresso_beans": {
        "product_name": "Espresso Beans 1kg",
        "category": "coffee",
        "supplier": "Beanline Roasters (synthetic)",
        "lead_time_days": 2,
        "min_order_qty": 6,
        "unit": "1kg bag",
        "price_per_unit_usd": 21.50,
    },
    "oat_milk": {
        "product_name": "Oat Milk 1L",
        "category": "dairy-alt",
        "supplier": "Dairy Lane Co-op (synthetic)",
        "lead_time_days": 4,
        "min_order_qty": 12,
        "unit": "1L carton",
        "price_per_unit_usd": 2.40,
    },
    "paper_cups": {
        "product_name": "Paper Cups 12oz (50-pack)",
        "category": "packaging",
        "supplier": "CupWorks Supply (synthetic)",
        "lead_time_days": 3,
        "min_order_qty": 20,
        "unit": "50-pack",
        "price_per_unit_usd": 6.80,
    },
    "vanilla_syrup": {
        "product_name": "Vanilla Syrup 1L",
        "category": "syrup",
        "supplier": "SweetDrop Foods (synthetic)",
        "lead_time_days": 5,
        "min_order_qty": 4,
        "unit": "1L bottle",
        "price_per_unit_usd": 8.10,
    },
}

# on_hand units per store/SKU (synthetic cycle count)
INVENTORY = {
    "east": {"espresso_beans": 24, "oat_milk": 36, "paper_cups": 12, "vanilla_syrup": 15},
    "north": {"espresso_beans": 30, "oat_milk": 18, "paper_cups": 20, "vanilla_syrup": 22},
    "south": {"espresso_beans": 14, "oat_milk": 40, "paper_cups": 30, "vanilla_syrup": 12},
}

# Last 7 days of unit sales (oldest -> newest). Averages are clean on purpose.
SALES = {
    "east": {
        "espresso_beans": [3, 4, 4, 5, 4, 4, 4],
        "oat_milk": [3, 4, 4, 3, 5, 5, 4],
        "paper_cups": [5, 6, 6, 7, 5, 7, 6],
        "vanilla_syrup": [4, 5, 5, 6, 5, 5, 5],
    },
    "north": {
        "espresso_beans": [4, 5, 5, 4, 6, 6, 5],
        "oat_milk": [5, 6, 6, 5, 7, 7, 6],
        "paper_cups": [9, 10, 11, 9, 10, 11, 10],
        "vanilla_syrup": [1, 2, 2, 1, 3, 3, 2],
    },
    "south": {
        "espresso_beans": [7, 8, 8, 7, 9, 9, 8],
        "oat_milk": [4, 5, 5, 5, 6, 5, 5],
        "paper_cups": [5, 6, 7, 5, 6, 7, 6],
        "vanilla_syrup": [2, 3, 3, 4, 3, 3, 3],
    },
}

SALES_DATES = ["2026-12-11", "2026-12-12", "2026-12-13", "2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17"]
AS_OF = "2026-12-18T07:00:00-05:00"


def avg_daily_sales(store: str, sku: str, days: int = 7) -> float:
    series = SALES[store][sku][-days:]
    return round(sum(series) / len(series), 2)


def days_until_stockout(store: str, sku: str, days: int = 7) -> int:
    avg = avg_daily_sales(store, sku, days)
    return int(math.floor(INVENTORY[store][sku] / avg))


def lead_time_days(sku: str) -> int:
    return int(SKUS[sku]["lead_time_days"])


def risk_row(store: str, sku: str, days: int = 7) -> dict:
    stock_days = days_until_stockout(store, sku, days)
    lead = lead_time_days(sku)
    return {
        "store": store,
        "sku": sku,
        "on_hand": INVENTORY[store][sku],
        "avg_daily_sales": avg_daily_sales(store, sku, days),
        "days_until_stockout": stock_days,
        "lead_time_days": lead,
        "at_risk": stock_days < lead,
    }


def expected_risks(store: str | None = None) -> list[dict]:
    rows = []
    for s in STORES:
        if store and s != store:
            continue
        for sku in sorted(SKUS):
            row = risk_row(s, sku)
            if row["at_risk"]:
                rows.append({"store": s, "sku": sku, "days_until_stockout": row["days_until_stockout"], "lead_time_days": row["lead_time_days"]})
    return sorted(rows, key=lambda r: (r["store"], r["sku"]))
