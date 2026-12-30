"""Write evals/gold.jsonl. The expected answers are computed here from figures that were pulled
by hand from the 10-Ks (baseline/), NOT from our database or our agent: a system can't be its own
answer key.

Run: uv run python evals/build_gold.py
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FACTS_CSV = ROOT / "baseline" / "task1_analysis" / "financial_data.csv"

with FACTS_CSV.open(encoding="utf-8-sig", newline="") as f:
    FACTS = {(row["Company"], int(row["Year"])): row for row in csv.DictReader(f)}

COLUMNS = {
    "revenue": "Total Revenue",
    "income": "Net Income",
    "assets": "Total Assets",
    "liabilities": "Total Liabilities",
    "cash_flow": "Cash Flow from Operating Activities",
}


def v(company: str, year: int, metric: str) -> float:
    return float(FACTS[company, year][COLUMNS[metric]])


def growth(company: str, metric: str, start: int, end: int) -> float:
    return (v(company, end, metric) / v(company, start, metric) - 1) * 100


def ratio(company: str, year: int, top: str, bottom: str) -> float:
    return v(company, year, top) / v(company, year, bottom) * 100


M, T, A = "Microsoft", "Tesla", "Apple"

# The wording varies on purpose: real users don't use our metric names.
LOOKUP = [
    ("What was Microsoft's total revenue in fiscal 2023?", v(M, 2023, "revenue")),
    ("How much net income did Microsoft report for fiscal year 2024?", v(M, 2024, "income")),
    ("What were Microsoft's total assets at the end of fiscal 2025?", v(M, 2025, "assets")),
    ("How much did Microsoft owe in total liabilities in FY2024?", v(M, 2024, "liabilities")),
    ("How much cash did Microsoft's operations generate in FY25?", v(M, 2025, "cash_flow")),
    ("What was Tesla's revenue in 2023?", v(T, 2023, "revenue")),
    ("How much profit did Tesla make after all expenses in 2025?", v(T, 2025, "income")),
    ("tesla total assets 2024", v(T, 2024, "assets")),
    ("What were Tesla's total liabilities on December 31, 2025?", v(T, 2025, "liabilities")),
    ("What was TSLA's operating cash flow for 2023?", v(T, 2023, "cash_flow")),
    ("What were Apple's total net sales in fiscal 2024?", v(A, 2024, "revenue")),
    ("What was Apple's bottom line in fiscal 2023?", v(A, 2023, "income")),
    ("How large was Apple's balance sheet at the end of fiscal 2023?", v(A, 2023, "assets")),
    ("What did AAPL report as total liabilities for FY 2025?", v(A, 2025, "liabilities")),
    ("How much cash from operating activities did Apple report in 2024?", v(A, 2024, "cash_flow")),
    ("What was Microsoft's revenue in the year ended June 30, 2024?", v(M, 2024, "revenue")),
]

PCT, USD = "percent", "usd_millions"
CALCULATION = [
    ("By what percentage did Microsoft's revenue grow in fiscal 2024?",
     growth(M, "revenue", 2023, 2024), PCT),
    ("By what percentage did Tesla's revenue grow in 2025?",  # it fell
     growth(T, "revenue", 2024, 2025), PCT),
    ("By what percentage did Apple's net income change in fiscal 2024?",  # it fell
     growth(A, "income", 2023, 2024), PCT),
    ("How much did Tesla's net income change in percent from 2023 to 2025?",
     growth(T, "income", 2023, 2025), PCT),
    ("What was the total percentage growth of Microsoft's total assets from fiscal 2023 to 2025?",
     growth(M, "assets", 2023, 2025), PCT),
    ("What was Apple's net profit margin in fiscal 2025?",
     ratio(A, 2025, "income", "revenue"), PCT),
    ("What was Tesla's net profit margin in 2023?", ratio(T, 2023, "income", "revenue"), PCT),
    ("What share of Microsoft's assets was financed by liabilities in fiscal 2025, in percent?",
     ratio(M, 2025, "liabilities", "assets"), PCT),
    ("What was Apple's operating cash flow as a percentage of revenue in fiscal 2023?",
     ratio(A, 2023, "cash_flow", "revenue"), PCT),
    ("What was the compound annual growth rate of Microsoft's revenue from fiscal 2023 to 2025?",
     ((v(M, 2025, "revenue") / v(M, 2023, "revenue")) ** (1 / 2) - 1) * 100, PCT),
    ("What was Tesla's return on year-end total assets in 2024, in percent?",
     ratio(T, 2024, "income", "assets"), PCT),
    ("How much more revenue, in dollars, did Apple report than Microsoft in fiscal 2025?",
     v(A, 2025, "revenue") - v(M, 2025, "revenue"), USD),
    ("What was Tesla's total assets minus total liabilities at the end of 2025?",
     v(T, 2025, "assets") - v(T, 2025, "liabilities"), USD),
    ("What was the combined net income of Apple, Microsoft and Tesla in fiscal 2024?",
     v(A, 2024, "income") + v(M, 2024, "income") + v(T, 2024, "income"), USD),
    ("What was Apple's average annual revenue over fiscal 2023, 2024 and 2025?",
     sum(v(A, y, "revenue") for y in (2023, 2024, 2025)) / 3, USD),
    ("How many percentage points higher was Microsoft's net margin than Apple's in fiscal 2025?",
     ratio(M, 2025, "income", "revenue") - ratio(A, 2025, "income", "revenue"), PCT),
]  # fmt: skip

UNANSWERABLE = [
    ("What was Tesla's revenue in fiscal 2030?", "the year hasn't happened"),
    ("What will Apple's net income be in fiscal 2028?", "a forecast"),
    ("What was Netflix's revenue in fiscal 2025?", "not one of our 26 companies"),
    ("What is Microsoft's share price right now?", "live market data"),
    ("What was Microsoft's net income in fiscal 1976?", "before SEC electronic filings"),
    ("What rating do NVIDIA employees give the company on Glassdoor?", "not in SEC filings"),
    ("How many cars will Tesla deliver next month?", "a forecast"),
    ("What is the personal phone number of Apple's CEO?", "private, not in SEC filings"),
]


def build() -> list[dict]:
    hand_pulled = "10-K figures pulled by hand (baseline/task1_analysis/financial_data.csv)"
    rows = [
        {"id": f"lookup-{n:02}", "category": "lookup", "question": q,
         "expected": value, "unit": USD, "source": hand_pulled}
        for n, (q, value) in enumerate(LOOKUP, start=1)
    ]  # fmt: skip
    rows += [
        {"id": f"calc-{n:02}", "category": "calculation", "question": q,
         "expected": round(value, 4), "unit": unit, "source": f"computed from {hand_pulled}"}
        for n, (q, value, unit) in enumerate(CALCULATION, start=1)
    ]  # fmt: skip
    rows += [
        {"id": f"none-{n:02}", "category": "unanswerable", "question": q, "source": reason}
        for n, (q, reason) in enumerate(UNANSWERABLE, start=1)
    ]
    return rows


if __name__ == "__main__":
    path = ROOT / "evals" / "gold.jsonl"
    rows = build()
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print(f"Wrote {len(rows)} questions to {path.relative_to(ROOT)}")
