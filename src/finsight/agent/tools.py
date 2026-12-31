"""Tools the agent can call: a JSON-Schema declaration plus the Python function that runs it."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import duckdb

from finsight.agent.calculator import evaluate
from finsight.agent.sources import SourceLog
from finsight.data.database import query
from finsight.rag.embeddings import Embedder
from finsight.rag.search import ChunkIndex

logger = logging.getLogger(__name__)

# What the model may ask for, with a description that helps it choose.
# (total_equity and total_liabilities_and_equity are internal helpers, so they're left out.)
METRICS: dict[str, str] = {
    "revenue": "total revenue (net revenue for banks)",
    "net_income": "net income",
    "operating_income": "operating income",
    "operating_cash_flow": "net cash from operating activities",
    "eps_diluted": "diluted earnings per share",
    "total_assets": "total assets (balance sheet)",
    "total_liabilities": "total liabilities (balance sheet)",
    "stockholders_equity": "stockholders' equity (balance sheet)",
    "cash_and_equivalents": "cash and cash equivalents (balance sheet)",
}
MAX_ROWS = {"annual": 10, "quarterly": 12}
SECTIONS = ["business", "risk_factors", "mdna", "market_risk", "full_text"]
MAX_PASSAGES = 8


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema for the arguments
    run: Callable[..., dict[str, Any]]


def get_financials(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    metric: str,
    period: str = "annual",
    start_year: int | None = None,
    end_year: int | None = None,
    log: SourceLog | None = None,
) -> dict[str, Any]:
    """Reported values of one metric for one company, oldest first."""
    ticker = ticker.upper()
    company = query(con, "SELECT cik, name FROM companies WHERE ticker = ?", [ticker])
    if company.empty:
        return {"error": f"Unknown ticker {ticker!r}."}
    if metric not in METRICS:
        return {"error": f"Unknown metric {metric!r}. Choose from: {', '.join(METRICS)}."}
    if period not in MAX_ROWS:
        return {"error": "period must be 'annual' or 'quarterly'."}
    try:  # models sometimes send "2025" instead of 2025, whatever the schema says
        start_year = int(start_year) if start_year is not None else None
        end_year = int(end_year) if end_year is not None else None
    except (TypeError, ValueError):
        return {"error": "start_year and end_year must be whole numbers, like 2025."}

    flow_type = "annual" if period == "annual" else "quarter"
    rows = query(
        con,
        """
        -- 7 days earlier: Johnson & Johnson's fiscal 2022 ended on 2023-01-01
        SELECT year(f.period_end - INTERVAL 7 DAY) AS fiscal_year,
               strftime(f.period_start, '%Y-%m-%d') AS period_start,  -- NULL for balance sheet
               strftime(f.period_end, '%Y-%m-%d') AS period_end,
               f.value
        FROM facts AS f
        WHERE f.cik = ? AND f.metric = ?
          AND year(f.period_end - INTERVAL 7 DAY) BETWEEN ? AND ?
          AND (
                f.period_type = ?
             -- balance sheet values: for 'annual', only those at a fiscal year end
             OR (f.period_type = 'instant' AND (? = 'quarterly' OR EXISTS (
                    SELECT 1 FROM facts AS a
                    WHERE a.cik = f.cik AND a.period_type = 'annual'
                      AND a.period_end = f.period_end)))
          )
        ORDER BY f.period_end DESC
        LIMIT ?
        """,
        [
            int(company["cik"][0]),
            metric,
            start_year or 1900,
            end_year or 2100,
            flow_type,
            period,
            MAX_ROWS[period] + 1,  # one extra row tells us whether older data exists
        ],
    )
    has_older = len(rows) > MAX_ROWS[period]
    rows = rows.head(MAX_ROWS[period])

    per_share = metric == "eps_diluted"
    values = [
        {
            "fiscal_year": int(r.fiscal_year),
            "period_start": r.period_start if isinstance(r.period_start, str) else None,
            "period_end": r.period_end,
            "value": round(r.value, 2) if per_share else round(r.value / 1e6, 1),
        }
        for r in rows.iloc[::-1].itertuples()  # oldest first reads naturally
    ]
    result = {
        "ticker": ticker,
        "company": company["name"][0],
        "metric": metric,
        "unit": "USD per share" if per_share else "USD millions",
        "period": period,
        "rows": values,
        "note": (
            "fiscal_year = calendar year in which the period ends (an end date in the first "
            "week of January counts as the year before). Source: SEC XBRL data."
        ),
    }
    if has_older:  # or the model may claim that this is all the data there is
        result["older_data"] = (
            "Older periods exist but are not shown. Set end_year to an earlier year to see them."
        )
    if log is not None and values:  # give the table an id the answer can cite
        result["source_id"] = log.add_table(
            {"ticker": ticker, "metric": metric, "period": period, "rows": len(values)}
        )
    return result


def search_filings(
    index: ChunkIndex,
    embedder: Embedder,
    log: SourceLog,
    query: str,
    tickers: list[str] | None = None,
    sections: list[str] | None = None,
    k: int = 5,
) -> dict[str, Any]:
    """The k passages from 10-K text that best match the query (hybrid search)."""
    if not query.strip():
        return {"error": "query must not be empty."}
    tickers = [t.upper() for t in tickers] if tickers else None
    known = set(index.metadata["ticker"])
    if tickers and not set(tickers) <= known:
        return {"error": f"Unknown ticker(s): {sorted(set(tickers) - known)}."}
    if sections and not set(sections) <= set(SECTIONS):
        return {"error": f"Unknown section(s). Choose from: {', '.join(SECTIONS)}."}

    k = max(1, min(int(k), MAX_PASSAGES))
    results = index.search(
        query, embedder.embed_query(query), k=k, tickers=tickers, sections=sections
    )
    if not results:
        return {"results": [], "note": "No passages matched. Try other words or fewer filters."}
    passages = []
    for r in results:
        source_id = log.add_passage(r)
        if source_id in log.shown:  # don't pay to send the same text twice
            passages.append({"source_id": source_id, "text": "(already shown above)"})
            continue
        log.shown.add(source_id)
        passages.append(
            {
                "source_id": source_id,
                "company": r.ticker,
                "fiscal_year_end": r.report_date,
                "section": r.section,
                "heading": r.heading,
                "text": r.text.partition("\n")[2],  # without the context header line
            }
        )
    return {"results": passages}


def financial_tools(
    con: duckdb.DuckDBPyConnection, tickers: list[str], log: SourceLog | None = None
) -> list[Tool]:
    """The numbers tool, bound to an open database connection."""
    return [
        Tool(
            name="get_financials",
            description=(
                "Get reported values of a financial metric for one company from its SEC "
                "filings (XBRL data). Use this for every number. Returns at most the latest "
                "10 annual or 12 quarterly values, oldest first."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "enum": tickers, "description": "Company ticker"},
                    "metric": {
                        "type": "string",
                        "enum": list(METRICS),
                        "description": "; ".join(f"{k}: {v}" for k, v in METRICS.items()),
                    },
                    "period": {
                        "type": "string",
                        "enum": ["annual", "quarterly"],
                        "description": "Fiscal years or fiscal quarters. Default annual.",
                    },
                    "start_year": {
                        "type": "integer",
                        "description": "First fiscal year to include",
                    },
                    "end_year": {"type": "integer", "description": "Last fiscal year to include"},
                },
                "required": ["ticker", "metric"],
            },
            run=lambda **kwargs: get_financials(con, log=log, **kwargs),
        )
    ]


def filing_tools(
    index: ChunkIndex, embedder: Embedder, tickers: list[str], log: SourceLog
) -> list[Tool]:
    """The text search tool, bound to a loaded index and an embedder."""
    return [
        Tool(
            name="search_filings",
            description=(
                "Search the text of companies' 10-K filings: business descriptions, risk "
                "factors, management's discussion of results (MD&A) and market risk. Use it for "
                "explanations, reasons, risks and strategy, not for numbers. Write the query "
                "as keywords or a short phrase. Some companies have only 'full_text' (no "
                "separate sections); if a section filter finds nothing, search without it."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for"},
                    "tickers": {
                        "type": "array",
                        "items": {"type": "string", "enum": tickers},
                        "description": "Only these companies. Omit to search all.",
                    },
                    "sections": {
                        "type": "array",
                        "items": {"type": "string", "enum": SECTIONS},
                        "description": "Only these sections. Omit to search all.",
                    },
                    "k": {
                        "type": "integer",
                        "description": f"Number of passages, 1 to {MAX_PASSAGES}. Default 5.",
                    },
                },
                "required": ["query"],
            },
            run=lambda **kwargs: search_filings(index, embedder, log, **kwargs),
        )
    ]


def execute_tool(tools: dict[str, Tool], name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Run a tool call from the model. Problems become error results the model can read."""
    tool = tools.get(name)
    if tool is None:
        return {"error": f"Unknown tool {name!r}."}
    try:
        return tool.run(**args)
    except TypeError as exc:  # missing or unexpected arguments
        return {"error": f"Bad arguments for {name}: {exc}"}
    except Exception as exc:  # never crash the agent loop; log it and let the model know
        logger.exception("Tool %s failed", name)
        return {"error": f"{name} failed: {exc}"}


def calculate(log: SourceLog, expression: str) -> dict[str, Any]:
    """Evaluate arithmetic exactly, and give the result an id the answer can cite."""
    try:
        value = evaluate(expression)
    except (ValueError, ZeroDivisionError, OverflowError, TypeError) as exc:
        return {"error": f"Could not calculate {expression!r}: {exc}"}
    value = round(value, 6)
    return {
        "expression": expression,
        "result": value,
        "source_id": log.add_calculation(expression, value),
    }


def calculator_tools(log: SourceLog) -> list[Tool]:
    return [
        Tool(
            name="calculate",
            description=(
                "Evaluate an arithmetic expression exactly. Use it for every calculation: "
                "differences, growth rates, ratios, margins, averages, CAGR. Allowed: numbers, "
                "+ - * / ** ( ), abs, round, min, max, sqrt. Write numbers without commas. "
                "Growth %: (281724 - 245122) / 245122 * 100. "
                "CAGR %: ((end / start) ** (1 / years) - 1) * 100."
            ),
            parameters={
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "The arithmetic"}},
                "required": ["expression"],
            },
            run=lambda **kwargs: calculate(log, **kwargs),
        )
    ]
