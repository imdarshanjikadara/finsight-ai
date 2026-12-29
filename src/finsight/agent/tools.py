"""Tools the agent can call: a JSON-Schema declaration plus the Python function that runs it."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import duckdb

from finsight.data.database import query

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

    flow_type = "annual" if period == "annual" else "quarter"
    rows = query(
        con,
        """
        SELECT year(f.period_end) AS fiscal_year,
               strftime(f.period_start, '%Y-%m-%d') AS period_start,  -- NULL for balance sheet
               strftime(f.period_end, '%Y-%m-%d') AS period_end,
               f.value
        FROM facts AS f
        WHERE f.cik = ? AND f.metric = ?
          AND year(f.period_end) BETWEEN ? AND ?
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
            MAX_ROWS[period],
        ],
    )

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
    return {
        "ticker": ticker,
        "company": company["name"][0],
        "metric": metric,
        "unit": "USD per share" if per_share else "USD millions",
        "period": period,
        "rows": values,
        "note": "fiscal_year = calendar year in which the period ends. Source: SEC XBRL data.",
    }


def financial_tools(con: duckdb.DuckDBPyConnection, tickers: list[str]) -> list[Tool]:
    """The tools available to the agent, bound to an open database connection."""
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
            run=lambda **kwargs: get_financials(con, **kwargs),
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
