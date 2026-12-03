"""Automatic data quality checks on the loaded database.

Unit tests check the code; these check the DATA that came out of it.
"""

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

import duckdb

from finsight.data.database import query

Severity = Literal["error", "warning"]


@dataclass(frozen=True)
class Issue:
    severity: Severity
    ticker: str
    check: str
    message: str


def check_fact_counts(con: duckdb.DuckDBPyConnection, min_share: float = 0.25) -> list[Issue]:
    """Error: a company with far fewer facts than the typical company (outlier)."""
    df = query(
        con,
        """
        SELECT c.ticker, COUNT(f.cik) AS n
        FROM companies AS c
        LEFT JOIN facts AS f USING (cik)
        GROUP BY c.ticker
        """,
    )
    if df.empty:
        return []
    median = df["n"].median()
    return [
        Issue(
            "error",
            row.ticker,
            "low_fact_count",
            f"only {row.n} facts (typical company: {median:.0f})",
        )
        for row in df.itertuples()
        if row.n < min_share * median
    ]


def check_stale_data(
    con: duckdb.DuckDBPyConnection, today: date | None = None, max_age_days: int = 550
) -> list[Issue]:
    """Warning: a company whose newest data is more than ~18 months old."""
    cutoff = (today or date.today()) - timedelta(days=max_age_days)
    df = query(
        con,
        """
        SELECT c.ticker, MAX(f.period_end) AS latest
        FROM facts AS f
        JOIN companies AS c USING (cik)
        GROUP BY c.ticker
        HAVING MAX(f.period_end) < ?
        """,
        [cutoff],
    )
    return [
        Issue("warning", row.ticker, "stale_data", f"latest period ends {row.latest}")
        for row in df.itertuples()
    ]


def check_balance_sheet(con: duckdb.DuckDBPyConnection, tolerance: float = 0.02) -> list[Issue]:
    """Warning: reported Assets != Liabilities + Equity (beyond a small tolerance)."""
    df = query(
        con,
        """
        SELECT c.ticker, a.period_end, a.value AS assets, l.value AS liabilities, e.value AS equity
        FROM facts AS a
        JOIN facts AS l
          ON l.cik = a.cik AND l.period_end = a.period_end AND l.metric = 'total_liabilities'
        JOIN facts AS e
          ON e.cik = a.cik AND e.period_end = a.period_end AND e.metric = 'total_equity'
        JOIN companies AS c ON c.cik = a.cik
        WHERE a.metric = 'total_assets'
          AND l.tag NOT LIKE 'derived:%'  -- derived liabilities balance by construction
          AND ABS(a.value - l.value - e.value) > ? * ABS(a.value)
        """,
        [tolerance],
    )
    return [
        Issue(
            "warning",
            row.ticker,
            "balance_sheet",
            f"{row.period_end}: assets {row.assets / 1e9:,.1f}B != "
            f"liabilities {row.liabilities / 1e9:,.1f}B + equity {row.equity / 1e9:,.1f}B",
        )
        for row in df.itertuples()
    ]


def check_negative_revenue(con: duckdb.DuckDBPyConnection) -> list[Issue]:
    """Error: negative revenue usually means a bad derivation or mapping."""
    df = query(
        con,
        """
        SELECT c.ticker, f.period_start, f.period_end, f.value, f.tag
        FROM facts AS f
        JOIN companies AS c USING (cik)
        WHERE f.metric = 'revenue' AND f.value < 0
        """,
    )
    return [
        Issue(
            "error",
            row.ticker,
            "negative_revenue",
            f"{row.period_start} to {row.period_end}: {row.value:,.0f} ({row.tag})",
        )
        for row in df.itertuples()
    ]


def check_revenue_jumps(con: duckdb.DuckDBPyConnection, max_ratio: float = 5.0) -> list[Issue]:
    """Warning: annual revenue changing more than 5x in one year (often a unit error)."""
    df = query(
        con,
        """
        WITH annual AS (
            SELECT cik, period_end, value,
                   LAG(value) OVER (PARTITION BY cik ORDER BY period_end) AS previous
            FROM facts
            WHERE metric = 'revenue' AND period_type = 'annual'
        )
        SELECT c.ticker, a.period_end, a.value, a.previous
        FROM annual AS a
        JOIN companies AS c USING (cik)
        WHERE a.previous > 0 AND a.value > 0
          AND (a.value / a.previous > ? OR a.previous / a.value > ?)
        """,
        [max_ratio, max_ratio],
    )
    return [
        Issue(
            "warning",
            row.ticker,
            "revenue_jump",
            f"{row.period_end}: {row.previous / 1e9:,.2f}B -> {row.value / 1e9:,.2f}B",
        )
        for row in df.itertuples()
    ]


def run_all_checks(con: duckdb.DuckDBPyConnection) -> list[Issue]:
    return [
        *check_fact_counts(con),
        *check_stale_data(con),
        *check_balance_sheet(con),
        *check_negative_revenue(con),
        *check_revenue_jumps(con),
    ]
