"""DuckDB storage for companies and financial facts.

All database code lives here, so switching to another database later
(e.g. PostgreSQL) only means changing this one module.
"""

from dataclasses import asdict
from pathlib import Path

import duckdb
import pandas as pd

from finsight.data.facts import FinancialFact

SCHEMA = """
CREATE TABLE IF NOT EXISTS companies (
    cik     INTEGER PRIMARY KEY,
    ticker  VARCHAR,
    name    VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS facts (
    cik            INTEGER NOT NULL,
    metric         VARCHAR NOT NULL,
    tag            VARCHAR NOT NULL,
    value          DOUBLE  NOT NULL,
    unit           VARCHAR NOT NULL,
    period_start   DATE,               -- NULL for instant (balance sheet) facts
    period_end     DATE    NOT NULL,
    period_type    VARCHAR NOT NULL,   -- instant, quarter, annual, year_to_date
    form           VARCHAR NOT NULL,
    accession      VARCHAR NOT NULL,
    filed          DATE    NOT NULL,
    fiscal_year    INTEGER,
    fiscal_period  VARCHAR
);
"""

FACT_COLUMNS = [
    "cik",
    "metric",
    "tag",
    "value",
    "unit",
    "period_start",
    "period_end",
    "period_type",
    "form",
    "accession",
    "filed",
    "fiscal_year",
    "fiscal_period",
]


def connect(path: Path | str, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open (or create) the database. Use ":memory:" for a temporary one in tests."""
    path = str(path)
    if path != ":memory:" and not read_only:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(path, read_only=read_only)
    if not read_only:
        con.execute(SCHEMA)  # CREATE ... IF NOT EXISTS is safe to run every time
    return con


def save_company(
    con: duckdb.DuckDBPyConnection, cik: int, name: str, ticker: str | None = None
) -> None:
    """Insert a company, or update it if the CIK already exists."""
    con.execute(
        "INSERT OR REPLACE INTO companies (cik, ticker, name) VALUES (?, ?, ?)",
        [cik, ticker, name],
    )


def replace_facts(con: duckdb.DuckDBPyConnection, cik: int, facts: list[FinancialFact]) -> int:
    """Replace all facts for one company, atomically. Safe to run repeatedly."""
    if any(fact.cik != cik for fact in facts):
        raise ValueError(f"All facts must belong to CIK {cik}")

    rows = pd.DataFrame(
        [{**asdict(fact), "period_type": fact.period_type} for fact in facts],
        columns=FACT_COLUMNS,
    )
    columns = ", ".join(FACT_COLUMNS)

    con.execute("BEGIN TRANSACTION")
    try:
        con.execute("DELETE FROM facts WHERE cik = ?", [cik])
        if not rows.empty:
            con.register("new_facts", rows)  # lets SQL read the DataFrame directly
            con.execute(f"INSERT INTO facts ({columns}) SELECT {columns} FROM new_facts")
            con.unregister("new_facts")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")  # undo the delete too, so no half-loaded company
        raise
    return len(rows)


def query(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> pd.DataFrame:
    """Run a SQL query and return the result as a pandas DataFrame."""
    return con.execute(sql, params or []).df()
