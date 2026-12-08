"""DuckDB storage for companies and financial facts.

All database code lives here, so switching to another database later
(e.g. PostgreSQL) only means changing this one module.
"""

from dataclasses import asdict
from pathlib import Path

import duckdb
import pandas as pd

from finsight.data.facts import FinancialFact
from finsight.data.filings import Filing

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

CREATE TABLE IF NOT EXISTS filings (
    accession    VARCHAR PRIMARY KEY,
    cik          INTEGER NOT NULL,   -- the company (its current CIK)
    filer_cik    INTEGER NOT NULL,   -- who filed it (differs for predecessor entities)
    form         VARCHAR NOT NULL,
    filed        DATE    NOT NULL,
    report_date  DATE,
    url          VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS sections (
    accession  VARCHAR NOT NULL,
    section    VARCHAR NOT NULL,     -- business, risk_factors, mdna, market_risk, full_text
    text       VARCHAR NOT NULL,
    PRIMARY KEY (accession, section)
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     VARCHAR PRIMARY KEY,   -- accession:section:index
    accession    VARCHAR NOT NULL,
    cik          INTEGER NOT NULL,
    section      VARCHAR NOT NULL,
    heading      VARCHAR,
    chunk_index  INTEGER NOT NULL,
    text         VARCHAR NOT NULL,      -- includes the context header
    n_tokens     INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id   VARCHAR PRIMARY KEY,
    model      VARCHAR NOT NULL,   -- vectors from different models are not comparable
    text_hash  VARCHAR NOT NULL,   -- md5 of the chunk text that was embedded
    vector     FLOAT[] NOT NULL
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


CHUNK_COLUMNS = [
    "chunk_id",
    "accession",
    "cik",
    "section",
    "heading",
    "chunk_index",
    "text",
    "n_tokens",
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


def save_filing(
    con: duckdb.DuckDBPyConnection, cik: int, filing: Filing, sections: dict[str, str]
) -> None:
    """Store a filing and its text sections, replacing any earlier version atomically."""
    con.execute("BEGIN TRANSACTION")
    try:
        con.execute(
            """
            INSERT OR REPLACE INTO filings
                (accession, cik, filer_cik, form, filed, report_date, url)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                filing.accession,
                cik,
                filing.cik,
                filing.form,
                filing.filed,
                filing.report_date,
                filing.url,
            ],
        )
        con.execute("DELETE FROM sections WHERE accession = ?", [filing.accession])
        for name, text in sections.items():
            con.execute(
                "INSERT INTO sections (accession, section, text) VALUES (?, ?, ?)",
                [filing.accession, name, text],
            )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise


def replace_chunks(con: duckdb.DuckDBPyConnection, accession: str, rows: list[dict]) -> None:
    """Replace all chunks of one filing, atomically."""
    columns = ", ".join(CHUNK_COLUMNS)
    con.execute("BEGIN TRANSACTION")
    try:
        con.execute("DELETE FROM chunks WHERE accession = ?", [accession])
        if rows:
            con.register("new_chunks", pd.DataFrame(rows, columns=CHUNK_COLUMNS))
            con.execute(f"INSERT INTO chunks ({columns}) SELECT {columns} FROM new_chunks")
            con.unregister("new_chunks")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise


def save_embeddings(
    con: duckdb.DuckDBPyConnection,
    chunk_ids: list[str],
    text_hashes: list[str],
    model: str,
    vectors,
) -> None:
    """Insert or update the embeddings of a batch of chunks."""
    df = pd.DataFrame(
        {
            "chunk_id": chunk_ids,
            "model": model,
            "text_hash": text_hashes,
            "vector": [v.tolist() for v in vectors],
        }
    )
    con.register("new_embeddings", df)
    con.execute(
        "INSERT OR REPLACE INTO embeddings (chunk_id, model, text_hash, vector) "
        "SELECT chunk_id, model, text_hash, vector FROM new_embeddings"
    )
    con.unregister("new_embeddings")


def query(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> pd.DataFrame:
    """Run a SQL query and return the result as a pandas DataFrame."""
    return con.execute(sql, params or []).df()
