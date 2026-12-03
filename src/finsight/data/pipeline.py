"""Ingestion pipeline: SEC EDGAR (extract) -> clean facts (transform) -> DuckDB (load)."""

import logging
from dataclasses import dataclass, field

import duckdb

from finsight.data.database import replace_facts, save_company
from finsight.data.derive import add_derived_facts
from finsight.data.facts import Policy, deduplicate, parse_company_facts
from finsight.data.sec_client import SECClient

logger = logging.getLogger(__name__)

# Decided in Lesson 1.3: "latest" gives comparable trends after stock splits and restatements.
DEFAULT_POLICY: Policy = "latest"

# A cross-sector set of large US companies.
DEFAULT_TICKERS = [
    # Technology
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "META",
    "NVDA",
    "TSLA",
    # Financials
    "JPM",
    "BAC",
    "GS",
    "V",
    "MA",
    # Healthcare
    "JNJ",
    "UNH",
    "PFE",
    "LLY",
    # Consumer
    "WMT",
    "COST",
    "KO",
    "PEP",
    "MCD",
    "NKE",
    # Energy and industrials
    "XOM",
    "CVX",
    "CAT",
    "BA",
]


@dataclass
class PipelineResult:
    loaded: dict[str, int] = field(default_factory=dict)  # ticker -> facts saved
    failed: dict[str, str] = field(default_factory=dict)  # ticker -> reason


def load_ticker_map(client: SECClient) -> dict[str, int]:
    """Map every SEC-listed ticker (upper case) to its CIK."""
    raw = client.company_tickers()
    return {entry["ticker"].upper(): int(entry["cik_str"]) for entry in raw.values()}


def run_pipeline(
    client: SECClient,
    con: duckdb.DuckDBPyConnection,
    tickers: list[str],
    policy: Policy = DEFAULT_POLICY,
) -> PipelineResult:
    """Fetch, clean and store facts for each ticker. One failure never stops the run."""
    result = PipelineResult()
    ticker_map = load_ticker_map(client)
    logger.info("Loading %d companies (policy=%s)", len(tickers), policy)

    for ticker in (t.upper() for t in tickers):
        cik = ticker_map.get(ticker)
        if cik is None:
            logger.warning("%s: unknown ticker, skipping", ticker)
            result.failed[ticker] = "unknown ticker"
            continue
        try:
            raw = client.company_facts(cik)
            facts = add_derived_facts(deduplicate(parse_company_facts(raw), policy=policy))
            save_company(con, cik=cik, name=raw["entityName"], ticker=ticker)
            result.loaded[ticker] = replace_facts(con, cik, facts)
            logger.info("%s: saved %d facts", ticker, result.loaded[ticker])
        except Exception as exc:  # fault isolation: record it and move on
            logger.exception("%s: failed", ticker)
            result.failed[ticker] = str(exc)

    logger.info("Done: %d loaded, %d failed", len(result.loaded), len(result.failed))
    return result
