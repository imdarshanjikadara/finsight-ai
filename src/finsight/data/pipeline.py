"""Ingestion pipeline: SEC EDGAR (extract) -> clean facts (transform) -> DuckDB (load)."""

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path

import duckdb

from finsight.data.database import replace_facts, save_company, save_filing
from finsight.data.derive import add_derived_facts
from finsight.data.facts import Policy, deduplicate, parse_company_facts
from finsight.data.filings import (
    SECTIONS,
    extract_sections,
    fetch_filing_html,
    html_to_text,
    list_filings,
)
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


# Tickers whose earlier history is filed under a previous legal entity (CIK).
# Each entry was verified by hand on EDGAR (Lesson 1.8).
PREDECESSOR_CIKS: dict[str, list[int]] = {
    "XOM": [34088],  # Exxon Mobil Corp, before the ExxonMobil Holdings reorganization
}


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
    predecessors: dict[str, list[int]] | None = None,
) -> PipelineResult:
    """Fetch, clean and store facts for each ticker. One failure never stops the run."""
    predecessors = PREDECESSOR_CIKS if predecessors is None else predecessors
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
            facts = parse_company_facts(raw)
            # Merge history from predecessor entities, stored under the current CIK.
            for old_cik in predecessors.get(ticker, []):
                old_facts = parse_company_facts(client.company_facts(old_cik))
                facts += [replace(f, cik=cik) for f in old_facts]
            facts = add_derived_facts(deduplicate(facts, policy=policy))
            save_company(con, cik=cik, name=raw["entityName"], ticker=ticker)
            result.loaded[ticker] = replace_facts(con, cik, facts)
            logger.info("%s: saved %d facts", ticker, result.loaded[ticker])
        except Exception as exc:  # fault isolation: record it and move on
            logger.exception("%s: failed", ticker)
            result.failed[ticker] = str(exc)

    logger.info("Done: %d loaded, %d failed", len(result.loaded), len(result.failed))
    return result


def run_text_pipeline(
    client: SECClient,
    con: duckdb.DuckDBPyConnection,
    tickers: list[str],
    cache_dir: Path,
    filings_per_company: int = 2,
    predecessors: dict[str, list[int]] | None = None,
) -> PipelineResult:
    """Download each company's recent 10-Ks and store their text sections."""
    predecessors = PREDECESSOR_CIKS if predecessors is None else predecessors
    result = PipelineResult()
    ticker_map = load_ticker_map(client)
    logger.info("Loading 10-K text for %d companies", len(tickers))

    for ticker in (t.upper() for t in tickers):
        cik = ticker_map.get(ticker)
        if cik is None:
            logger.warning("%s: unknown ticker, skipping", ticker)
            result.failed[ticker] = "unknown ticker"
            continue
        try:
            own = client.submissions(cik)
            save_company(con, cik=cik, name=own["name"], ticker=ticker)
            filings = list_filings(own, form="10-K")
            for old_cik in predecessors.get(ticker, []):
                filings += list_filings(client.submissions(old_cik), form="10-K")
            filings.sort(key=lambda f: f.filed, reverse=True)

            stored = 0
            for filing in filings[:filings_per_company]:
                text = html_to_text(fetch_filing_html(client, filing, cache_dir))
                sections = extract_sections(text)
                missing = sorted(set(SECTIONS.values()) - set(sections))
                if missing:
                    logger.warning(
                        "%s 10-K filed %s: sections not found: %s (full text kept)",
                        ticker,
                        filing.filed,
                        ", ".join(missing),
                    )
                save_filing(con, cik, filing, {**sections, "full_text": text})
                stored += 1
            result.loaded[ticker] = stored
            logger.info("%s: stored %d filings", ticker, stored)
        except Exception as exc:  # fault isolation
            logger.exception("%s: failed", ticker)
            result.failed[ticker] = str(exc)

    logger.info("Done: %d loaded, %d failed", len(result.loaded), len(result.failed))
    return result
