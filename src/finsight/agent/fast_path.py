"""Answer the simplest questions with rules: no model call, no cost, always the same answer.

The rules are deliberately strict. They must match the WHOLE question, so anything longer or
unusual falls through to the agent. A missed match costs a little money; a wrong match gives a
wrong answer.
"""

import re

import duckdb

from finsight.agent.sources import SourceLog
from finsight.agent.tools import get_financials

COMPANIES: dict[str, str] = {
    "apple": "AAPL",
    "microsoft": "MSFT",
    "alphabet": "GOOGL",
    "google": "GOOGL",
    "amazon": "AMZN",
    "meta": "META",
    "nvidia": "NVDA",
    "tesla": "TSLA",
    "jpmorgan": "JPM",
    "jpmorgan chase": "JPM",
    "bank of america": "BAC",
    "goldman sachs": "GS",
    "visa": "V",
    "mastercard": "MA",
    "johnson & johnson": "JNJ",
    "unitedhealth": "UNH",
    "pfizer": "PFE",
    "eli lilly": "LLY",
    "walmart": "WMT",
    "costco": "COST",
    "coca-cola": "KO",
    "pepsico": "PEP",
    "mcdonald": "MCD",  # "mcdonald's": the possessive is matched separately
    "nike": "NKE",
    "exxonmobil": "XOM",
    "exxon mobil": "XOM",
    "chevron": "CVX",
    "caterpillar": "CAT",
    "boeing": "BA",
}
COMPANIES |= {ticker.lower(): ticker for ticker in set(COMPANIES.values())}

# Only unambiguous names. "profit" or "sales" could mean several things: leave them to the agent.
METRIC_NAMES: dict[str, tuple[str, str]] = {
    "revenue": ("revenue", "revenue"),
    "total revenue": ("revenue", "revenue"),
    "net income": ("net_income", "net income"),
    "operating income": ("operating_income", "operating income"),
    "operating cash flow": ("operating_cash_flow", "operating cash flow"),
    "total assets": ("total_assets", "total assets"),
    "total liabilities": ("total_liabilities", "total liabilities"),
    "diluted eps": ("eps_diluted", "diluted EPS"),
    "diluted earnings per share": ("eps_diluted", "diluted EPS"),
}


def _any_of(names) -> str:
    return "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))


QUESTION = re.compile(
    r"(?:(?:what|how much) (?:was|is|were|are) |show me |give me )?(?:the )?"
    rf"(?P<company>{_any_of(COMPANIES)})(?:'s|')? "
    rf"(?P<metric>{_any_of(METRIC_NAMES)}) "
    r"(?:in |for )?(?:the )?(?:fiscal year |fiscal |fy ?|year )?(?P<year>20\d\d)"
)


def parse_lookup(question: str) -> tuple[str, str, int] | None:
    """(ticker, metric name, year) if the whole question is a simple lookup, else None."""
    text = " ".join(question.lower().replace("\u2019", "'").split()).rstrip(" ?.!")
    match = QUESTION.fullmatch(text)
    if match is None:
        return None
    return COMPANIES[match["company"]], match["metric"], int(match["year"])


def fast_answer(con: duckdb.DuckDBPyConnection, log: SourceLog, question: str) -> str | None:
    """A complete cited answer, or None to let the agent handle the question."""
    lookup = parse_lookup(question)
    if lookup is None:
        return None
    ticker, name, year = lookup
    metric, label = METRIC_NAMES[name]
    args = {"ticker": ticker, "metric": metric, "start_year": year, "end_year": year}
    if len(get_financials(con, **args).get("rows", [])) != 1:
        return None  # no data, or more than one candidate: not a simple case

    data = get_financials(con, **args, log=log)
    row = data["rows"][0]
    value = row["value"]
    sign = "-" if value < 0 else ""
    amount = (
        f"{sign}${abs(value):,.2f} per share"
        if metric == "eps_diluted"
        else f"{sign}${abs(value):,.0f} million"
    )
    return (
        f"{data['company']} ({ticker}) {label} for fiscal {year} "
        f"(period ended {row['period_end']}): {amount} [{data['source_id']}]."
    )
