"""Turn raw SEC companyfacts JSON into clean, tidy financial facts."""

from dataclasses import dataclass
from datetime import date
from typing import Literal

# Our metric names -> the XBRL tags that can report them, best tag first.
# Fallback tags must mean (nearly) the same thing; the stored tag records which one was used.
METRIC_TAGS: dict[str, list[str]] = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenuesNetOfInterestExpense",  # banks: net revenue
    ],
    "net_income": [
        "NetIncomeLoss",
        "ProfitLoss",  # includes noncontrolling interest
    ],
    "operating_income": ["OperatingIncomeLoss"],
    "total_assets": ["Assets"],
    "total_liabilities": ["Liabilities"],
    "total_liabilities_and_equity": ["LiabilitiesAndStockholdersEquity"],
    "stockholders_equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
    "total_equity": [  # including noncontrolling interest; used to derive liabilities
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        "StockholdersEquity",
    ],
    "cash_and_equivalents": [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashAndDueFromBanks",  # banks
    ],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "eps_diluted": ["EarningsPerShareDiluted"],
}

# Only annual and quarterly reports (and their amendments).
ALLOWED_FORMS = {"10-K", "10-K/A", "10-Q", "10-Q/A"}

# Lower number = preferred tag, ranked separately for each metric,
# because the same tag can serve more than one metric.
TAG_RANK = {
    (metric, tag): rank for metric, tags in METRIC_TAGS.items() for rank, tag in enumerate(tags)
}

Policy = Literal["first_reported", "latest"]


@dataclass(frozen=True)
class FinancialFact:
    """One reported number, with what it measures, when, and where it came from."""

    cik: int
    metric: str  # our name, e.g. "revenue"
    tag: str  # the XBRL tag it came from
    value: float  # raw value: dollars, or dollars per share for EPS
    unit: str  # e.g. "USD" or "USD/shares"
    period_start: date | None  # None for instant facts (balance sheet)
    period_end: date
    form: str  # e.g. "10-K"
    accession: str  # the filing's unique ID
    filed: date
    fiscal_year: int | None  # describes the FILING, not the period (see Lesson 1.1)
    fiscal_period: str | None

    @property
    def duration_days(self) -> int | None:
        if self.period_start is None:
            return None
        return (self.period_end - self.period_start).days

    @property
    def period_type(self) -> str:
        """Classify the period by its dates, never by the fy/fp labels."""
        days = self.duration_days
        if days is None:
            return "instant"
        if 80 <= days <= 100:
            return "quarter"
        if 350 <= days <= 380:
            return "annual"
        return "year_to_date"  # e.g. the 6- or 9-month figures in a 10-Q


def parse_company_facts(raw: dict) -> list[FinancialFact]:
    """Extract every fact for our metrics from a companyfacts JSON response."""
    cik = int(raw["cik"])
    us_gaap = raw.get("facts", {}).get("us-gaap", {})
    facts = []

    for metric, tags in METRIC_TAGS.items():
        for tag in tags:
            concept = us_gaap.get(tag)
            if concept is None:  # this company doesn't use this tag
                continue
            for unit, entries in concept["units"].items():
                for entry in entries:
                    if entry.get("form") not in ALLOWED_FORMS:
                        continue
                    facts.append(
                        FinancialFact(
                            cik=cik,
                            metric=metric,
                            tag=tag,
                            value=float(entry["val"]),
                            unit=unit,
                            period_start=(
                                date.fromisoformat(entry["start"]) if "start" in entry else None
                            ),
                            period_end=date.fromisoformat(entry["end"]),
                            form=entry["form"],
                            accession=entry["accn"],
                            filed=date.fromisoformat(entry["filed"]),
                            fiscal_year=entry.get("fy"),
                            fiscal_period=entry.get("fp"),
                        )
                    )
    return facts


def _is_better(candidate: FinancialFact, current: FinancialFact, policy: Policy) -> bool:
    """Decide whether `candidate` should replace `current` for the same period."""
    candidate_rank = TAG_RANK[(candidate.metric, candidate.tag)]
    current_rank = TAG_RANK[(current.metric, current.tag)]
    # 1. A preferred tag always wins.
    if candidate_rank != current_rank:
        return candidate_rank < current_rank
    # 2. Same tag: the policy decides between earlier and later filings.
    if policy == "latest":
        return candidate.filed > current.filed
    return candidate.filed < current.filed


def deduplicate(facts: list[FinancialFact], policy: Policy) -> list[FinancialFact]:
    """Keep one fact per company, metric, period and unit, chosen by `policy`."""
    best: dict[tuple, FinancialFact] = {}
    for fact in facts:
        key = (fact.cik, fact.metric, fact.period_start, fact.period_end, fact.unit)
        current = best.get(key)
        if current is None or _is_better(fact, current, policy):
            best[key] = fact
    return sorted(
        best.values(),
        key=lambda f: (f.cik, f.metric, f.period_end, f.period_start or date.min),
    )
