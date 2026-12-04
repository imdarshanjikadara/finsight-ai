"""Derived facts: numbers calculated from reported ones, with clear provenance.

Rules: derived facts are labelled with a tag starting "derived:", keep the source
filing's accession number, and never replace a reported value.
"""

from dataclasses import replace
from datetime import timedelta

from finsight.data.facts import FinancialFact

# Flow metrics are additive: Q1 + Q2 + Q3 + Q4 = full year.
# EPS is NOT additive (the share count changes), so it is deliberately excluded.
Q4_METRICS = {"revenue", "net_income", "operating_income", "operating_cash_flow"}


def derive_q4(facts: list[FinancialFact]) -> list[FinancialFact]:
    """Q4 = full year - first nine months (companies don't file a Q4 10-Q)."""
    nine_months = {
        (f.cik, f.metric, f.unit, f.period_start, f.tag): f
        for f in facts
        if f.metric in Q4_METRICS
        and f.period_type == "year_to_date"
        and 260 <= f.duration_days <= 285
    }
    derived = []
    for annual in facts:
        if annual.metric not in Q4_METRICS or annual.period_type != "annual":
            continue
        nine = nine_months.get(
            (annual.cik, annual.metric, annual.unit, annual.period_start, annual.tag)
        )
        if nine is None:
            continue
        derived.append(
            replace(
                annual,
                tag=f"derived:Q4 = annual {annual.tag} - nine months",
                value=annual.value - nine.value,
                period_start=nine.period_end + timedelta(days=1),
                fiscal_period="Q4",
            )
        )
    return derived


def derive_total_liabilities(facts: list[FinancialFact]) -> list[FinancialFact]:
    """Total liabilities = (liabilities + equity) - total equity, where not reported."""
    instants = {
        (f.cik, f.metric, f.period_end): f
        for f in facts
        if f.period_type == "instant" and f.unit == "USD"
    }
    derived = []
    for (cik, metric, end), total in instants.items():
        if metric != "total_liabilities_and_equity":
            continue
        if (cik, "total_liabilities", end) in instants:
            continue  # reported value exists: never overwrite it
        equity = instants.get((cik, "total_equity", end))
        if equity is None:
            continue
        derived.append(
            replace(
                total,
                metric="total_liabilities",
                tag="derived:LiabilitiesAndStockholdersEquity - total equity",
                value=total.value - equity.value,
            )
        )
    return derived


def add_derived_facts(facts: list[FinancialFact]) -> list[FinancialFact]:
    """Return the reported facts plus every fact we can derive from them."""
    return facts + derive_q4(facts) + derive_total_liabilities(facts)
