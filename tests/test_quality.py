"""Tests for data quality checks, using small hand-made databases."""

from datetime import date

from finsight.data.database import replace_facts, save_company
from finsight.data.facts import FinancialFact
from finsight.data.quality import (
    check_balance_sheet,
    check_fact_counts,
    check_negative_revenue,
    check_stale_data,
)


def fact(cik, metric, value, end=date(2024, 12, 31), start=None, tag="SomeTag"):
    return FinancialFact(
        cik=cik,
        metric=metric,
        tag=tag,
        value=value,
        unit="USD",
        period_start=start,
        period_end=end,
        form="10-K",
        accession="A-1",
        filed=date(2025, 2, 1),
        fiscal_year=2024,
        fiscal_period="FY",
    )


def load(con, cik, ticker, facts):
    save_company(con, cik=cik, name=ticker, ticker=ticker)
    replace_facts(con, cik, facts)


def test_flags_company_with_too_few_facts(con):
    many = [fact(1, "total_assets", 1, end=date(2000 + i, 12, 31)) for i in range(20)]
    load(con, 1, "BIG", many)
    load(con, 2, "BIG2", [fact(2, f.metric, f.value, f.period_end) for f in many])
    load(con, 3, "TINY", [fact(3, "total_assets", 1)])
    issues = check_fact_counts(con)
    assert [i.ticker for i in issues] == ["TINY"]


def test_flags_stale_company(con):
    load(con, 1, "OLD", [fact(1, "total_assets", 1, end=date(2020, 12, 31))])
    load(con, 2, "NEW", [fact(2, "total_assets", 1, end=date(2026, 6, 30))])
    issues = check_stale_data(con, today=date(2026, 12, 1))
    assert [i.ticker for i in issues] == ["OLD"]


def test_flags_balance_sheet_that_does_not_balance(con):
    load(
        con,
        1,
        "BAD",
        [
            fact(1, "total_assets", 1000),
            fact(1, "total_liabilities", 300),
            fact(1, "total_equity", 400),  # 300 + 400 != 1000
        ],
    )
    load(
        con,
        2,
        "GOOD",
        [
            fact(2, "total_assets", 1000),
            fact(2, "total_liabilities", 600),
            fact(2, "total_equity", 400),
        ],
    )
    assert [i.ticker for i in check_balance_sheet(con)] == ["BAD"]


def test_flags_negative_revenue(con):
    load(con, 1, "NEG", [fact(1, "revenue", -5, start=date(2024, 10, 1))])
    [issue] = check_negative_revenue(con)
    assert issue.ticker == "NEG"
    assert issue.severity == "error"
