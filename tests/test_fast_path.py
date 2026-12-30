"""Tests for the rule-based fast path: what it answers and, above all, what it must refuse."""

from datetime import date

import pytest

from finsight.agent.fast_path import COMPANIES, fast_answer, parse_lookup
from finsight.agent.sources import SourceLog
from finsight.data.database import replace_facts, save_company
from finsight.data.facts import FinancialFact
from finsight.data.pipeline import DEFAULT_TICKERS


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What was Microsoft's revenue in fiscal 2025?", ("MSFT", "revenue", 2025)),
        ("what is apple net income for FY2024", ("AAPL", "net income", 2024)),
        ("NVDA total assets 2025", ("NVDA", "total assets", 2025)),
        ("How much was McDonald\u2019s total revenue in 2023?", ("MCD", "total revenue", 2023)),
        ("Show me JPMorgan Chase's diluted EPS in FY 2025", ("JPM", "diluted eps", 2025)),
    ],
)
def test_simple_lookups_are_recognized(question, expected):
    assert parse_lookup(question) == expected


@pytest.mark.parametrize(
    "question",
    [
        "How much did Microsoft's revenue grow in fiscal 2025?",  # a calculation
        "What was Microsoft's revenue in fiscal 2025, and why?",  # needs an explanation
        "What was Microsoft's cloud revenue in fiscal 2025?",  # a segment, not the total
        "What was Microsoft's revenue in Q3 2025?",  # a quarter
        "What was Microsoft's revenue per employee in 2025?",
        "What was Microsoft's profit in 2025?",  # which profit?
        "What was Microsoft and Apple's revenue in 2025?",
        "What was its revenue in 2025?",  # depends on the conversation
        "What was Netflix's revenue in 2025?",  # not one of our companies
        "What was Microsoft's revenue?",  # which year?
    ],
)
def test_everything_else_goes_to_the_agent(question):
    assert parse_lookup(question) is None


def test_every_company_has_a_name():
    assert set(COMPANIES.values()) == set(DEFAULT_TICKERS)


def fact(metric, value, end):
    return FinancialFact(
        cik=1, metric=metric, tag="T", value=value, unit="USD", form="10-K", accession="A-1",
        period_start=date(end.year - 1, end.month, end.day), period_end=end,
        filed=date(2025, 8, 1), fiscal_year=end.year, fiscal_period="FY",
    )  # fmt: skip


@pytest.fixture
def db(con):
    save_company(con, 1, "MICROSOFT CORP", "MSFT")
    replace_facts(
        con,
        1,
        [
            fact("revenue", 281724e6, date(2025, 6, 30)),
            fact("operating_income", -5e6, date(2025, 6, 30)),
            fact("eps_diluted", 13.64, date(2025, 6, 30)),
        ],
    )
    return con


def test_answer_has_the_value_period_and_a_real_citation(db):
    log = SourceLog()
    answer = fast_answer(db, log, "What was Microsoft's revenue in fiscal 2025?")
    assert answer == (
        "MICROSOFT CORP (MSFT) revenue for fiscal 2025 (period ended 2025-06-30): "
        "$281,724 million [F1]."
    )
    assert log.get("F1")["metric"] == "revenue"


def test_losses_and_per_share_values_are_formatted(db):
    assert "-$5 million" in fast_answer(db, SourceLog(), "Microsoft operating income 2025")
    assert "$13.64 per share" in fast_answer(db, SourceLog(), "Microsoft diluted EPS 2025")


def test_missing_data_goes_to_the_agent_and_uses_no_source_id(db):
    log = SourceLog()
    assert fast_answer(db, log, "What was Microsoft's revenue in fiscal 2030?") is None
    assert log.tables == []
