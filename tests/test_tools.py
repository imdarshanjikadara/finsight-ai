"""Tests for the agent's tools, on a small hand-made database."""

from datetime import date

import pytest

from finsight.agent.tools import Tool, execute_tool, financial_tools, get_financials
from finsight.data.database import replace_facts, save_company
from finsight.data.facts import FinancialFact


def fact(metric, value, end, start=None, unit="USD"):
    return FinancialFact(
        cik=1,
        metric=metric,
        tag="Tag",
        value=value,
        unit=unit,
        period_start=start,
        period_end=end,
        form="10-K",
        accession="A-1",
        filed=date(2025, 8, 1),
        fiscal_year=end.year,
        fiscal_period="FY",
    )


@pytest.fixture
def db(con):
    """A company with a June fiscal year end, like Microsoft."""
    save_company(con, 1, "Example Corp", "EXM")
    replace_facts(
        con,
        1,
        [
            fact("revenue", 200e9, date(2024, 6, 30), start=date(2023, 7, 1)),
            fact("revenue", 250e9, date(2025, 6, 30), start=date(2024, 7, 1)),
            fact("revenue", 70e9, date(2025, 3, 31), start=date(2025, 1, 1)),  # a quarter
            fact("total_assets", 500e9, date(2025, 6, 30)),  # fiscal year end
            fact("total_assets", 480e9, date(2025, 3, 31)),  # quarter end
            fact(
                "eps_diluted", 12.345, date(2025, 6, 30), start=date(2024, 7, 1), unit="USD/shares"
            ),
        ],
    )
    return con


def test_annual_values_oldest_first_in_millions(db):
    out = get_financials(db, "exm", "revenue")
    assert out["unit"] == "USD millions"
    assert [(r["fiscal_year"], r["value"]) for r in out["rows"]] == [
        (2024, 200000.0),
        (2025, 250000.0),
    ]
    assert out["rows"][1]["period_end"] == "2025-06-30"


def test_annual_balance_sheet_uses_fiscal_year_end_only(db):
    rows = get_financials(db, "EXM", "total_assets")["rows"]
    assert [r["period_end"] for r in rows] == ["2025-06-30"]
    assert rows[0]["period_start"] is None


def test_quarterly(db):
    assert [r["value"] for r in get_financials(db, "EXM", "revenue", "quarterly")["rows"]] == [
        70000.0
    ]
    assert len(get_financials(db, "EXM", "total_assets", "quarterly")["rows"]) == 2


def test_year_range(db):
    rows = get_financials(db, "EXM", "revenue", start_year=2025, end_year=2025)["rows"]
    assert [r["fiscal_year"] for r in rows] == [2025]


def test_eps_stays_per_share(db):
    out = get_financials(db, "EXM", "eps_diluted")
    assert out["unit"] == "USD per share"
    assert out["rows"][0]["value"] == 12.35


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ticker": "ZZZ", "metric": "revenue"},
        {"ticker": "EXM", "metric": "profit"},
        {"ticker": "EXM", "metric": "revenue", "period": "monthly"},
    ],
)
def test_bad_input_returns_an_error_not_an_exception(db, kwargs):
    assert "error" in get_financials(db, **kwargs)


def test_execute_tool_turns_problems_into_errors(db):
    tools = {t.name: t for t in financial_tools(db, ["EXM"])}
    assert "error" in execute_tool(tools, "no_such_tool", {})
    assert "error" in execute_tool(tools, "get_financials", {"ticker": "EXM"})  # metric missing
    assert execute_tool(tools, "get_financials", {"ticker": "EXM", "metric": "revenue"})["rows"]


def test_crashing_tool_becomes_an_error():
    def boom(**kwargs):
        raise RuntimeError("database is locked")

    tools = {"boom": Tool("boom", "fails", {"type": "object"}, boom)}
    assert "database is locked" in execute_tool(tools, "boom", {})["error"]
