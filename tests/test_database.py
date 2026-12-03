"""Tests for DuckDB storage, using a temporary in-memory database."""

from datetime import date

import pytest

from finsight.data.database import connect, query, replace_facts, save_company
from finsight.data.facts import FinancialFact


def make_fact(metric="revenue", value=100.0, start=date(2023, 10, 1), cik=1):
    return FinancialFact(
        cik=cik,
        metric=metric,
        tag="SomeTag",
        value=value,
        unit="USD",
        period_start=start,
        period_end=date(2024, 9, 28),
        form="10-K",
        accession="A-1",
        filed=date(2024, 11, 1),
        fiscal_year=2024,
        fiscal_period="FY",
    )


@pytest.fixture
def con():
    """A fresh, empty database for each test, deleted afterwards."""
    connection = connect(":memory:")
    yield connection  # the test runs here
    connection.close()  # teardown: runs after the test, even if it failed


def test_stores_facts_with_period_type(con):
    replace_facts(con, 1, [make_fact(), make_fact(metric="total_assets", value=500, start=None)])
    df = query(con, "SELECT metric, period_type FROM facts ORDER BY metric")
    assert df["metric"].tolist() == ["revenue", "total_assets"]
    assert df["period_type"].tolist() == ["annual", "instant"]


def test_loading_twice_does_not_duplicate(con):
    for _ in range(2):
        replace_facts(con, 1, [make_fact()])
    assert query(con, "SELECT COUNT(*) AS n FROM facts")["n"][0] == 1


def test_reload_replaces_old_values(con):
    replace_facts(con, 1, [make_fact(value=100)])
    replace_facts(con, 1, [make_fact(value=105)])
    assert query(con, "SELECT value FROM facts")["value"].tolist() == [105]


def test_rejects_facts_for_a_different_company(con):
    with pytest.raises(ValueError):
        replace_facts(con, 1, [make_fact(cik=2)])


def test_save_company_updates_existing_row(con):
    save_company(con, cik=1, name="Old Name")
    save_company(con, cik=1, name="New Name", ticker="NEW")
    df = query(con, "SELECT name, ticker FROM companies")
    assert len(df) == 1
    assert df["name"][0] == "New Name"
