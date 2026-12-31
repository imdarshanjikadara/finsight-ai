"""Tests for the agent's tools, on a small hand-made database."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from finsight.agent.sources import SourceLog
from finsight.agent.tools import (
    Tool,
    calculate,
    calculator_tools,
    execute_tool,
    filing_tools,
    financial_tools,
    get_financials,
    search_filings,
)
from finsight.data.database import replace_facts, save_company
from finsight.data.facts import FinancialFact
from finsight.rag.embeddings import normalize
from finsight.rag.search import ChunkIndex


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


def test_financials_get_a_citable_id_when_logged(db):
    log = SourceLog()
    assert get_financials(db, "EXM", "revenue", log=log)["source_id"] == "F1"
    assert "source_id" not in get_financials(db, "ZZZ", "revenue", log=log)  # errors get none
    assert len(log.tables) == 1


# --- search_filings -------------------------------------------------------------------------


class FakeEmbedder:
    def embed_query(self, text):
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)


@pytest.fixture
def index():
    metadata = pd.DataFrame(
        {
            "chunk_id": ["a", "b", "c"],
            "ticker": ["AAA", "AAA", "BBB"],
            "section": ["risk_factors", "mdna", "full_text"],
            "report_date": ["2025-12-31"] * 3,
            "heading": ["Risks", None, None],
            "text": [
                "header\nTariffs raise our costs.",
                "header\nRevenue grew.",
                "header\nTariffs.",
            ],
        }
    )
    vectors = normalize(np.array([[1, 0, 0], [0.9, 0.1, 0], [0.8, 0.2, 0]], dtype=np.float32))
    return ChunkIndex(metadata, vectors)


def search(index, log=None, **kwargs):
    return search_filings(index, FakeEmbedder(), log or SourceLog(), **kwargs)


def test_search_returns_numbered_passages_without_header(index):
    out = search(index, query="tariffs", tickers=["aaa"], k=2)
    assert [r["source_id"] for r in out["results"]] == ["S1", "S2"]
    assert out["results"][0]["text"] == "Tariffs raise our costs."
    assert {r["company"] for r in out["results"]} == {"AAA"}


def test_ids_continue_across_searches(index):
    log = SourceLog()
    search(index, log, query="tariffs", tickers=["AAA"], sections=["risk_factors"])
    second = search(index, log, query="tariffs", tickers=["BBB"])
    assert second["results"][0]["source_id"] == "S2"


def test_section_filter_with_no_match_suggests_retrying(index):
    out = search(index, query="tariffs", tickers=["BBB"], sections=["risk_factors"])
    assert out["results"] == []
    assert "fewer filters" in out["note"]


@pytest.mark.parametrize(
    "kwargs",
    [{"query": " "}, {"query": "x", "tickers": ["ZZZ"]}, {"query": "x", "sections": ["notes"]}],
)
def test_bad_search_input_returns_an_error(index, kwargs):
    assert "error" in search(index, **kwargs)


def test_k_is_capped(index):
    assert len(search(index, query="tariffs", k=100)["results"]) == 3


def test_filing_tool_runs_through_execute_tool(index):
    tools = {t.name: t for t in filing_tools(index, FakeEmbedder(), ["AAA", "BBB"], SourceLog())}
    assert execute_tool(tools, "search_filings", {"query": "tariffs"})["results"]


def test_years_sent_as_strings_are_accepted(db):
    rows = get_financials(db, "EXM", "revenue", start_year="2025", end_year="2025")["rows"]
    assert [r["fiscal_year"] for r in rows] == [2025]
    assert "error" in get_financials(db, "EXM", "revenue", start_year="last year")


# --- calculate -----------------------------------------------------------------------------


def test_calculate_returns_a_citable_result():
    log = SourceLog()
    out = calculate(log, "(250000 - 200000) / 200000 * 100")
    assert (out["result"], out["source_id"]) == (25.0, "C1")


def test_calculate_errors_are_results_and_get_no_id():
    log = SourceLog()
    assert "error" in calculate(log, "1 / 0")
    assert "error" in calculate(log, "__import__('os')")
    assert log.calculations == []


def test_calculator_tool_runs_through_execute_tool():
    tools = {t.name: t for t in calculator_tools(SourceLog())}
    assert execute_tool(tools, "calculate", {"expression": "2 + 2"})["result"] == 4.0


def test_a_repeated_passage_is_sent_only_once_per_question(index):
    log = SourceLog()
    first = search(index, log, query="tariffs", tickers=["BBB"])["results"][0]
    again = search(index, log, query="tariffs costs", tickers=["BBB"])["results"][0]
    assert first["text"] == "Tariffs."
    assert again == {"source_id": first["source_id"], "text": "(already shown above)"}
    log.start_turn()  # next question: the earlier text is no longer in the prompt
    assert search(index, log, query="tariffs", tickers=["BBB"])["results"][0] == first


def test_year_ending_in_early_january_belongs_to_the_year_before(con):
    """Johnson & Johnson's fiscal 2022 ended on 2023-01-01, and fiscal 2023 on 2023-12-31."""
    save_company(con, 1, "Example Corp", "EXM")
    replace_facts(
        con,
        1,
        [
            fact("revenue", 1e9, date(2023, 1, 1), start=date(2022, 1, 3)),
            fact("revenue", 2e9, date(2023, 12, 31), start=date(2023, 1, 2)),
        ],
    )
    rows = get_financials(con, "EXM", "revenue")["rows"]
    assert [r["fiscal_year"] for r in rows] == [2022, 2023]
    assert len(get_financials(con, "EXM", "revenue", start_year=2023)["rows"]) == 1


def test_result_says_when_older_data_was_left_out(con):
    save_company(con, 1, "Example Corp", "EXM")
    facts = [
        fact("revenue", y * 1e6, date(y, 12, 31), start=date(y, 1, 1)) for y in range(2014, 2026)
    ]
    replace_facts(con, 1, facts)
    out = get_financials(con, "EXM", "revenue")
    assert [r["fiscal_year"] for r in out["rows"]] == list(range(2016, 2026))
    assert "Older periods exist" in out["older_data"]
    assert "older_data" not in get_financials(con, "EXM", "revenue", start_year=2020)
