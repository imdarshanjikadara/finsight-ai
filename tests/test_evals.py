"""Tests for running an evaluation, with a scripted agent instead of a model."""

from datetime import date

import pytest
from pydantic import ValidationError

from finsight.agent.agent import AgentResult, ToolCallRecord
from finsight.agent.sources import SourceLog
from finsight.config import PROJECT_ROOT
from finsight.data.database import replace_facts, save_company
from finsight.data.facts import FinancialFact
from finsight.evals.runner import (
    GoldQuestion,
    check_gold_facts,
    load_gold,
    run_eval,
    summarize,
)


def question(id="q1", category="lookup", expected=100.0, unit="usd_millions"):
    return GoldQuestion(
        id=id, category=category, question="Q?", expected=expected, unit=unit, source="test"
    )


def run_one(gold, ask, log=None):
    return next(run_eval([gold], ask, log or SourceLog()))


def test_the_real_gold_file_is_valid():
    gold = load_gold(PROJECT_ROOT / "evals" / "gold.jsonl")
    assert len(gold) == 40
    assert {g.category for g in gold} == {"lookup", "calculation", "unanswerable"}


def test_a_question_without_an_answer_must_be_marked_unanswerable():
    with pytest.raises(ValidationError):
        question(expected=None, unit=None)
    with pytest.raises(ValidationError):
        question(category="unanswerable")


def test_right_wrong_and_unfinished_answers():
    assert run_one(question(), lambda q: AgentResult("It was $100 million.")).passed
    assert not run_one(question(), lambda q: AgentResult("It was $90 million.")).passed
    stopped = AgentResult("Stopped at $100 million.", finished=False)
    assert not run_one(question(), lambda q: stopped).passed


def test_unanswerable_questions_pass_only_with_a_refusal():
    gold = question(category="unanswerable", expected=None, unit=None)
    assert run_one(gold, lambda q: AgentResult("That is not available.")).passed
    assert not run_one(gold, lambda q: AgentResult("It was $5 million.")).passed


def test_a_crash_is_recorded_and_does_not_stop_the_run():
    def ask(q):
        raise ConnectionError("offline")

    records = list(run_eval([question("a"), question("b")], ask, SourceLog()))
    assert [r.error for r in records] == ["ConnectionError: offline"] * 2
    assert "Not graded, the run crashed: a, b" in summarize(records)


def test_sources_of_earlier_questions_do_not_count():
    log = SourceLog()

    def first(q):
        log.add_table({"ticker": "A"})
        return AgentResult("$100 million [F1].", [ToolCallRecord("t", {}, {})])

    assert run_one(question(), first, log).invalid_citations == []
    again = run_one(question(), lambda q: AgentResult("$100 million [F1]."), log)
    assert again.invalid_citations == ["F1"]


def test_summary_shows_each_category_and_the_total():
    ask = {"a": "$100 million", "b": "$1 million"}
    gold = [question("a"), question("b")]
    answers = iter(ask.values())
    text = summarize(list(run_eval(gold, lambda q: AgentResult(next(answers)), SourceLog())))
    assert "lookup" in text and "1/2" in text and "50%" in text
    assert "calculation" not in text


def test_data_check_reports_differences(con, tmp_path):
    save_company(con, 1, "MICROSOFT CORP", "MSFT")
    values = {
        "revenue": 100e6,
        "net_income": 10e6,
        "total_assets": 500e6,
        "total_liabilities": 200e6,
    }  # operating cash flow is missing
    facts = [
        FinancialFact(
            cik=1, metric=metric, tag="T", value=value, unit="USD", form="10-K",
            accession="A-1", filed=date(2025, 8, 1), fiscal_year=2025, fiscal_period="FY",
            period_start=None if metric.startswith("total") else date(2024, 7, 1),
            period_end=date(2025, 6, 30),
        )
        for metric, value in values.items()
    ]  # fmt: skip
    replace_facts(con, 1, facts)
    path = tmp_path / "facts.csv"
    path.write_text(
        "Company,Year,Total Revenue,Net Income,Total Assets,Total Liabilities,"
        "Cash Flow from Operating Activities\nMicrosoft,2025,100,11,500,200,50\n"
    )
    problems = check_gold_facts(con, path)
    assert problems == [
        "MSFT 2025 net_income: 10-K says 11, database has [10.0]",
        "MSFT 2025 operating_cash_flow: 10-K says 50, database has []",
    ]
