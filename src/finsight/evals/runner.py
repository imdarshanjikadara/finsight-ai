"""Run gold questions through an agent, grade the answers and summarize the results."""

import csv
import json
import logging
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Literal

import duckdb
from pydantic import BaseModel, model_validator

from finsight.agent.agent import AgentResult
from finsight.agent.sources import SourceLog, check_citations
from finsight.agent.tools import get_financials
from finsight.evals.grading import Unit, has_expected_amount, is_refusal, wilson_interval

logger = logging.getLogger(__name__)

Category = Literal["lookup", "calculation", "unanswerable"]

CSV_METRICS = {
    "Total Revenue": "revenue",
    "Net Income": "net_income",
    "Total Assets": "total_assets",
    "Total Liabilities": "total_liabilities",
    "Cash Flow from Operating Activities": "operating_cash_flow",
}
CSV_TICKERS = {"Microsoft": "MSFT", "Tesla": "TSLA", "Apple": "AAPL"}


class GoldQuestion(BaseModel):
    """A question whose correct answer we know from outside the system."""

    id: str
    category: Category
    question: str
    expected: float | None = None  # None: the right answer is "I can't answer that"
    unit: Unit | None = None
    source: str  # where the expected answer comes from

    @model_validator(mode="after")
    def check_expected(self) -> "GoldQuestion":
        answerable = self.category != "unanswerable"
        if answerable != (self.expected is not None and self.unit is not None):
            raise ValueError(f"{self.id}: expected and unit don't fit category {self.category}")
        return self


class EvalRecord(BaseModel):
    """One graded answer."""

    id: str
    category: Category
    question: str
    expected: float | None
    passed: bool
    answer: str
    tools: list[str] = []
    invalid_citations: list[str] = []
    uncited: bool = False  # used tool data but cited nothing
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    error: str | None = None  # the run crashed: not the same as a wrong answer


def load_gold(path: Path) -> list[GoldQuestion]:
    lines = path.read_text(encoding="utf-8").splitlines()
    gold = [GoldQuestion.model_validate_json(line) for line in lines if line.strip()]
    ids = [g.id for g in gold]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate ids in {path}")
    return gold


def grade(gold: GoldQuestion, answer: str) -> bool:
    if gold.expected is None:
        return is_refusal(answer)
    return has_expected_amount(answer, gold.expected, gold.unit)


def run_eval(
    gold: Iterable[GoldQuestion], ask: Callable[[str], AgentResult], log: SourceLog
) -> Iterator[EvalRecord]:
    """Grade one question at a time, so results can be shown and saved as they arrive."""
    for g in gold:
        log.clear()  # each question starts with no sources, like a fresh run
        base = {
            "id": g.id,
            "category": g.category,
            "question": g.question,
            "expected": g.expected,
        }
        start = time.perf_counter()
        try:
            result = ask(g.question)
        except Exception as exc:  # e.g. a network error: record it and go on
            logger.debug("Question %s failed", g.id, exc_info=True)
            yield EvalRecord(**base, passed=False, answer="", error=f"{type(exc).__name__}: {exc}")
            continue
        valid, invalid = check_citations(result.answer, log)
        yield EvalRecord(
            **base,
            passed=result.finished and grade(g, result.answer),
            answer=result.answer,
            tools=[call.name for call in result.tool_calls],
            invalid_citations=invalid,
            uncited=bool(result.tool_calls) and not valid,
            steps=result.steps,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            seconds=round(time.perf_counter() - start, 2),
        )


def summarize(records: list[EvalRecord]) -> str:
    """Pass rates by category (crashed runs are listed separately), citations and speed."""
    graded = [r for r in records if r.error is None]
    lines = [f"{'category':<14} {'passed':>8} {'rate':>6}   95% interval"]
    for category in ("lookup", "calculation", "unanswerable", "all"):
        group = [r for r in graded if category in ("all", r.category)]
        if not group:
            continue
        passed = sum(r.passed for r in group)
        low, high = wilson_interval(passed, len(group))
        score = f"{passed}/{len(group)}"
        lines.append(
            f"{category:<14} {score:>8} {passed / len(group):>6.0%}   {low:.0%} to {high:.0%}"
        )
    if graded:
        seconds = sorted(r.seconds for r in graded)
        lines += [
            "",
            f"Answers citing an id that doesn't exist: "
            f"{sum(bool(r.invalid_citations) for r in graded)}",
            f"Answers using tools but citing nothing:  {sum(r.uncited for r in graded)}",
            f"Seconds per question: median {seconds[len(seconds) // 2]}, slowest {seconds[-1]}",
        ]
    crashed = [r for r in records if r.error]
    if crashed:
        lines += ["", f"Not graded, the run crashed: {', '.join(r.id for r in crashed)}"]
    return "\n".join(lines)


def check_gold_facts(con: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    """Compare the hand-pulled 10-K figures with the database. Returns the differences.

    No model involved: this tells data problems apart from agent problems.
    """
    problems = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            ticker, year = CSV_TICKERS[row["Company"]], int(row["Year"])
            for column, metric in CSV_METRICS.items():
                expected = float(row[column])
                rows = get_financials(con, ticker, metric, start_year=year, end_year=year).get(
                    "rows", []
                )
                found = [r["value"] for r in rows]
                if found != [expected]:
                    problems.append(
                        f"{ticker} {year} {metric}: 10-K says {expected:,.0f}, database has {found}"
                    )
    return problems


def save_record(path: Path, record: EvalRecord) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record.model_dump(), ensure_ascii=False) + "\n")
