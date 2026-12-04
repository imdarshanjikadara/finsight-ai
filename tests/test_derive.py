"""Tests for derived facts."""

from datetime import date

from finsight.data.derive import derive_q4, derive_total_liabilities
from finsight.data.facts import FinancialFact


def fact(metric, value, start, end, tag="SomeTag"):

    return FinancialFact(
        cik=1,
        metric=metric,
        tag=tag,
        value=value,
        unit="USD",
        period_start=start,
        period_end=end,
        form="10-K",
        accession="A-1",
        filed=date(2024, 11, 1),
        fiscal_year=2024,
        fiscal_period="FY",
    )


ANNUAL = fact("revenue", 100, date(2023, 10, 1), date(2024, 9, 28))
NINE_MONTHS = fact("revenue", 70, date(2023, 10, 1), date(2024, 6, 29))


def test_q4_is_annual_minus_nine_months():
    [q4] = derive_q4([ANNUAL, NINE_MONTHS])
    assert q4.value == 30
    assert q4.period_start == date(2024, 6, 30)
    assert q4.period_type == "quarter"
    assert q4.tag.startswith("derived:")
    assert q4.accession == ANNUAL.accession  # provenance kept


def test_no_q4_without_nine_month_figure():
    assert derive_q4([ANNUAL]) == []


def test_eps_q4_is_never_derived():
    eps_annual = fact("eps_diluted", 6.0, date(2023, 10, 1), date(2024, 9, 28))
    eps_nine = fact("eps_diluted", 4.5, date(2023, 10, 1), date(2024, 6, 29))
    assert derive_q4([eps_annual, eps_nine]) == []


END = date(2024, 12, 31)
TOTAL = fact("total_liabilities_and_equity", 500, None, END)
EQUITY = fact("total_equity", 200, None, END)


def test_total_liabilities_derived_when_missing():
    [liabilities] = derive_total_liabilities([TOTAL, EQUITY])
    assert liabilities.metric == "total_liabilities"
    assert liabilities.value == 300


def test_reported_liabilities_are_never_overwritten():
    reported = fact("total_liabilities", 290, None, END)
    assert derive_total_liabilities([TOTAL, EQUITY, reported]) == []


def test_no_q4_when_annual_and_nine_months_use_different_tags():
    nine_other_tag = fact("revenue", 70, date(2023, 10, 1), date(2024, 6, 29), tag="OtherTag")
    assert derive_q4([ANNUAL, nine_other_tag]) == []
