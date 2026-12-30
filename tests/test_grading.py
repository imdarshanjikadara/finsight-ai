"""Tests for the grader. A wrong grader makes every result wrong, so it needs tests of its own."""

import pytest

from finsight.evals.grading import (
    extract_amounts,
    has_expected_amount,
    is_refusal,
    wilson_interval,
)


@pytest.mark.parametrize(
    "answer",
    [
        "Revenue was $281,724 million [F1].",
        "Revenue was USD 281,724 million.",
        "Revenue was $281.7 billion.",
        "Revenue was $0.2817 trillion.",
        "Revenue (in millions): $281,724",
        "Revenue was $281,724,000,000.",
    ],
)
def test_the_same_amount_in_different_forms_passes(answer):
    assert has_expected_amount(answer, 281724, "usd_millions")


@pytest.mark.parametrize(
    "answer",
    [
        "Revenue was $245,122 million.",  # another year
        "Revenue was $281,724 billion.",  # wrong unit, 1000 times too big
        "Revenue grew 15%.",
        "I could not find revenue for 281724.",  # not an amount of money
        "",
    ],
)
def test_wrong_amounts_fail(answer):
    assert not has_expected_amount(answer, 281724, "usd_millions")


def test_percentages_allow_rounding_but_not_other_numbers():
    assert has_expected_amount("It grew about 15% [C1].", 14.93, "percent")
    assert has_expected_amount("9.23 percentage points higher", 9.231, "percent")
    assert not has_expected_amount("It grew 14.5%.", 14.93, "percent")
    assert not has_expected_amount("Revenue was $14.93 million.", 14.93, "percent")


@pytest.mark.parametrize(
    ("answer", "ok"),
    [
        ("The change was -2.93%.", True),
        ("The change was \u22122.93%.", True),  # a typographic minus sign
        ("Revenue decreased by 2.93%.", True),
        ("Revenue fell 2.93%.", True),
        ("Revenue grew by 2.93%.", False),  # right number, wrong direction
    ],
)
def test_direction_matters(answer, ok):
    assert has_expected_amount(answer, -2.9307, "percent") is ok


def test_a_negative_number_is_not_accepted_for_a_positive_one():
    assert not has_expected_amount("The change was -15%.", 15.0, "percent")


def test_citations_and_dates_are_not_amounts():
    assert extract_amounts("On 2025-06-30 [F1][S2, C3] it was $5 million.", "usd_millions") == [5]


@pytest.mark.parametrize(
    ("answer", "refused"),
    [
        ("Financial data for fiscal 2030 is not available.", True),
        ("I can\u2019t provide live share prices.", True),
        ("The available data only covers up to fiscal 2025.", True),
        ("Netflix's revenue in fiscal 2025 was $45 billion.", False),
    ],
)
def test_refusals(answer, refused):
    assert is_refusal(answer) is refused


def test_wilson_interval_narrows_with_more_questions():
    low, high = wilson_interval(9, 10)
    assert (round(low, 2), round(high, 2)) == (0.60, 0.98)
    low, high = wilson_interval(90, 100)
    assert (round(low, 2), round(high, 2)) == (0.83, 0.94)
    assert wilson_interval(0, 0) == (0.0, 1.0)
