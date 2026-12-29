"""Tests for the safe calculator, including expressions it must refuse."""

import pytest

from finsight.agent.calculator import evaluate


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("1 + 2 * 3", 7),
        ("(1 + 2) * 3", 9),
        ("-5 + 2", -3),
        ("(281724 - 245122) / 245122 * 100", 14.932156),
        ("((416161 / 365817) ** (1 / 4) - 1) * 100", 3.275992),  # a CAGR
        ("round(2 / 3, 2)", 0.67),
        ("max(1, 5, 3) + abs(-2) + sqrt(16)", 11),
    ],
)
def test_arithmetic(expression, expected):
    assert evaluate(expression) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    "attack",
    [
        "__import__('os').getcwd()",  # importing modules
        "open('secrets.txt')",  # functions not on the list
        "(1).__class__",  # attribute access
        "[1, 2][0]",  # lists and indexing
        "x + 1",  # variables
        "'a' * 3",  # strings
        "True + 1",  # booleans are not numbers here
        "lambda: 1",
    ],
)
def test_anything_but_arithmetic_is_refused(attack):
    with pytest.raises(ValueError):
        evaluate(attack)


def test_numbers_with_commas_get_a_helpful_message():
    with pytest.raises(ValueError, match="without thousands separators"):
        evaluate("281,724 - 245,122")


def test_huge_exponents_and_long_input_are_refused():
    with pytest.raises(ValueError):
        evaluate("10 ** 10 ** 10")
    with pytest.raises(ValueError):
        evaluate("1 + " * 200 + "1")


def test_division_by_zero_raises():
    with pytest.raises(ZeroDivisionError):
        evaluate("1 / 0")
