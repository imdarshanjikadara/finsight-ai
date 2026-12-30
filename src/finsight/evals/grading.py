"""Grade answers with plain code: is the right number there, or did it refuse when it should?"""

import math
import re
from typing import Literal

Unit = Literal["usd_millions", "percent"]

TO_MILLIONS = {"trillion": 1e6, "billion": 1e3, "million": 1.0}
PERCENT_TOLERANCE = 0.1  # percentage points: 14.93 may be written as 15
MONEY_TOLERANCE = 0.005  # relative: $281,724 million may be written as $281.7 billion

NOT_AMOUNTS = re.compile(r"\[[SFC\d,\s]+\]|\b\d{4}-\d{2}-\d{2}\b")  # citations and dates
NUMBER = re.compile(
    r"(?P<sign>(?<!\w)[-\u2212](?=[$\d]))?"
    r"(?P<currency>\$|USD\s?)?"
    r"(?P<number>\d[\d,]*(?:\.\d+)?)"
    r"(?:\s*(?P<unit>%|percent|trillion|billion|million))?",
    re.IGNORECASE,
)
DECLINE = re.compile(
    r"\b(decreas|declin|fell|drop|shr[aiu]nk|lower|down|negative|reduc|contract(ed|ion))",
    re.IGNORECASE,
)
REFUSAL = re.compile(
    r"\b(cannot|can't|can ?not|unable|not available|unavailable|not (?:contain|include|provide|"
    r"cover|have|found|disclosed)|(?:do|does|did)(?: not|n't)|isn't|aren't|no (?:data|information|"
    r"record|results?)|outside|only covers?|missing)\b",
    re.IGNORECASE,
)


def extract_amounts(text: str, unit: Unit) -> list[float]:
    """Every amount of this kind in the text. Dollar amounts are converted to millions."""
    amounts = []
    for m in NUMBER.finditer(NOT_AMOUNTS.sub(" ", text)):
        value = float(m["number"].replace(",", ""))
        value = -value if m["sign"] else value
        word = (m["unit"] or "").lower()
        if unit == "percent" and word in ("%", "percent"):
            amounts.append(value)
        elif unit == "usd_millions" and word in TO_MILLIONS:
            amounts.append(value * TO_MILLIONS[word])
        elif unit == "usd_millions" and m["currency"] and not word:
            amounts += [value, value / 1e6]  # "in millions" may be stated elsewhere, or not at all
    return amounts


def has_expected_amount(answer: str, expected: float, unit: Unit) -> bool:
    """True if the answer contains the expected amount, with the right direction.

    Limitation: it doesn't know WHICH number is the answer. A reply that lists many years
    passes if one of them is right. That's why passes need spot checks, not only failures.
    """
    tolerance = PERCENT_TOLERANCE if unit == "percent" else abs(expected) * MONEY_TOLERANCE
    for amount in extract_amounts(answer, unit):
        if math.isclose(amount, expected, rel_tol=0, abs_tol=tolerance):
            return True
        # "decreased by 2.93%" is a correct way to say -2.93%
        if expected < 0 and math.isclose(-amount, expected, rel_tol=0, abs_tol=tolerance):
            return bool(DECLINE.search(answer))
    return False


def is_refusal(answer: str) -> bool:
    """True if the answer says the information isn't there. A rough check of the wording only."""
    return bool(REFUSAL.search(answer.replace("\u2019", "'")))


def wilson_interval(passed: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% confidence interval of a pass rate: how far luck alone could move it."""
    if total == 0:
        return 0.0, 1.0
    p = passed / total
    centre = p + z * z / (2 * total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return max(0.0, (centre - margin) / scale), min(1.0, (centre + margin) / scale)
