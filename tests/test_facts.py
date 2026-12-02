"""Tests for parsing and deduplicating SEC company facts."""

from datetime import date

import pytest

from finsight.data.facts import deduplicate, parse_company_facts

# A tiny, hand-made companyfacts response covering the tricky cases.
RAW = {
    "cik": 320193,
    "entityName": "Test Co",
    "facts": {
        "us-gaap": {
            "RevenueFromContractWithCustomerExcludingAssessedTax": {
                "units": {
                    "USD": [
                        # FY2024 revenue as first reported...
                        {
                            "start": "2023-10-01",
                            "end": "2024-09-28",
                            "val": 100,
                            "accn": "A-2024",
                            "fy": 2024,
                            "fp": "FY",
                            "form": "10-K",
                            "filed": "2024-11-01",
                        },
                        # ...and restated in next year's 10-K.
                        {
                            "start": "2023-10-01",
                            "end": "2024-09-28",
                            "val": 105,
                            "accn": "A-2025",
                            "fy": 2025,
                            "fp": "FY",
                            "form": "10-K",
                            "filed": "2025-10-31",
                        },
                        # A quarter, from a 10-Q.
                        {
                            "start": "2024-09-29",
                            "end": "2024-12-28",
                            "val": 30,
                            "accn": "Q-2025",
                            "fy": 2025,
                            "fp": "Q1",
                            "form": "10-Q",
                            "filed": "2025-01-31",
                        },
                        # An 8-K: not a 10-K or 10-Q, so it must be ignored.
                        {
                            "start": "2023-10-01",
                            "end": "2024-09-28",
                            "val": 999,
                            "accn": "E-2024",
                            "fy": 2024,
                            "fp": "FY",
                            "form": "8-K",
                            "filed": "2024-10-30",
                        },
                    ]
                }
            },
            # A lower-priority revenue tag for the same period: must lose.
            "Revenues": {
                "units": {
                    "USD": [
                        {
                            "start": "2023-10-01",
                            "end": "2024-09-28",
                            "val": 777,
                            "accn": "A-2024",
                            "fy": 2024,
                            "fp": "FY",
                            "form": "10-K",
                            "filed": "2024-11-01",
                        },
                    ]
                }
            },
            # A balance-sheet (instant) fact: it has no start date.
            "Assets": {
                "units": {
                    "USD": [
                        {
                            "end": "2024-09-28",
                            "val": 500,
                            "accn": "A-2024",
                            "fy": 2024,
                            "fp": "FY",
                            "form": "10-K",
                            "filed": "2024-11-01",
                        },
                    ]
                }
            },
        }
    },
}

FY2024_END = date(2024, 9, 28)


def annual_revenue(facts):
    return [f for f in facts if f.metric == "revenue" and f.period_type == "annual"]


def test_parse_skips_forms_other_than_10k_and_10q():
    facts = parse_company_facts(RAW)
    assert all(f.form in {"10-K", "10-Q"} for f in facts)
    assert 999 not in [f.value for f in facts]


def test_period_type_is_classified_from_dates():
    types = {f.value: f.period_type for f in parse_company_facts(RAW)}
    assert types[100] == "annual"
    assert types[30] == "quarter"
    assert types[500] == "instant"


def test_first_reported_policy_keeps_original_number():
    clean = deduplicate(parse_company_facts(RAW), policy="first_reported")
    [fy2024] = annual_revenue(clean)
    assert fy2024.value == 100
    assert fy2024.accession == "A-2024"


def test_latest_policy_keeps_restated_number():
    clean = deduplicate(parse_company_facts(RAW), policy="latest")
    [fy2024] = annual_revenue(clean)
    assert fy2024.value == 105
    assert fy2024.accession == "A-2025"


def test_preferred_tag_beats_fallback_tag():
    clean = deduplicate(parse_company_facts(RAW), policy="first_reported")
    [fy2024] = annual_revenue(clean)
    assert fy2024.tag == "RevenueFromContractWithCustomerExcludingAssessedTax"


def test_policy_must_be_chosen_explicitly():
    with pytest.raises(TypeError):
        deduplicate(parse_company_facts(RAW))  # no policy given
