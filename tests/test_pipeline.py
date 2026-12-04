"""Tests for the ingestion pipeline, using a fake SEC client."""

from finsight.data.database import query
from finsight.data.pipeline import run_pipeline, run_text_pipeline


class FakeSECClient:
    """Has the same methods as SECClient, but returns prepared data."""

    def __init__(self, facts_by_cik: dict[int, dict]):
        self.facts_by_cik = facts_by_cik
        self.downloads = 0

    def company_tickers(self) -> dict:
        return {
            "0": {"cik_str": 1, "ticker": "GOOD", "title": "Good Co"},
            "1": {"cik_str": 2, "ticker": "BAD", "title": "Bad Co"},
        }

    def company_facts(self, cik: int) -> dict:
        if cik not in self.facts_by_cik:
            raise RuntimeError("SEC is down")
        return self.facts_by_cik[cik]

    def submissions(self, cik: int) -> dict:
        return {
            "cik": str(cik),
            "name": f"Company {cik}",
            "filings": {
                "recent": {
                    "accessionNumber": [f"{cik}-25-1"],
                    "form": ["10-K"],
                    "filingDate": ["2025-02-01"],
                    "reportDate": ["2024-12-31"],
                    "primaryDocument": ["doc.htm"],
                }
            },
        }

    def get_text(self, url: str) -> str:
        self.downloads += 1
        return "<p>Item 1A. Risk Factors</p><p>" + "Risky. " * 100 + "</p><p>Item 2. Properties</p>"


def raw_facts(cik: int) -> dict:
    """A minimal companyfacts response with one balance-sheet fact."""
    return {
        "cik": cik,
        "entityName": f"Company {cik}",
        "facts": {
            "us-gaap": {
                "Assets": {
                    "units": {
                        "USD": [
                            {
                                "end": "2024-12-31",
                                "val": 500,
                                "accn": "A-1",
                                "fy": 2024,
                                "fp": "FY",
                                "form": "10-K",
                                "filed": "2025-02-01",
                            }
                        ]
                    }
                }
            }
        },
    }


def test_loads_tickers_case_insensitively(con):
    result = run_pipeline(FakeSECClient({1: raw_facts(1)}), con, ["good"])
    assert result.loaded == {"GOOD": 1}
    assert query(con, "SELECT ticker FROM companies")["ticker"].tolist() == ["GOOD"]


def test_unknown_ticker_is_reported_not_fatal(con):
    result = run_pipeline(FakeSECClient({1: raw_facts(1)}), con, ["GOOD", "NOPE"])
    assert "GOOD" in result.loaded
    assert result.failed == {"NOPE": "unknown ticker"}


def test_one_failing_company_does_not_stop_the_run(con):
    # BAD comes first and fails; GOOD must still load.
    result = run_pipeline(FakeSECClient({1: raw_facts(1)}), con, ["BAD", "GOOD"])
    assert "GOOD" in result.loaded
    assert "SEC is down" in result.failed["BAD"]


def test_merges_history_from_predecessor_entity(con):
    old = raw_facts(99)  # the old entity's filing, under CIK 99
    old["facts"]["us-gaap"]["Assets"]["units"]["USD"][0]["end"] = "2020-12-31"
    client = FakeSECClient({1: raw_facts(1), 99: old})

    result = run_pipeline(client, con, ["GOOD"], predecessors={"GOOD": [99]})

    assert result.loaded == {"GOOD": 2}  # its own fact plus the inherited one
    ciks = query(con, "SELECT DISTINCT cik FROM facts")["cik"].tolist()
    assert ciks == [1]  # everything stored under the current CIK


def test_text_pipeline_stores_sections_and_uses_cache(con, tmp_path):
    client = FakeSECClient({})
    for _ in range(2):
        result = run_text_pipeline(client, con, ["GOOD"], cache_dir=tmp_path)

    assert result.loaded == {"GOOD": 1}
    assert client.downloads == 1  # the second run read the cached HTML
    sections = set(query(con, "SELECT section FROM sections")["section"])
    assert sections == {"risk_factors", "full_text"}
