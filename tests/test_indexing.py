"""Tests for building chunks from stored filings."""

from datetime import date

from finsight.data.database import query, save_company, save_filing
from finsight.data.filings import Filing
from finsight.rag.indexing import build_chunks

PROSE = "Revenue increased because vehicle deliveries grew strongly across all regions this year."


def store_filing(con, sections):
    save_company(con, cik=1, name="Test Co", ticker="TST")
    filing = Filing(
        cik=1,
        accession="A-1",
        form="10-K",
        filed=date(2025, 2, 1),
        report_date=date(2024, 12, 31),
        primary_document="doc.htm",
    )
    save_filing(con, 1, filing, sections)


def test_chunks_start_with_company_and_section_context(con):
    store_filing(con, {"mdna": "Revenues\n" + PROSE, "full_text": "ignored"})
    build_chunks(con, min_tokens=1)
    [text] = query(con, "SELECT text FROM chunks")["text"]
    assert text.startswith(
        "Test Co (TST) | 10-K for the fiscal year ended 2024-12-31 | MD&A | Revenues\n"
    )
    assert PROSE in text


def test_filing_without_mdna_is_chunked_from_full_text_only(con):
    store_filing(con, {"risk_factors": PROSE, "full_text": PROSE})
    build_chunks(con, min_tokens=1)
    sections = query(con, "SELECT DISTINCT section FROM chunks")["section"].tolist()
    assert sections == ["full_text"]  # never both: that would duplicate the text


def test_tiny_chunks_are_dropped(con):
    # "Revenues | 2025 | 2024" is a table fragment of about 5 tokens.
    store_filing(
        con,
        {"mdna": "\n".join(["Revenues", "2025", "2024", "Costs", PROSE]), "full_text": "ignored"},
    )
    build_chunks(con, min_tokens=10)
    assert query(con, "SELECT heading FROM chunks")["heading"].tolist() == ["Costs"]
