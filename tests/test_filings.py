"""Tests for listing filings and extracting 10-K sections."""

from datetime import date

from finsight.data.filings import extract_sections, html_to_text, list_filings

SUBMISSIONS = {
    "cik": "320193",
    "filings": {
        "recent": {
            "accessionNumber": [
                "0000320193-25-000079",
                "0000320193-25-000050",
                "0000320193-24-000123",
            ],
            "form": ["10-K", "10-Q", "10-K"],
            "filingDate": ["2025-10-31", "2025-08-01", "2024-11-01"],
            "reportDate": ["2025-09-27", "2025-06-28", "2024-09-28"],
            "primaryDocument": ["aapl-20250927.htm", "aapl-20250628.htm", "aapl-20240928.htm"],
        }
    },
}


def test_list_filings_keeps_only_requested_form_newest_first():
    filings = list_filings(SUBMISSIONS, form="10-K")
    assert [f.filed for f in filings] == [date(2025, 10, 31), date(2024, 11, 1)]
    assert filings[0].url == (
        "https://www.sec.gov/Archives/edgar/data/320193/000032019325000079/aapl-20250927.htm"
    )


def test_html_to_text_removes_tags_scripts_and_nbsp():
    html = "<html><script>var x=1;</script><p>Item&nbsp;7.</p><p>  Revenue   grew. </p></html>"
    assert html_to_text(html) == "Item 7.\nRevenue grew."


# A tiny 10-K: a table of contents (short spans) followed by the real sections.
TOC = "Item 1. Business\nItem 1A. Risk Factors\nItem 7. MD&A\nItem 8. Statements\n"
BODY = (
    "Item 1. Business\n" + "We make phones. " * 50 + "\n"
    "Item 1A. Risk Factors\n" + "Supply chains may fail. " * 50 + "\n"
    "Item 7. Management's Discussion and Analysis\n" + "Revenue grew 6%. " * 50 + "\n"
    "Item 8. Financial Statements\n" + "Tables. " * 50
)


def test_extract_sections_skips_table_of_contents():
    sections = extract_sections(TOC + BODY)
    assert set(sections) == {"business", "risk_factors", "mdna"}
    assert sections["risk_factors"].startswith("Item 1A. Risk Factors")
    assert "Supply chains may fail" in sections["risk_factors"]
    assert "Revenue grew" not in sections["risk_factors"]  # stops at the next item


def test_mid_sentence_references_are_not_headings():
    text = BODY.replace("Revenue grew 6%.", "As noted in Item 1A, revenue grew 6%.")
    assert "Supply chains" not in extract_sections(text)["mdna"]


def test_html_to_text_drops_page_numbers_and_toc_links():
    html = "<p>Revenue grew.</p><p>19</p><p>Table of Contents</p><p>Costs fell.</p>"
    assert html_to_text(html) == "Revenue grew.\nCosts fell."


def test_cross_reference_split_onto_its_own_line_is_not_a_heading():
    # Inline HTML tags can put "Item 1A" at the start of a line mid-sentence.
    text = BODY.replace("Revenue grew 6%. ", "Revenue grew 6%, see Item 1A\nin this report. ", 1)
    sections = extract_sections(text)
    assert sections["mdna"].count("Revenue grew") == 50  # MD&A not cut short
    assert sections["risk_factors"].startswith("Item 1A. Risk Factors")


def test_heading_split_by_html_styling_is_still_found():
    # Small-caps styling can split a title into pieces: "R\nISK F\nACTORS".
    text = BODY.replace("Item 1A. Risk Factors", "Item 1A. R\nISK F\nACTORS")
    assert "Supply chains may fail" in extract_sections(text)["risk_factors"]


def test_running_page_headers_do_not_split_a_section():
    page = "Supply chains may fail. " * 30
    risk_factors = "\n".join(
        [
            "Item 1A. Risk Factors",
            page,
            "Item 1A. Risk Factors",
            page,
            "Item 1A. Risk Factors",
            page,
        ]
    )
    text = TOC + BODY.replace(
        "Item 1A. Risk Factors\n" + "Supply chains may fail. " * 50, risk_factors
    )
    section = extract_sections(text)["risk_factors"]
    assert section.count("Supply chains may fail.") == 90  # all three pages, not one
