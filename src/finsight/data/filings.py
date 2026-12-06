"""Download 10-K filings and extract their text sections (Risk Factors, MD&A, ...)."""

import re
import warnings
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from finsight.data.sec_client import SECClient

ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data"

# 10-K items we keep, and the names we store them under.
SECTIONS = {
    "1": "business",
    "1a": "risk_factors",
    "7": "mdna",
    "7a": "market_risk",
}

# Every 10-K item and the start of its official title. A real heading is "Item N"
# FOLLOWED BY its title; a cross-reference ("see Item 7A in this report") is not.
ITEM_TITLES = {
    "1": r"business",
    "1a": r"risk\s+factors",
    "1b": r"unresolved\s+staff\s+comments",
    "1c": r"cybersecurity",
    "2": r"properties",
    "3": r"legal\s+proceedings",
    "4": r"mine\s+safety",
    "5": r"market\s+for",
    "6": r"(\[?reserved\]?|selected)",
    "7": r"management.s\s+discussion",
    "7a": r"quantitative\s+and\s+qualitative",
    "8": r"financial\s+statements",
    "9": r"changes\s+in\s+and\s+disagreements",
    "9a": r"controls\s+and\s+procedures",
    "9b": r"other\s+information",
    "9c": r"disclosure\s+regarding\s+foreign",
    "10": r"directors",
    "11": r"executive\s+compensation",
    "12": r"security\s+ownership",
    "13": r"certain\s+relationships",
    "14": r"principal\s+account",
    "15": r"exhibits",
    "16": r"form\s+10-k\s+summary",
}

# "Item 7A" at the start of a line, plus any punctuation/whitespace after it
# (\s also matches the line breaks that inline HTML tags create).
ITEM_HEADING = re.compile(
    r"^\s*item\s+(\d{1,2}[a-c]?)\b[\s.:\-\u2013\u2014]*",
    re.IGNORECASE | re.MULTILINE,
)

MIN_SECTION_CHARS = 500  # shorter "sections" are usually a heading or a cross-reference


# Lines that are page clutter, not content: bare page numbers and "Table of Contents" links.
NOISE_LINE = re.compile(r"^(\d{1,3}|table of contents)$", re.IGNORECASE)


@dataclass(frozen=True)
class Filing:
    """One filing in EDGAR. `cik` is the FILER's CIK (needed to build the URL)."""

    cik: int
    accession: str
    form: str
    filed: date
    report_date: date | None
    primary_document: str

    @property
    def url(self) -> str:
        folder = self.accession.replace("-", "")
        return f"{ARCHIVES_URL}/{self.cik}/{folder}/{self.primary_document}"


def list_filings(submissions: dict, form: str = "10-K") -> list[Filing]:
    """All filings of one form type from a submissions response, newest first."""
    cik = int(submissions["cik"])
    recent = submissions["filings"]["recent"]
    rows = zip(
        recent["accessionNumber"],
        recent["form"],
        recent["filingDate"],
        recent["reportDate"],
        recent["primaryDocument"],
        strict=True,
    )
    filings = [
        Filing(
            cik=cik,
            accession=accession,
            form=row_form,
            filed=date.fromisoformat(filed),
            report_date=date.fromisoformat(report) if report else None,
            primary_document=document,
        )
        for accession, row_form, filed, report, document in rows
        if row_form == form
    ]
    return sorted(filings, key=lambda f: f.filed, reverse=True)


def fetch_filing_html(client: SECClient, filing: Filing, cache_dir: Path) -> str:
    """Return the filing's HTML, downloading it only if it isn't cached yet."""
    path = cache_dir / f"{filing.accession}.html"
    if path.exists():
        return path.read_text(encoding="utf-8")
    html = client.get_text(filing.url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return html


def html_to_text(html: str) -> str:
    """Turn filing HTML into plain text: one block per line, clutter removed."""
    with warnings.catch_warnings():
        # 10-Ks are inline XBRL (XHTML). Parsing them as HTML is intentional:
        # we only want the readable text, so this specific warning is expected.
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()  # remove code and styling; they aren't text
    text = soup.get_text("\n")
    text = text.replace("\xa0", " ")  # non-breaking spaces -> normal spaces
    lines = (re.sub(r"\s+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line and not NOISE_LINE.match(line))


def _find_headings(text: str) -> list[tuple[str, int]]:
    """(item, position) for every 'Item N' that is followed by item N's own title."""
    headings = []
    for match in ITEM_HEADING.finditer(text):
        item = match.group(1).lower()
        title = ITEM_TITLES.get(item)
        following = text[match.end() : match.end() + 100]
        if title and re.match(title, following, re.IGNORECASE):
            headings.append((item, match.start()))
    return headings


def extract_sections(text: str) -> dict[str, str]:
    """Split a 10-K's text into the sections in SECTIONS.

    Heuristic: each heading appears in the table of contents and where the section
    really starts. The real section is the LONGEST span until the next heading.
    """
    headings = _find_headings(text)
    longest: dict[str, str] = {}
    for i, (item, start) in enumerate(headings):
        end = headings[i + 1][1] if i + 1 < len(headings) else len(text)
        body = text[start:end].strip()
        if len(body) > len(longest.get(item, "")):
            longest[item] = body
    return {
        name: longest[item]
        for item, name in SECTIONS.items()
        if len(longest.get(item, "")) >= MIN_SECTION_CHARS
    }
