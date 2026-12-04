"""Download one company's latest 10-K and show what our section extraction finds.

Usage: uv run python scripts/try_filing_text.py TICKER
"""

import sys

from finsight.config import get_settings
from finsight.data.filings import (
    extract_sections,
    fetch_filing_html,
    html_to_text,
    list_filings,
)
from finsight.data.pipeline import load_ticker_map
from finsight.data.sec_client import SECClient

ticker = sys.argv[1].upper() if len(sys.argv) > 1 else "AAPL"

with SECClient() as client:
    cik = load_ticker_map(client)[ticker]
    filing = list_filings(client.submissions(cik), form="10-K")[0]
    html = fetch_filing_html(client, filing, get_settings().raw_data_dir)

text = html_to_text(html)
sections = extract_sections(text)
print(
    f"{ticker} 10-K filed {filing.filed}  ({len(html) / 1e6:.1f} MB HTML -> "
    f"{len(text) / 1e3:,.0f}k characters of text)"
)
print(f"URL: {filing.url}\n")
for name, body in sections.items():
    print(f"=== {name}: {len(body):,} characters ===")
    print(body[:300].replace("\n", " | "))
    print("...")
    print(body[-200:].replace("\n", " | "))
    print()
