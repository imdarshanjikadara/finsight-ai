"""List the XBRL tags a company uses that match a keyword, with their latest 10-K value.

Usage: uv run python scripts/find_tags.py TICKER KEYWORD
Example: uv run python scripts/find_tags.py AMZN Liabilities
"""

import sys

from finsight.data.pipeline import load_ticker_map
from finsight.data.sec_client import SECClient

ticker, keyword = sys.argv[1].upper(), sys.argv[2].lower()

with SECClient() as client:
    cik = load_ticker_map(client)[ticker]
    raw = client.company_facts(cik)

print(f"{raw['entityName']}: us-gaap tags containing '{keyword}'\n")
for tag, concept in sorted(raw["facts"].get("us-gaap", {}).items()):
    if keyword not in tag.lower():
        continue
    for unit, entries in concept["units"].items():
        annual = [e for e in entries if e.get("form") == "10-K"]
        if not annual:
            continue
        latest = max(annual, key=lambda e: e["end"])
        print(
            f"{tag:<70} {unit:<10} {len(annual):>4} values in 10-Ks, "
            f"latest {latest['end']}: {latest['val']:,}"
        )
