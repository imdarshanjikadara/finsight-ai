"""Compare the two deduplication policies on a real company's data."""

import sys

from finsight.data.facts import deduplicate, parse_company_facts
from finsight.data.sec_client import SECClient

cik = int(sys.argv[1]) if len(sys.argv) > 1 else 320193  # default: Apple

with SECClient() as client:
    raw = client.company_facts(cik)

facts = parse_company_facts(raw)
print(f"{raw['entityName']}: {len(facts)} raw facts for our metrics")

first = {
    (f.metric, f.period_start, f.period_end, f.unit): f
    for f in deduplicate(facts, policy="first_reported")
}
latest = {
    (f.metric, f.period_start, f.period_end, f.unit): f for f in deduplicate(facts, policy="latest")
}
print(f"After deduplication: {len(first)} unique facts\n")

restated = [key for key in first if first[key].value != latest[key].value]
print(f"{len(restated)} facts were restated by a later filing. Examples:")
for key in restated[:10]:
    old, new = first[key], latest[key]
    change = (new.value - old.value) / abs(old.value) * 100 if old.value else float("nan")
    print(
        f"  {old.metric:<22} period ending {old.period_end}: "
        f"{old.value:,.0f} -> {new.value:,.0f} ({change:+.2f}%)  "
        f"[{old.form} {old.filed} -> {new.form} {new.filed}]"
    )
