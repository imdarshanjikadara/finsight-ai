"""Load a few companies' facts from SEC EDGAR into the local DuckDB database."""

from finsight.config import get_settings
from finsight.data.database import connect, replace_facts, save_company
from finsight.data.facts import deduplicate, parse_company_facts
from finsight.data.sec_client import SECClient

COMPANIES = {"AAPL": 320193, "MSFT": 789019, "TSLA": 1318605}

with SECClient() as client, connect(get_settings().database_path) as con:
    for ticker, cik in COMPANIES.items():
        raw = client.company_facts(cik)
        facts = deduplicate(parse_company_facts(raw), policy="latest")
        save_company(con, cik=cik, name=raw["entityName"], ticker=ticker)
        count = replace_facts(con, cik, facts)
        print(f"{ticker}: saved {count} facts")
