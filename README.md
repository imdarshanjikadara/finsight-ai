# FinSight AI

An AI analyst for SEC filings: grounded, cited, and evaluated.

> **Status:** Phase 1 (data pipeline) complete. Next: retrieval-augmented generation (RAG).

## What it does so far
- **Financial facts:** downloads XBRL data for 26 large US companies from SEC EDGAR,
  normalizes it (restatements, stock splits, tag differences between companies and
  industries), derives missing figures (Q4 quarters, total liabilities) and stores
  ~24k facts in DuckDB, each with the filing it came from.
- **Filing text:** downloads recent 10-Ks and extracts Business, Risk Factors, MD&A
  and Market Risk sections, with the full text kept as a fallback.
- **Data quality checks:** flags outliers, stale data, balance sheets that don't
  balance, negative revenue and suspicious jumps.

## Quick start
Requires [uv](https://docs.astral.sh/uv/).

    uv sync
    cp .env.example .env          # then fill in your values
    uv run finsight ingest        # financial facts
    uv run finsight ingest-text   # 10-K text sections
    uv run finsight coverage      # which metrics each company reports
    uv run finsight check         # data quality checks
    uv run pytest                 # 42 tests

## Project structure
    src/finsight/data/   SEC client, parsing, derivations, storage, pipelines, quality checks
    src/finsight/cli.py  the `finsight` command
    tests/               unit tests (no network access needed)
    baseline/            the original Forage simulation work (v0), kept for comparison
    notebooks/           data exploration

## Roadmap
1. ~~Data pipeline~~
2. RAG: chunking, embeddings, hybrid search, citations
3. Agent: SQL, retrieval and calculator tools
4. Evaluation: accuracy, faithfulness, comparison with v0
5. Production: FastAPI, Streamlit UI, Docker, observability, guardrails
6. MCP server