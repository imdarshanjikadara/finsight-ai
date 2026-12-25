# FinSight AI
 
An AI analyst for SEC filings: grounded, cited, and evaluated.
 
> **Status:** Phase 2 (retrieval-augmented generation) complete. Next: an agent that
> chooses between SQL over financial facts and search over filing text.
 
## What it does so far
- **Financial facts:** downloads XBRL data for 26 large US companies from SEC EDGAR,
  normalizes it (restatements, stock splits, tag differences between companies and
  industries), derives missing figures (Q4 quarters, total liabilities) and stores
  ~24k facts in DuckDB, each with the filing it came from.
- **Filing text:** downloads the latest two 10-Ks per company and extracts Business,
  Risk Factors, MD&A and Market Risk sections, with the full text kept as a fallback.
- **Data quality checks:** flags outliers, stale data, balance sheets that don't
  balance, negative revenue and suspicious jumps.
- **Chunking and embeddings:** splits filings into 11,471 structure-aware chunks
  (headings, prose and tables kept apart, max 500 tokens, each with a context header)
  and embeds them with `gemini-embedding-2` (768 dimensions). Re-runs only embed
  chunks whose text changed.
- **Hybrid search:** BM25 keyword search (written from scratch) and vector search,
  combined with Reciprocal Rank Fusion, with company/section filters and duplicate
  removal.
- **Answers with citations:** Gemini answers only from the retrieved passages, cites
  each claim as `[n]`, and says so when the passages don't contain the answer.
  Citations are checked in code. About $0.001 per question.
 
## Example
 
    $ uv run finsight ask "What was Microsoft's total revenue in fiscal 2025?" --tickers MSFT
 
    In fiscal year 2025, Microsoft's total revenue was $281,724 million [1].
 
    Sources:
      [1] MSFT | FY ending 2025-06-30 | mdna | Fiscal Year 2025 Compared with Fiscal Year 2024
 
    $ uv run finsight ask "What are Tesla's plans to build a colony on Mars?" --tickers TSLA
 
    The provided sources for Tesla do not contain information regarding plans to build
    a colony on Mars.
 
    (The retrieved passages don't answer this question.)
 
## What I learned along the way
- **Keyword and vector search fail differently.** Searching "Optimus" with vectors
  returned UnitedHealth's "Optum"; BM25 matches the exact word. Hybrid search fixed
  that query but did worse on others, so a 6-question check showed no change in
  average precision@5 (0.70 both ways). Small, eyeballed tests hide trade-offs, which is
  why Phase 4 builds a ~100-question evaluation set.
- **A citation is not proof.** Checking an answer by hand found a claim cited to the
  wrong passage, and a filing's "may" turned into "have". The code checks that cited
  sources exist; checking that they support the claim (faithfulness) is Phase 4.
- **Numbers belong in SQL.** Whether text search finds a revenue figure depends on the
  wording of the question. The agent will answer number questions from the facts table.
 
## Quick start
Requires [uv](https://docs.astral.sh/uv/) and a Gemini API key.
 
    uv sync
    cp .env.example .env          # then fill in your values
    uv run finsight ingest        # financial facts
    uv run finsight ingest-text   # 10-K text sections
    uv run finsight coverage      # which metrics each company reports
    uv run finsight check         # data quality checks
    uv run finsight chunk         # split sections into chunks
    uv run finsight embed         # embed chunks (paid API calls; resumable)
    uv run finsight search "How does Apple manage currency risk?" --tickers AAPL
    uv run finsight ask "What drives JPMorgan's net interest income?" --tickers JPM
    uv run pytest                 # 78 tests, no network access needed
 
`EMBEDDING_TEXTS_PER_MINUTE` in `.env` controls embedding speed (default 90, for the
free tier).
 
## Project structure
    src/finsight/data/   SEC client, parsing, derivations, storage, pipelines, quality checks
    src/finsight/rag/    chunking, embeddings, BM25, hybrid search, answer generation
    src/finsight/cli.py  the `finsight` command
    tests/               unit tests (fakes instead of network and API calls)
    baseline/            the original Forage simulation work (v0), kept for comparison
    notebooks/           data exploration
 
## Roadmap
1. ~~Data pipeline~~
2. ~~RAG: chunking, embeddings, hybrid search, citations~~
3. Agent: SQL, retrieval and calculator tools
4. Evaluation: accuracy, faithfulness, comparison with v0
5. Production: FastAPI, Streamlit UI, Docker, observability, guardrails
6. MCP server