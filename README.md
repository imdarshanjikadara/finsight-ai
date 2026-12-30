# FinSight AI

An AI analyst for SEC filings: it answers questions with numbers from SQL, explanations from
10-K text and exact calculations, and cites a source for each one.

> **Status:** Phase 3 (agent) complete. Next: a ~100-question evaluation of accuracy,
> citations and cost.

## Example

    $ uv run finsight agent "What was Microsoft's net profit margin in fiscal 2025?"

    [tool 1] get_financials(ticker='MSFT', metric='revenue', ...) -> 1 rows F1
    [tool 2] get_financials(ticker='MSFT', metric='net_income', ...) -> 1 rows F2
    [tool 3] calculate(expression='(101832 / 281724) * 100') -> 36.146015 C1

    In fiscal year 2025 (ended June 30, 2025), Microsoft's revenue was $281,724 million [F1]
    and its net income was $101,832 million [F2]. This results in a net profit margin of
    approximately 36.15% [C1].

    Steps: 3 | Tokens: 5250 in, 209 out (about $0.0021)

(Tool arguments shortened.)

## How it works

```mermaid
graph TD
    Q[Question] --> F{Simple lookup?}
    F -- yes --> A[Answer with sources]
    F -- no --> M[Gemini chooses tools]
    M --> T1[get_financials: SQL over XBRL facts]
    M --> T2[search_filings: hybrid search over 10-K text]
    M --> T3[calculate: safe arithmetic]
    T1 --> M
    T2 --> M
    T3 --> M
    M -- enough evidence --> A
```

- **Financial facts:** XBRL data for 26 large US companies from SEC EDGAR, normalized for
  restatements, stock splits and tag differences between companies. ~24k facts in DuckDB,
  each with the filing it came from, plus data quality checks.
- **Filing text:** the latest two 10-Ks per company, split into 11,471 structure-aware chunks
  and embedded with `gemini-embedding-2`.
- **Hybrid search:** BM25 (written from scratch) and vector search, combined with Reciprocal
  Rank Fusion, with company and section filters.
- **Agent:** the model chooses the tools; the code validates and runs every call. It exists
  twice, as a hand-written loop and as a LangGraph graph, and one set of tests runs on both.
- **Citations:** each table `[F1]`, passage `[S1]` and calculation `[C1]` gets an id, and the
  code checks that every id in the answer exists.
- **Safe calculator:** model output is never passed to `eval()`. Expressions are parsed, and
  only arithmetic is allowed.
- **Chat with memory:** follow-up questions work. Earlier questions and answers are kept;
  old tool results are dropped to save tokens.
- **Fast path:** plain lookups ("Apple revenue 2025") are answered by strict rules in chat,
  with no model call.

## What I learned along the way
- **Keyword and vector search fail differently.** Searching "Optimus" with vectors returned
  UnitedHealth's "Optum"; BM25 matches the exact word. But across 6 hand-judged questions,
  average precision@5 was 0.70 both with and without BM25. Small tests hide trade-offs.
- **A citation is not proof.** By hand I found a claim cited to the wrong passage, and a
  filing's "may" turned into "have". Checking that sources *support* claims is Phase 4.
- **The model doesn't know the date.** Asked for "the last three fiscal years", it left out
  the newest one until the prompt included today's date.
- **Definitions matter as much as arithmetic.** For JPMorgan's return on common equity, the
  agent divided total net income by average common equity. The calculation was exact and the
  definition was wrong: the numerator should exclude preferred dividends.
- **A framework is a trade-off.** The LangGraph version isn't shorter than the plain loop and
  adds 16 packages. It earns its place in chat, where the state has to be saved.

## Quick start
Requires [uv](https://docs.astral.sh/uv/) and a Gemini API key.

    uv sync
    cp .env.example .env          # then fill in your values
    uv run finsight ingest        # financial facts
    uv run finsight ingest-text   # 10-K text
    uv run finsight chunk         # split the text into chunks
    uv run finsight embed         # embed the chunks (paid API calls; resumable)

    uv run finsight chat          # a conversation with memory
    uv run finsight agent "Which grew faster from fiscal 2023 to 2025: NVIDIA's revenue or Microsoft's?"
    uv run pytest                 # 169 tests, no network access needed

Also available: `coverage` and `check` (data quality), `search` (passages only) and `ask`
(answers from filing text only). `EMBEDDING_TEXTS_PER_MINUTE` in `.env` controls embedding
speed (default 90, for the free tier).

## Project structure
    src/finsight/data/    SEC client, parsing, derivations, storage, pipelines, quality checks
    src/finsight/rag/     chunking, embeddings, BM25, hybrid search, answers from text
    src/finsight/agent/   tools, calculator, citations, both agent engines, chat, fast path
    src/finsight/llm.py   shared Gemini call with retries
    src/finsight/cli.py   the `finsight` command
    tests/                unit tests (fakes instead of network and API calls)
    scripts/              small exploration scripts
    notebooks/            data exploration
    baseline/             the original Forage simulation work (v0), kept for comparison

## Limitations
- Citations are checked for existence, not yet for support.
- Chat memory lasts until the program closes.
- Some companies' 10-K sections aren't detected, so their text is searched as a whole.
- This is a learning project, not investment advice.

## Roadmap
1. ~~Data pipeline~~
2. ~~RAG: chunking, embeddings, hybrid search, citations~~
3. ~~Agent: SQL, retrieval and calculator tools, memory~~
4. Evaluation: accuracy, faithfulness, cost, comparison with v0
5. Production: FastAPI, Streamlit UI, Docker, observability, guardrails
6. MCP server
