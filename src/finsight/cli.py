"""Command-line interface. Try: uv run finsight --help"""

import argparse
import logging
import textwrap
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path

from google import genai
from langgraph.checkpoint.memory import InMemorySaver

from finsight.agent.agent import SYSTEM_PROMPT, AgentResult, GeminiAgent
from finsight.agent.chat import ChatSession
from finsight.agent.fast_path import fast_answer
from finsight.agent.graph import GraphAgent
from finsight.agent.sources import SourceLog, check_citations
from finsight.agent.tools import calculator_tools, filing_tools, financial_tools
from finsight.config import PROJECT_ROOT, get_settings
from finsight.data.database import connect, query
from finsight.data.facts import METRIC_TAGS
from finsight.data.pipeline import (
    DEFAULT_POLICY,
    DEFAULT_TICKERS,
    run_pipeline,
    run_text_pipeline,
)
from finsight.data.quality import run_all_checks
from finsight.data.sec_client import SECClient
from finsight.evals.runner import (
    check_gold_facts,
    load_gold,
    run_eval,
    save_record,
    summarize,
)
from finsight.evals.search_eval import (
    MODES,
    compare,
    evaluate_search,
    format_results,
    load_questions,
    sample_passages,
    write_questions,
)
from finsight.rag.embeddings import GeminiEmbedder
from finsight.rag.generation import GeminiGenerator, answer_question
from finsight.rag.indexing import build_chunks, embed_chunks
from finsight.rag.search import ChunkIndex


def _report(result, what: str) -> int:
    """Print a pipeline summary and return the exit code."""
    print(f"\nLoaded {len(result.loaded)} companies, {sum(result.loaded.values()):,} {what}.")
    for ticker, reason in result.failed.items():
        print(f"  FAILED {ticker}: {reason}")
    return 1 if result.failed else 0


def cmd_ingest(args: argparse.Namespace) -> int:
    """Download SEC data for the given tickers into the local database."""
    with SECClient() as client, connect(get_settings().database_path) as con:
        result = run_pipeline(client, con, args.tickers, policy=args.policy)
    return _report(result, "facts")


def cmd_ingest_text(args: argparse.Namespace) -> int:
    """Download recent 10-K text sections into the local database."""
    settings = get_settings()
    with SECClient() as client, connect(settings.database_path) as con:
        result = run_text_pipeline(
            client,
            con,
            args.tickers,
            cache_dir=settings.raw_data_dir,
            filings_per_company=args.filings,
        )
    return _report(result, "filings")


def cmd_coverage(args: argparse.Namespace) -> int:
    """Show which metrics each company has reported in the last two years."""
    with connect(get_settings().database_path, read_only=True) as con:
        tickers = query(con, "SELECT ticker FROM companies ORDER BY ticker")["ticker"]
        recent = query(
            con,
            """
            SELECT DISTINCT c.ticker, f.metric
            FROM facts AS f
            JOIN companies AS c USING (cik)
            WHERE f.period_end >= current_date - INTERVAL 2 YEAR
            """,
        )

    all_metrics = set(METRIC_TAGS)
    for ticker in tickers:
        have = set(recent.loc[recent["ticker"] == ticker, "metric"])
        missing = sorted(all_metrics - have)
        line = f"{ticker:<6} {len(have)}/{len(all_metrics)} metrics"
        if missing:
            line += f"   missing: {', '.join(missing)}"
        print(line)
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """Run data quality checks. Exit code 1 if any check finds an error."""
    with connect(get_settings().database_path, read_only=True) as con:
        issues = run_all_checks(con)

    for issue in sorted(issues, key=lambda i: (i.severity, i.ticker)):
        print(f"{issue.severity.upper():<8} {issue.ticker:<6} {issue.check:<18} {issue.message}")
    errors = sum(issue.severity == "error" for issue in issues)
    print(f"\n{errors} errors, {len(issues) - errors} warnings")
    return 1 if errors else 0


def cmd_chunk(args: argparse.Namespace) -> int:
    """Split stored 10-K sections into retrieval chunks."""
    with connect(get_settings().database_path) as con:
        total = build_chunks(con, max_tokens=args.max_tokens, min_tokens=args.min_tokens)
    print(f"\nBuilt {total:,} chunks.")
    return 0


def cmd_embed(args: argparse.Namespace) -> int:
    """Embed chunks that don't have an up-to-date embedding yet."""
    settings = get_settings()
    embedder = GeminiEmbedder(
        settings.gemini_api_key.get_secret_value(),
        model=settings.embedding_model,
        dims=settings.embedding_dims,
        texts_per_minute=settings.embedding_texts_per_minute,
    )
    with connect(settings.database_path) as con:
        done = embed_chunks(con, embedder, batch_size=args.batch_size, tickers=args.tickers)
    print(f"\nEmbedded {done:,} chunks.")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    """Find the chunks most relevant to a question."""
    settings = get_settings()
    with connect(settings.database_path, read_only=True) as con:
        index = ChunkIndex.load(con, settings.embedding_model)

    query_vector = None
    if args.mode != "keyword":  # keyword search needs no embedding (and costs nothing)
        embedder = GeminiEmbedder(
            settings.gemini_api_key.get_secret_value(),
            model=settings.embedding_model,
            dims=settings.embedding_dims,
        )
        query_vector = embedder.embed_query(args.question)

    results = index.search(
        args.question,
        query_vector,
        k=args.k,
        tickers=args.tickers,
        sections=args.sections,
        mode=args.mode,
    )
    for rank, r in enumerate(results, start=1):
        print(
            f"\n[{rank}] score {r.score:.3f} | {r.ticker} | FY ending {r.report_date} "
            f"| {r.section} | {r.heading or '-'}"
        )
        body = r.text.partition("\n")[2]  # skip the context header line
        print(textwrap.shorten(body, width=400, placeholder=" ..."))
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    """Answer a question from the filings, with citations and a cost estimate."""
    settings = get_settings()
    with connect(settings.database_path, read_only=True) as con:
        index = ChunkIndex.load(con, settings.embedding_model)
    key = settings.gemini_api_key.get_secret_value()
    embedder = GeminiEmbedder(key, model=settings.embedding_model, dims=settings.embedding_dims)
    generator = GeminiGenerator(key, model=settings.generation_model)

    result = answer_question(
        args.question,
        index,
        embedder,
        generator,
        k=args.k,
        tickers=args.tickers,
        sections=args.sections,
        mode=args.mode,
    )
    print(f"\n{result.answer}")
    if not result.answerable:
        print("\n(The retrieved passages don't answer this question.)")
    elif not result.grounded:
        print(f"\nWARNING: citations missing or invalid {result.invalid_citations}")

    if result.cited_sources:
        print("\nSources:")
        for n, s in result.cited_sources:
            print(
                f"  [{n}] {s.ticker} | FY ending {s.report_date} | {s.section} | {s.heading or '-'}"
            )

    cost = (
        result.input_tokens * settings.generation_input_usd_per_m
        + result.output_tokens * settings.generation_output_usd_per_m
    ) / 1_000_000
    print(f"\nTokens: {result.input_tokens} in, {result.output_tokens} out (about ${cost:.4f})")
    return 0


def _tool_outcome(result: dict) -> str:
    if "error" in result:
        return f"ERROR {result['error']}"
    if "expression" in result:
        return f"{result['result']} {result['source_id']}"
    if "rows" in result:
        return f"{len(result['rows'])} rows {result.get('source_id', '')}".rstrip()
    ids = [r["source_id"] for r in result.get("results", [])]
    return f"{len(ids)} passages {' '.join(ids)}".rstrip()


@contextmanager
def _open_agent(args: argparse.Namespace, engine: type, log: SourceLog, *, fast=False, **options):
    """An agent with all its tools, and the open database connection they need."""
    settings = get_settings()
    key = settings.gemini_api_key.get_secret_value()
    with connect(settings.database_path, read_only=True) as con:
        tickers = query(con, "SELECT ticker FROM companies ORDER BY ticker")["ticker"].tolist()
        index = ChunkIndex.load(con, settings.embedding_model)
        embedder = GeminiEmbedder(key, model=settings.embedding_model, dims=settings.embedding_dims)
        if fast:
            options["fast_path"] = lambda question: fast_answer(con, log, question)
        yield engine(
            genai.Client(api_key=key),
            model=args.model or settings.generation_model,
            tools=(
                financial_tools(con, tickers, log)
                + filing_tools(index, embedder, tickers, log)
                + calculator_tools(log)
            ),
            system_prompt=SYSTEM_PROMPT.format(
                tickers=", ".join(tickers), today=date.today().isoformat()
            ),
            **options,
        )


def _print_result(result: AgentResult, log: SourceLog) -> None:
    """Tool calls, the answer, its sources and the cost."""
    settings = get_settings()
    for i, call in enumerate(result.tool_calls, start=1):
        args_text = ", ".join(f"{k}={v!r}" for k, v in call.args.items())
        print(f"[tool {i}] {call.name}({args_text}) -> {_tool_outcome(call.result)}")
    print(f"\n{result.answer}")

    valid, invalid = check_citations(result.answer, log)
    if invalid:
        print(f"\nWARNING: cited ids that don't exist: {invalid}")
    elif result.tool_calls and not valid:
        print("\nWARNING: the answer uses tool data but cites no sources")
    if valid:
        print("\nSources:")
        for source_id in valid:
            src = log.get(source_id)
            if source_id.startswith("S"):
                print(
                    f"  [{source_id}] {src.ticker} | FY ending {src.report_date} | "
                    f"{src.section} | {src.heading or '-'}"
                )
            elif source_id.startswith("F"):
                print(
                    f"  [{source_id}] SEC XBRL: {src['ticker']} {src['metric']} ({src['period']})"
                )
            else:
                print(f"  [{source_id}] {src['expression']} = {src['result']}")

    if result.steps == 0:
        print("\nFast path: no model call, $0")
        return
    cost = (
        result.input_tokens * settings.generation_input_usd_per_m
        + result.output_tokens * settings.generation_output_usd_per_m
    ) / 1_000_000
    print(
        f"\nSteps: {result.steps} | Tokens: {result.input_tokens} in, "
        f"{result.output_tokens} out (about ${cost:.4f})"
    )


def cmd_agent(args: argparse.Namespace) -> int:
    """Answer one question with the tool-calling agent, showing each tool call and its sources."""
    log = SourceLog()
    with _open_agent(args, GraphAgent if args.engine == "graph" else GeminiAgent, log) as agent:
        result = agent.run(args.question)
    _print_result(result, log)
    return 0 if result.finished else 1


def cmd_chat(args: argparse.Namespace) -> int:
    """Ask questions in a conversation: follow-ups can refer to earlier answers."""
    log = SourceLog()
    with _open_agent(
        args, GraphAgent, log, fast=not args.no_fast_path, checkpointer=InMemorySaver()
    ) as agent:
        session = ChatSession(agent, log)
        print("Ask about the companies' SEC filings. /new starts over, /exit quits.")
        while True:
            try:
                question = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):  # Ctrl+Z or Ctrl+C
                return 0
            if question == "/exit":
                return 0
            if question == "/new":
                session.reset()
                print("New conversation.")
            elif question:
                try:
                    _print_result(session.ask(question), log)
                except Exception as exc:  # one failed question must not end the conversation
                    logging.getLogger(__name__).debug("Question failed", exc_info=True)
                    print(f"That question failed ({type(exc).__name__}: {exc}). Try again.")


def cmd_eval(args: argparse.Namespace) -> int:
    """Grade the agent on the gold questions."""
    settings = get_settings()
    if args.data_only:  # free: compares numbers, no model
        facts_csv = PROJECT_ROOT / "baseline" / "task1_analysis" / "financial_data.csv"
        with connect(settings.database_path, read_only=True) as con:
            problems = check_gold_facts(con, facts_csv)
        print("\n".join(problems) or "All hand-pulled figures match the database.")
        return 1 if problems else 0

    gold = load_gold(args.gold)
    if args.category:
        gold = [g for g in gold if g.category == args.category]
    gold = gold[: args.limit]

    out = PROJECT_ROOT / "outputs" / "evals" / f"{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    logging.getLogger("finsight.agent").setLevel(logging.WARNING)  # one line per question

    log, records = SourceLog(), []
    with _open_agent(args, GraphAgent if args.engine == "graph" else GeminiAgent, log) as agent:
        for n, record in enumerate(run_eval(gold, agent.run, log), start=1):
            records.append(record)
            save_record(out, record)
            mark = "ERROR" if record.error else "pass" if record.passed else "FAIL"
            print(f"{n:>3}/{len(gold)} {mark:<5} {record.id:<10} {record.question}")

    for r in records:
        if not r.passed:
            print(f"\n--- {r.id}: {r.question}\nexpected: {r.expected or 'a refusal'}")
            print(f"tools:    {', '.join(r.tools) or '-'}\nanswer:   {r.error or r.answer}")
    print(f"\n{summarize(records)}")

    tokens_in = sum(r.input_tokens for r in records)
    tokens_out = sum(r.output_tokens for r in records)
    print(f"Tokens: {tokens_in:,} in, {tokens_out:,} out", end="")
    if args.model is None:  # the prices in Settings are for the default model only
        cost = (
            tokens_in * settings.generation_input_usd_per_m
            + tokens_out * settings.generation_output_usd_per_m
        ) / 1_000_000
        print(f" (about ${cost:.3f})", end="")
    print(f"\nSaved to {out.relative_to(PROJECT_ROOT)}")
    return 0


def cmd_eval_search(args: argparse.Namespace) -> int:
    """Write search test questions, show them, or measure search with them."""
    settings = get_settings()
    path = args.questions
    if args.show:
        for q in load_questions(path)[: args.show]:
            passage = textwrap.shorten(q.passage, 500, placeholder=" ...")
            print(f"\n{q.id} [{q.ticker}] {q.question}\n  passage: {passage}")
        return 0
    if args.build and path.exists():  # you may have edited it
        print(f"{path} already exists. Delete it first if you want new questions.")
        return 1

    key = settings.gemini_api_key.get_secret_value()
    with connect(settings.database_path, read_only=True) as con:
        index = ChunkIndex.load(con, settings.embedding_model)

    if args.build:
        generator = GeminiGenerator(key, model=settings.generation_model)
        passages = sample_passages(index, args.build, seed=42)
        with path.open("w", encoding="utf-8", newline="\n") as f:
            count = 0
            for count, q in enumerate(write_questions(passages, generator), start=1):
                f.write(q.model_dump_json() + "\n")
                print(f"{count:>3} [{q.ticker}] {q.question}")
        print(f"\nWrote {count} questions from {len(passages)} passages to {path}")
        return 0

    questions = load_questions(path)
    embedder = GeminiEmbedder(key, model=settings.embedding_model, dims=settings.embedding_dims)
    for use_filter in (True, False):
        results = evaluate_search(questions, index, embedder, use_filter)
        scope = "only the right company" if use_filter else "all companies"
        print(f"\n{len(questions)} questions, searching {scope}\n{format_results(results)}")
        for other in MODES[:2]:
            hybrid_only, other_only = compare(results["hybrid"], results[other])
            print(f"found only by hybrid: {hybrid_only}, found only by {other}: {other_only}")
        missed = [
            q.id
            for q, *ranks in zip(questions, *(r.ranks for r in results.values()), strict=True)
            if not any(ranks)
        ]
        print(f"missed by every mode: {', '.join(missed) or 'none'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="finsight", description="FinSight AI tools")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug logs")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="download SEC data into the local database")
    ingest.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS, metavar="TICKER")
    ingest.add_argument("--policy", choices=["latest", "first_reported"], default=DEFAULT_POLICY)
    ingest.set_defaults(func=cmd_ingest)

    ingest_text = commands.add_parser("ingest-text", help="download 10-K text sections")
    ingest_text.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS, metavar="TICKER")
    ingest_text.add_argument("--filings", type=int, default=2, help="10-Ks per company")
    ingest_text.set_defaults(func=cmd_ingest_text)

    chunk = commands.add_parser("chunk", help="split stored 10-K sections into chunks")
    chunk.add_argument("--max-tokens", type=int, default=500)
    chunk.add_argument("--min-tokens", type=int, default=30)
    chunk.set_defaults(func=cmd_chunk)

    coverage = commands.add_parser("coverage", help="show which metrics each company has")
    coverage.set_defaults(func=cmd_coverage)

    check = commands.add_parser("check", help="run data quality checks on the database")
    check.set_defaults(func=cmd_check)

    embed = commands.add_parser("embed", help="embed chunks with the embedding model")
    embed.add_argument("--tickers", nargs="+", metavar="TICKER", help="default: all companies")
    embed.add_argument("--batch-size", type=int, default=50)
    embed.set_defaults(func=cmd_embed)

    search = commands.add_parser("search", help="hybrid search over 10-K chunks")
    search.add_argument("question")
    search.add_argument("--k", type=int, default=5, help="number of results")
    search.add_argument("--tickers", nargs="+", metavar="TICKER")
    search.add_argument(
        "--sections",
        nargs="+",
        choices=["business", "risk_factors", "mdna", "market_risk", "full_text"],
    )
    search.add_argument("--mode", choices=["hybrid", "vector", "keyword"], default="hybrid")
    search.set_defaults(func=cmd_search)

    ask = commands.add_parser("ask", help="Answer a question with citations from the filings")
    ask.add_argument("question")
    ask.add_argument("--tickers", nargs="+")
    ask.add_argument("--k", type=int, default=8)
    ask.add_argument(
        "--sections",
        nargs="+",
        choices=["business", "risk_factors", "mdna", "market_risk", "full_text"],
    )
    ask.add_argument("--mode", choices=["hybrid", "vector", "keyword"], default="hybrid")
    ask.set_defaults(func=cmd_ask)

    agent = commands.add_parser("agent", help="answer a question with the tool-calling agent")
    agent.add_argument("question")
    agent.add_argument("--model", help="override GENERATION_MODEL for this run")
    agent.add_argument(
        "--engine", choices=["loop", "graph"], default="loop", help="our own loop or LangGraph"
    )
    agent.set_defaults(func=cmd_agent)

    chat = commands.add_parser("chat", help="ask questions in a conversation with memory")
    chat.add_argument("--model", help="override GENERATION_MODEL for this run")
    chat.add_argument(
        "--no-fast-path", action="store_true", help="send every question to the model"
    )
    chat.set_defaults(func=cmd_chat)

    evaluate = commands.add_parser("eval", help="grade the agent on the gold questions")
    evaluate.add_argument("--gold", type=Path, default=PROJECT_ROOT / "evals" / "gold.jsonl")
    evaluate.add_argument("--category", choices=["lookup", "calculation", "unanswerable"])
    evaluate.add_argument("--limit", type=int, help="only the first N questions")
    evaluate.add_argument("--model", help="override GENERATION_MODEL for this run")
    evaluate.add_argument("--engine", choices=["loop", "graph"], default="loop")
    evaluate.add_argument(
        "--data-only", action="store_true", help="check the database only (no model, free)"
    )
    evaluate.set_defaults(func=cmd_eval)

    eval_search = commands.add_parser("eval-search", help="measure search on its own")
    eval_search.add_argument(
        "--questions", type=Path, default=PROJECT_ROOT / "evals" / "search_questions.jsonl"
    )
    action = eval_search.add_mutually_exclusive_group()
    action.add_argument(
        "--build", type=int, metavar="N", help="write questions from N passages per company"
    )
    action.add_argument("--show", type=int, metavar="N", help="show the first N questions")
    eval_search.set_defaults(func=cmd_eval_search)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )
    if not args.verbose:
        # Hide per-request noise. The Gemini SDK logs its requests as "httpx2".
        for name in ("httpx", "httpx2", "google_genai"):
            logging.getLogger(name).setLevel(logging.WARNING)

    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
