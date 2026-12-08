"""Build retrieval chunks from the 10-K sections stored in the database."""

import logging

import duckdb

from finsight.data.database import query, replace_chunks, save_embeddings
from finsight.rag.chunking import DEFAULT_MAX_TOKENS, chunk_section
from finsight.rag.embeddings import Embedder

logger = logging.getLogger(__name__)

SECTION_LABELS = {
    "business": "Business",
    "risk_factors": "Risk Factors",
    "mdna": "MD&A",
    "market_risk": "Market Risk",
    "full_text": "Full 10-K text",
}
NAMED_SECTIONS = ("business", "risk_factors", "mdna", "market_risk")
MIN_CHUNK_TOKENS = 30  # smaller chunks are usually table fragments with no meaning


def context_header(
    name: str, ticker: str, form: str, report_date: str, section: str, heading: str | None
) -> str:
    """One line telling search (and the LLM) whose text this is and where it comes from."""
    parts = [
        f"{name} ({ticker})",
        f"{form} for the fiscal year ended {report_date}",
        SECTION_LABELS[section],
    ]
    if heading:
        parts.append(heading)
    return " | ".join(parts)


def build_chunks(
    con: duckdb.DuckDBPyConnection,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    min_tokens: int = MIN_CHUNK_TOKENS,
) -> int:
    """Chunk every stored filing. Returns the number of chunks written."""
    filings = query(
        con,
        """
        SELECT f.accession, f.cik, f.form, strftime(f.report_date, '%Y-%m-%d') AS report_date,
               c.name, c.ticker
        FROM filings AS f
        JOIN companies AS c USING (cik)
        ORDER BY c.ticker, f.filed
        """,
    )
    total = 0
    for filing in filings.itertuples():
        texts = dict(
            query(
                con, "SELECT section, text FROM sections WHERE accession = ?", [filing.accession]
            ).itertuples(index=False)
        )
        # Named sections if MD&A was found; otherwise the full text (never both: no duplicates).
        sections = [s for s in NAMED_SECTIONS if s in texts] if "mdna" in texts else ["full_text"]

        rows = []
        for section in sections:
            for chunk in chunk_section(texts[section], max_tokens=max_tokens):
                if chunk.n_tokens < min_tokens:
                    continue
                header = context_header(
                    filing.name,
                    filing.ticker,
                    filing.form,
                    filing.report_date,
                    section,
                    chunk.heading,
                )
                rows.append(
                    {
                        "chunk_id": f"{filing.accession}:{section}:{chunk.index}",
                        "accession": filing.accession,
                        "cik": filing.cik,
                        "section": section,
                        "heading": chunk.heading,
                        "chunk_index": chunk.index,
                        "text": f"{header}\n{chunk.text}",
                        "n_tokens": chunk.n_tokens,
                    }
                )
        replace_chunks(con, filing.accession, rows)
        total += len(rows)
        logger.info(
            "%s %s: %d chunks from %s",
            filing.ticker,
            filing.report_date,
            len(rows),
            ", ".join(sections),
        )
    return total


def embed_chunks(
    con: duckdb.DuckDBPyConnection,
    embedder: Embedder,
    batch_size: int = 50,
    tickers: list[str] | None = None,
) -> int:
    """Embed every chunk that has no up-to-date embedding. Safe to stop and re-run."""
    # Remove embeddings whose chunk no longer exists (e.g. after re-chunking).
    con.execute("DELETE FROM embeddings WHERE chunk_id NOT IN (SELECT chunk_id FROM chunks)")

    pending = query(
        con,
        """
        SELECT k.chunk_id, k.text, md5(k.text) AS text_hash
        FROM chunks AS k
        JOIN companies AS c USING (cik)
        LEFT JOIN embeddings AS e
          ON e.chunk_id = k.chunk_id AND e.model = ? AND e.text_hash = md5(k.text)
        WHERE e.chunk_id IS NULL                       -- no current embedding
          AND (? IS NULL OR list_contains(?, c.ticker))
        ORDER BY k.chunk_id
        """,
        [embedder.model, tickers, tickers],
    )
    logger.info("%d chunks need embedding", len(pending))

    done = 0
    for start in range(0, len(pending), batch_size):
        batch = pending.iloc[start : start + batch_size]
        vectors = embedder.embed_documents(batch["text"].tolist())
        save_embeddings(
            con, batch["chunk_id"].tolist(), batch["text_hash"].tolist(), embedder.model, vectors
        )  # saved per batch: progress survives a crash
        done += len(batch)
        logger.info("Embedded %d / %d chunks", done, len(pending))
    return done
