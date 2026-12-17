"""Search over chunks: vector, keyword (BM25) or hybrid, with filters and de-duplication."""

from dataclasses import dataclass
from typing import Literal

import duckdb
import numpy as np
import pandas as pd

from finsight.data.database import query
from finsight.rag.keyword import BM25, reciprocal_rank_fusion

Mode = Literal["hybrid", "vector", "keyword"]
CANDIDATE_POOL = 50  # how many results each method contributes before fusion


@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    score: float  # meaning depends on the mode: cosine, BM25 or fused RRF score
    ticker: str
    section: str
    report_date: str
    heading: str | None
    text: str  # includes the context header on the first line


class ChunkIndex:
    """Chunk metadata, vectors and a BM25 index, kept row-aligned for search."""

    def __init__(self, metadata: pd.DataFrame, vectors: np.ndarray) -> None:
        if len(metadata) != len(vectors):  # rows must line up one-to-one
            raise ValueError(f"{len(metadata)} metadata rows but {len(vectors)} vectors")
        self.metadata = metadata.reset_index(drop=True)
        self.vectors = vectors
        texts = self.metadata["text"].tolist()
        self.bm25 = BM25(texts)
        self._bodies = [t.partition("\n")[2] for t in texts]  # text without the header

    @classmethod
    def load(cls, con: duckdb.DuckDBPyConnection, model: str) -> "ChunkIndex":
        """Load every chunk embedded with `model`, plus the metadata needed to filter
        and show it.
        """
        df = query(
            con,
            """
            SELECT k.chunk_id, c.ticker, k.section,
                   strftime(f.report_date, '%Y-%m-%d') AS report_date,
                   k.heading, k.text, e.vector
            FROM embeddings AS e
            JOIN chunks AS k USING (chunk_id)
            JOIN filings AS f ON f.accession = k.accession
            JOIN companies AS c ON c.cik = k.cik
            WHERE e.model = ?
            ORDER BY k.chunk_id
            """,
            [model],
        )
        if df.empty:
            raise ValueError(f"No embeddings for model {model!r}. Run `finsight embed` first.")
        vectors = np.array(df.pop("vector").tolist(), dtype=np.float32)
        return cls(df, vectors)

    def _mask(self, tickers: list[str] | None, sections: list[str] | None) -> np.ndarray:
        """Pre-filter: which rows are allowed, decided BEFORE ranking."""
        mask = np.ones(len(self.metadata), dtype=bool)
        if tickers:
            mask &= self.metadata["ticker"].isin([t.upper() for t in tickers]).to_numpy()
        if sections:
            mask &= self.metadata["section"].isin(sections).to_numpy()
        return mask

    def vector_ranking(self, query_vector: np.ndarray, mask: np.ndarray, n: int):
        candidates = np.flatnonzero(mask)
        if len(candidates) == 0:
            return []
        scores = self.vectors[candidates] @ query_vector  # cosine (vectors are normalized)
        top = np.argsort(-scores)[:n]
        return [(int(candidates[i]), float(scores[i])) for i in top]

    def keyword_ranking(self, query_text: str, mask: np.ndarray, n: int):
        scores = [(row, s) for row, s in self.bm25.scores(query_text).items() if mask[row]]
        return sorted(scores, key=lambda pair: pair[1], reverse=True)[:n]

    def search(
        self,
        query_text: str,
        query_vector: np.ndarray | None = None,
        k: int = 5,
        tickers: list[str] | None = None,
        sections: list[str] | None = None,
        mode: Mode = "hybrid",
    ) -> list[SearchResult]:
        """The k best chunks for the query, after filters, with exact duplicates removed."""
        if mode != "keyword" and query_vector is None:
            raise ValueError(f"mode={mode!r} needs a query_vector")
        mask = self._mask(tickers, sections)

        if mode == "vector":
            ranked = self.vector_ranking(query_vector, mask, CANDIDATE_POOL)
        elif mode == "keyword":
            ranked = self.keyword_ranking(query_text, mask, CANDIDATE_POOL)
        else:
            by_vector = [row for row, _ in self.vector_ranking(query_vector, mask, CANDIDATE_POOL)]
            by_keyword = [row for row, _ in self.keyword_ranking(query_text, mask, CANDIDATE_POOL)]
            ranked = reciprocal_rank_fusion([by_vector, by_keyword])
        return self._top_unique(ranked, k)

    def _top_unique(self, ranked: list[tuple[int, float]], k: int) -> list[SearchResult]:
        """Take the best k, skipping text already shown (e.g. repeated in last year's 10-K)."""
        results: list[SearchResult] = []
        seen: set[str] = set()
        for row, score in ranked:
            body = self._bodies[row]
            if body in seen:
                continue
            seen.add(body)
            r = self.metadata.iloc[row]
            results.append(
                SearchResult(
                    chunk_id=r.chunk_id,
                    score=score,
                    ticker=r.ticker,
                    section=r.section,
                    report_date=r.report_date,
                    heading=r.heading,
                    text=r.text,
                )
            )
            if len(results) == k:
                break
        return results
