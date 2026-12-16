"""Semantic search over chunk embeddings: exact nearest-neighbour search in memory."""

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

from finsight.data.database import query


@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    score: float  # cosine similarity: higher = more similar
    ticker: str
    section: str
    report_date: str
    heading: str | None
    text: str  # includes the context header on the first line


class VectorIndex:
    """All chunk vectors in one matrix, with their metadata, for fast exact search."""

    def __init__(self, metadata: pd.DataFrame, vectors: np.ndarray) -> None:
        if len(metadata) != len(vectors):  # rows must line up one-to-one
            raise ValueError(f"{len(metadata)} metadata rows but {len(vectors)} vectors")
        self.metadata = metadata.reset_index(drop=True)
        self.vectors = vectors

    @classmethod
    def load(cls, con: duckdb.DuckDBPyConnection, model: str) -> "VectorIndex":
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

    def search(
        self,
        query_vector: np.ndarray,
        k: int = 5,
        tickers: list[str] | None = None,
        sections: list[str] | None = None,
    ) -> list[SearchResult]:
        """The k chunks most similar to the query, after applying the filters."""
        # Pre-filter: decide which rows are allowed BEFORE ranking.
        mask = np.ones(len(self.metadata), dtype=bool)
        if tickers:
            mask &= self.metadata["ticker"].isin([t.upper() for t in tickers]).to_numpy()
        if sections:
            mask &= self.metadata["section"].isin(sections).to_numpy()
        candidates = np.flatnonzero(mask)
        if len(candidates) == 0:
            return []

        # Vectors are normalized, so the dot product IS the cosine similarity.
        scores = self.vectors[candidates] @ query_vector
        top = np.argsort(-scores)[:k]
        rows = self.metadata.iloc[candidates[top]]
        return [
            SearchResult(
                chunk_id=row.chunk_id,
                score=float(score),
                ticker=row.ticker,
                section=row.section,
                report_date=row.report_date,
                heading=row.heading,
                text=row.text,
            )
            for row, score in zip(rows.itertuples(), scores[top], strict=True)
        ]
