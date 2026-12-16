"""Tests for vector search, using a tiny hand-made index."""

import numpy as np
import pandas as pd
import pytest

from finsight.rag.embeddings import normalize
from finsight.rag.search import VectorIndex

QUERY = np.array([1.0, 0.0, 0.0], dtype=np.float32)


def make_index() -> VectorIndex:
    metadata = pd.DataFrame(
        {
            "chunk_id": ["a", "b", "c"],
            "ticker": ["AAA", "AAA", "BBB"],
            "section": ["mdna", "risk_factors", "mdna"],
            "report_date": ["2025-12-31"] * 3,
            "heading": [None, "Risks", None],
            "text": ["header\nalpha", "header\nbeta", "header\ngamma"],
        }
    )
    # "a" points exactly along the query, "c" almost, "b" at a right angle.
    vectors = normalize(np.array([[1, 0, 0], [0, 1, 0], [0.9, 0.1, 0]], dtype=np.float32))
    return VectorIndex(metadata, vectors)


def test_results_are_ranked_by_similarity():
    results = make_index().search(QUERY, k=3)
    assert [r.chunk_id for r in results] == ["a", "c", "b"]
    assert results[0].score > results[1].score > results[2].score


def test_k_limits_the_number_of_results():
    assert len(make_index().search(QUERY, k=2)) == 2


def test_ticker_filter_is_applied_before_ranking():
    results = make_index().search(QUERY, k=3, tickers=["bbb"])  # case-insensitive
    assert [r.chunk_id for r in results] == ["c"]


def test_section_filter():
    results = make_index().search(QUERY, k=3, sections=["risk_factors"])
    assert [r.chunk_id for r in results] == ["b"]


def test_filter_matching_nothing_returns_empty_list():
    assert make_index().search(QUERY, tickers=["ZZZ"]) == []


def test_mismatched_metadata_and_vectors_are_rejected():
    with pytest.raises(ValueError):
        VectorIndex(pd.DataFrame({"chunk_id": ["a"]}), np.zeros((2, 3), dtype=np.float32))
