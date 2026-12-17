"""Tests for chunk search (vector, keyword, hybrid), using a tiny hand-made index."""

import numpy as np
import pandas as pd
import pytest

from finsight.rag.embeddings import normalize
from finsight.rag.search import ChunkIndex

QUERY = np.array([1.0, 0.0, 0.0], dtype=np.float32)


def make_index() -> ChunkIndex:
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
    return ChunkIndex(metadata, vectors)


def test_vector_results_are_ranked_by_similarity():
    results = make_index().search("", QUERY, k=3, mode="vector")
    assert [r.chunk_id for r in results] == ["a", "c", "b"]


def test_k_limits_the_number_of_results():
    assert len(make_index().search("", QUERY, k=2, mode="vector")) == 2


def test_ticker_filter_is_applied_before_ranking():
    results = make_index().search("", QUERY, k=3, tickers=["bbb"], mode="vector")
    assert [r.chunk_id for r in results] == ["c"]


def test_section_filter():
    results = make_index().search("", QUERY, k=3, sections=["risk_factors"], mode="vector")
    assert [r.chunk_id for r in results] == ["b"]


def test_keyword_mode_needs_no_vector():
    results = make_index().search("gamma", mode="keyword")
    assert [r.chunk_id for r in results] == ["c"]


def test_hybrid_lifts_a_strong_keyword_match():
    # Vectors alone rank "b" last; the exact word "beta" lifts it to the top.
    results = make_index().search("beta", QUERY, k=3, mode="hybrid")
    assert results[0].chunk_id == "b"


def test_identical_text_from_another_year_is_shown_once():
    metadata = pd.DataFrame(
        {
            "chunk_id": ["y2025", "y2026"],
            "ticker": ["AAA", "AAA"],
            "section": ["mdna", "mdna"],
            "report_date": ["2025-12-31", "2026-12-31"],
            "heading": [None, None],
            "text": ["FY2025 header\nsame paragraph", "FY2026 header\nsame paragraph"],
        }
    )
    vectors = normalize(np.array([[1, 0, 0], [1, 0, 0]], dtype=np.float32))
    results = ChunkIndex(metadata, vectors).search("", QUERY, k=5, mode="vector")
    assert len(results) == 1


def test_vector_mode_without_vector_is_rejected():
    with pytest.raises(ValueError):
        make_index().search("alpha", mode="hybrid")


def test_mismatched_metadata_and_vectors_are_rejected():
    with pytest.raises(ValueError):
        ChunkIndex(
            pd.DataFrame({"chunk_id": ["a"], "text": ["x"]}), np.zeros((2, 3), dtype=np.float32)
        )
