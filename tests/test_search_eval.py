"""Tests for the search evaluation, with a small index and a fake model."""

import json

import numpy as np
import pandas as pd
import pytest

from finsight.evals.search_eval import (
    ModeResult,
    SearchQuestion,
    compare,
    evaluate_search,
    format_results,
    is_prose,
    same_passage,
    sample_passages,
    write_questions,
)
from finsight.rag.embeddings import normalize
from finsight.rag.generation import Generation
from finsight.rag.search import ChunkIndex

PROSE = "Our suppliers may raise prices and this could reduce the margins that we earn. " * 8


def make_index(rows):
    """rows: (ticker, report_date, body, vector)"""
    metadata = pd.DataFrame(
        {
            "chunk_id": [str(n) for n in range(len(rows))],
            "ticker": [r[0] for r in rows],
            "section": ["mdna"] * len(rows),
            "report_date": [r[1] for r in rows],
            "heading": [None] * len(rows),
            "text": [f"header\n{r[2]}" for r in rows],
        }
    )
    return ChunkIndex(metadata, normalize(np.array([r[3] for r in rows], dtype=np.float32)))


class FakeEmbedder:
    calls = 0

    def embed_query(self, text):
        self.calls += 1
        return np.array([1.0, 0.0], dtype=np.float32)


@pytest.mark.parametrize(
    ("text", "ok"),
    [(PROSE, True), ("Too short.", False), ("Revenue | 120 | 340 | 12% | " * 40, False)],
)
def test_only_prose_is_used_for_questions(text, ok):
    assert is_prose(text) is ok


def test_sample_uses_the_newest_filing_and_is_repeatable():
    rows = [("A", "2024-12-31", f"old {PROSE}", [1, 0])]
    rows += [("A", "2025-12-31", f"new{n} {PROSE}", [1, 0]) for n in range(5)]
    sample = sample_passages(make_index(rows), per_company=2, seed=1)
    assert len(sample) == 2
    assert all(ticker == "A" and text.startswith("new") for ticker, text in sample)
    assert sample == sample_passages(make_index(rows), per_company=2, seed=1)


def test_unusable_and_broken_drafts_are_skipped():
    replies = [
        json.dumps({"question": "Good?", "usable": True}),
        json.dumps({"question": "Vague?", "usable": False}),
        "not json",
    ]

    class FakeGenerator:
        def generate(self, system, prompt, schema):
            return Generation(replies.pop(0), 1, 1)

    questions = list(write_questions([("A", "p1"), ("B", "p2"), ("C", "p3")], FakeGenerator()))
    assert [(q.question, q.passage) for q in questions] == [("Good?", "p1")]


def test_almost_the_same_text_counts_as_the_same_passage():
    assert same_passage(PROSE + "in 2025", PROSE + "in 2024")
    assert not same_passage("tariffs raise our costs", "our costs of cloud servers")
    assert not same_passage("", "")


def test_vector_and_keyword_search_can_disagree():
    index = make_index(
        [
            ("A", "2025-12-31", "battery cells cost more", [0, 1]),  # the right words
            ("A", "2025-12-31", "something else entirely", [1, 0]),  # the closest vector
        ]
    )
    q = SearchQuestion(id="1", question="battery", ticker="A", passage="battery cells cost more")
    embedder = FakeEmbedder()
    results = evaluate_search([q], index, embedder, use_filter=True)
    assert results["vector"].ranks == [2]
    assert results["keyword"].ranks == [1]
    assert embedder.calls == 1  # shared by all modes


def test_the_same_text_from_another_company_is_not_a_hit():
    index = make_index([("B", "2025-12-31", "battery cells cost more", [1, 0])])
    q = SearchQuestion(id="1", question="battery", ticker="A", passage="battery cells cost more")
    assert evaluate_search([q], index, FakeEmbedder(), use_filter=False)["hybrid"].ranks == [None]


def test_scores():
    result = ModeResult([1, 2, 7, None])
    assert [result.hits(k) for k in (1, 5, 10)] == [1, 2, 3]
    assert result.mrr == pytest.approx((1 + 1 / 2 + 1 / 7) / 4)
    assert "50%" in format_results({"hybrid": result})


def test_compare_counts_only_the_differences():
    assert compare(ModeResult([1, None, 3, 9]), ModeResult([2, 1, None, 1])) == (1, 2)
