"""Tests for BM25 keyword search and rank fusion."""

from finsight.rag.keyword import BM25, reciprocal_rank_fusion, tokenize


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("What are the RISKS of Optimus?") == ["risks", "optimus"]


def test_exact_term_is_required():
    bm25 = BM25(["Tesla is developing Optimus robots.", "Optum serves patients."])
    assert set(bm25.scores("Optimus")) == {0}  # "Optum" is a different word


def test_rare_words_count_more_than_common_ones():
    docs = ["optimus robot", "robot arm", "robot factory", "robot design"]
    bm25 = BM25(docs)
    assert bm25.idf("optimus") > bm25.idf("robot")
    scores = bm25.scores("optimus robot")
    assert max(scores, key=scores.get) == 0


def test_shorter_document_wins_with_same_term_count():
    bm25 = BM25(["tariffs rose", "tariffs rose while many other unrelated things also happened"])
    scores = bm25.scores("tariffs")
    assert scores[0] > scores[1]


def test_rrf_prefers_agreement_between_rankings():
    # 2 is ranked well by both; 1 is first in one ranking but last in the other.
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 3, 1]])
    assert fused[0][0] == 2
