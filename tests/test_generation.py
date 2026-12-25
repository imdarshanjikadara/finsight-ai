"""Tests for answer generation, using a fake LLM: no API calls, no cost."""

import json

import numpy as np
import pandas as pd

from finsight.rag.embeddings import normalize
from finsight.rag.generation import (
    Generation,
    answer_question,
    build_prompt,
    extract_citations,
    format_sources,
)
from finsight.rag.search import ChunkIndex


class FakeEmbedder:
    def embed_query(self, text):
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)


class FakeGenerator:
    """Returns a canned answer and records what it was asked."""

    def __init__(self, answer: str, answerable: bool = True):
        self.reply = json.dumps({"answer": answer, "answerable": answerable})
        self.calls: list[tuple[str, str]] = []

    def generate(self, system, prompt, schema):
        self.calls.append((system, prompt))
        return Generation(self.reply, input_tokens=100, output_tokens=20)


def make_index() -> ChunkIndex:
    metadata = pd.DataFrame(
        {
            "chunk_id": ["a", "b"],
            "ticker": ["AAA", "AAA"],
            "section": ["mdna", "risk_factors"],
            "report_date": ["2025-12-31", "2025-12-31"],
            "heading": [None, None],
            "text": ["header\nRevenue rose 10%.", "header\nTariffs raise costs."],
        }
    )
    vectors = normalize(np.array([[1, 0, 0], [0.9, 0.1, 0]], dtype=np.float32))
    return ChunkIndex(metadata, vectors)


def ask(generator, **kwargs):
    return answer_question("Why?", make_index(), FakeEmbedder(), generator, **kwargs)


def test_sources_are_numbered_from_one_with_metadata():
    sources = make_index().search("", np.array([1.0, 0, 0], dtype=np.float32), mode="vector")
    text = format_sources(sources)
    assert '<source id="1" company="AAA" fiscal_year_end="2025-12-31"' in text
    assert '<source id="2"' in text
    assert build_prompt("Why?", sources).endswith("Question: Why?")


def test_citations_in_all_formats_are_found_once_each():
    assert extract_citations("A [1]. B [2][1]. C [3, 4].") == [1, 2, 3, 4]


def test_grounded_answer():
    generator = FakeGenerator("Revenue rose 10% in FY2025 [1].")
    result = ask(generator)
    assert result.grounded
    assert result.cited == [1]
    assert "Revenue rose 10%." in generator.calls[0][1]  # the source text reached the prompt


def test_citation_to_a_missing_source_is_flagged():
    result = ask(FakeGenerator("Profit doubled [9]."))
    assert result.invalid_citations == [9]
    assert not result.grounded


def test_answer_without_citations_is_not_grounded():
    assert not ask(FakeGenerator("Revenue rose.")).grounded


def test_unanswerable_is_passed_through():
    result = ask(FakeGenerator("The sources do not state this.", answerable=False))
    assert not result.answerable
    assert not result.grounded


def test_no_sources_means_no_llm_call():
    generator = FakeGenerator("unused")
    result = ask(generator, tickers=["ZZZ"])
    assert not result.answerable
    assert generator.calls == []
