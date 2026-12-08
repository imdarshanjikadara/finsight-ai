"""Tests for embedding chunks, using a fake embedder (no API calls)."""

from datetime import date

import numpy as np

from finsight.data.database import save_company, save_filing
from finsight.data.filings import Filing
from finsight.rag.embeddings import as_document_text, normalize
from finsight.rag.indexing import build_chunks, embed_chunks

PROSE = "Revenue increased because vehicle deliveries grew strongly across all regions this year."


class FakeEmbedder:
    """Same methods as GeminiEmbedder; returns cheap, deterministic vectors."""

    model = "fake-model"
    dims = 3

    def __init__(self):
        self.texts_seen: list[str] = []

    def embed_documents(self, texts):
        self.texts_seen += texts
        return normalize(np.array([[len(t), 1.0, 0.0] for t in texts], dtype=np.float32))

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def store_chunks(con):
    save_company(con, cik=1, name="Test Co", ticker="TST")
    filing = Filing(
        cik=1,
        accession="A-1",
        form="10-K",
        filed=date(2025, 2, 1),
        report_date=date(2024, 12, 31),
        primary_document="doc.htm",
    )
    save_filing(
        con,
        1,
        filing,
        {"mdna": "\n".join(["Revenues", PROSE, "Costs", PROSE]), "full_text": "ignored"},
    )
    build_chunks(con, min_tokens=1)


def test_normalize_makes_vectors_length_one():
    vectors = normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(np.linalg.norm(vectors[0]), 1.0)
    assert np.allclose(vectors[1], 0.0)  # a zero vector stays zero instead of dividing by 0


def test_second_run_embeds_nothing_new(con):
    store_chunks(con)
    embedder = FakeEmbedder()
    assert embed_chunks(con, embedder) == 2
    assert embed_chunks(con, embedder) == 0  # resumable: nothing left to do
    assert len(embedder.texts_seen) == 2


def test_changed_chunk_text_is_embedded_again(con):
    store_chunks(con)
    embed_chunks(con, FakeEmbedder())
    con.execute("UPDATE chunks SET text = text || ' (revised)' WHERE heading = 'Costs'")
    assert embed_chunks(con, FakeEmbedder()) == 1  # only the changed chunk


def test_switching_model_re_embeds_everything(con):
    store_chunks(con)
    embed_chunks(con, FakeEmbedder())
    other = FakeEmbedder()
    other.model = "another-model"
    assert embed_chunks(con, other) == 2


def test_document_text_uses_header_as_title():
    text = "Tesla, Inc. (TSLA) | 10-K | MD&A | Revenues\nRevenue grew 3%."
    assert as_document_text(text) == (
        "title: Tesla, Inc. (TSLA) | 10-K | MD&A | Revenues | text: Revenue grew 3%."
    )


def test_document_without_header_gets_title_none():
    assert as_document_text("Just one line.") == "title: none | text: Just one line."
