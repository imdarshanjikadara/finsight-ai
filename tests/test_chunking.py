"""Tests for splitting sections into blocks and chunks."""

from finsight.rag.chunking import chunk_section, to_blocks

# A realistic paragraph (over 80 characters, so it counts as prose).
PROSE = "Revenue increased because vehicle deliveries grew strongly across all regions this year."


def test_blocks_are_classified_as_heading_prose_or_table():
    text = "\n".join(["Revenues", PROSE, "2025", "2024", "$ 100", PROSE])
    assert [b.kind for b in to_blocks(text)] == ["heading", "prose", "table", "prose"]


def test_table_cells_are_joined_onto_one_line():
    text = "\n".join([PROSE, "2025", "2024", "$ 100", PROSE])
    tables = [b.text for b in to_blocks(text) if b.kind == "table"]
    assert tables == ["2025 | 2024 | $ 100"]


def test_each_heading_starts_a_new_chunk_and_labels_it():
    text = "\n".join(["Revenues", PROSE, "Costs", PROSE])
    chunks = chunk_section(text)
    assert [c.heading for c in chunks] == ["Revenues", "Costs"]


def test_chunks_stay_under_the_token_limit():
    text = "\n".join(["Revenues"] + [PROSE] * 20)
    chunks = chunk_section(text, max_tokens=100)
    assert len(chunks) > 1
    assert all(c.n_tokens <= 100 for c in chunks)
    assert all(c.heading == "Revenues" for c in chunks)  # all under the same heading


def test_long_paragraph_is_split_at_sentence_boundaries():
    long_paragraph = " ".join(["This sentence is about forty characters."] * 30)
    chunks = chunk_section(long_paragraph, max_tokens=100)
    assert len(chunks) >= 3
    assert all(c.text.endswith(".") for c in chunks)  # no sentence cut in half
