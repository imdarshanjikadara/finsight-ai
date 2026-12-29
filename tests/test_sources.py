"""Tests for numbering evidence and checking citations."""

from finsight.agent.sources import SourceLog, check_citations, extract_source_ids
from finsight.rag.search import SearchResult


def passage(chunk_id):
    return SearchResult(chunk_id, 0.5, "AAA", "mdna", "2025-12-31", None, "header\ntext")


def test_passages_and_tables_are_numbered_separately():
    log = SourceLog()
    assert log.add_passage(passage("a")) == "S1"
    assert log.add_table({"ticker": "AAA"}) == "F1"
    assert log.add_passage(passage("b")) == "S2"


def test_a_passage_seen_twice_keeps_its_first_id():
    log = SourceLog()
    log.add_passage(passage("a"))
    log.add_passage(passage("b"))
    assert log.add_passage(passage("a")) == "S1"
    assert len(log.passages) == 2


def test_ids_in_all_citation_formats():
    text = "Revenue rose [F1]. Costs too [S1][S2]. Both [S2, F1]. Not a citation [1]."
    assert extract_source_ids(text) == ["F1", "S1", "S2"]


def test_check_citations_separates_real_and_invented_ids():
    log = SourceLog()
    log.add_passage(passage("a"))
    log.add_table({"ticker": "AAA"})
    assert check_citations("A [S1]. B [F1]. C [S7]. D [F2].", log) == (["S1", "F1"], ["S7", "F2"])


def test_calculations_get_c_ids_and_can_be_cited():
    log = SourceLog()
    assert log.add_calculation("1 + 1", 2.0) == "C1"
    assert log.get("C1") == {"expression": "1 + 1", "result": 2.0}
    assert check_citations("Two [C1]. Three [C2].", log) == (["C1"], ["C2"])
