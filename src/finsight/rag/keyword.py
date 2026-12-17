"""BM25 keyword search: rank documents by how well their WORDS match the query."""

import math
import re
from collections import Counter

TOKEN = re.compile(r"[a-z0-9]+")
# Very common words that carry almost no meaning for search.
STOPWORDS = frozenset(
    "a an and are as at be by did do does for from has have how in is it its of on or our "
    "that the their this to was we were what which with".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers, without stopwords."""
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    """A small BM25 index: an inverted index (word -> chunks containing it) plus lengths."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_lengths: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = {}  # word -> [(doc_id, count)]
        for doc_id, text in enumerate(documents):
            counts = Counter(tokenize(text))
            self.doc_lengths.append(sum(counts.values()))
            for term, count in counts.items():
                self.postings.setdefault(term, []).append((doc_id, count))
        self.n_docs = len(documents)
        self.avg_length = sum(self.doc_lengths) / self.n_docs if self.n_docs else 0.0

    def idf(self, term: str) -> float:
        """Rare words score high, common words score low."""
        df = len(self.postings.get(term, []))
        return math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> dict[int, float]:
        """BM25 score of every document containing at least one query word."""
        scores: dict[int, float] = {}
        for term in set(tokenize(query)):
            idf = self.idf(term)
            for doc_id, tf in self.postings.get(term, []):
                length_norm = 1 - self.b + self.b * self.doc_lengths[doc_id] / self.avg_length
                score = idf * tf * (self.k1 + 1) / (tf + self.k1 * length_norm)
                scores[doc_id] = scores.get(doc_id, 0.0) + score
        return scores


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Combine several rankings using only ranks (their raw scores aren't comparable)."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1 / (k + rank)
    return sorted(fused.items(), key=lambda pair: pair[1], reverse=True)
