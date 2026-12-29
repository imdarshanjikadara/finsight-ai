"""Number the evidence the agent saw, so its answer can cite it and we can check the citations."""

import re
from dataclasses import dataclass, field
from typing import Any

from finsight.rag.search import SearchResult

# [S1], [F2], [C1], [S1][F2] and [S1, F2]
CITATION = re.compile(r"\[([SFC]\d+(?:\s*,\s*[SFC]\d+)*)\]")


@dataclass
class SourceLog:
    """Passages (S1, ...), financial tables (F1, ...) and calculations (C1, ...) of one question."""

    passages: list[SearchResult] = field(default_factory=list)
    tables: list[dict[str, Any]] = field(default_factory=list)
    calculations: list[dict[str, Any]] = field(default_factory=list)

    def add_passage(self, result: SearchResult) -> str:
        """The passage's id. A passage seen before keeps its first id."""
        for n, seen in enumerate(self.passages, start=1):
            if seen.chunk_id == result.chunk_id:
                return f"S{n}"
        self.passages.append(result)
        return f"S{len(self.passages)}"

    def add_table(self, description: dict[str, Any]) -> str:
        self.tables.append(description)
        return f"F{len(self.tables)}"

    def add_calculation(self, expression: str, result: float) -> str:
        self.calculations.append({"expression": expression, "result": result})
        return f"C{len(self.calculations)}"

    def get(self, source_id: str) -> SearchResult | dict[str, Any] | None:
        items = {"S": self.passages, "F": self.tables, "C": self.calculations}[source_id[0]]
        n = int(source_id[1:])
        return items[n - 1] if 1 <= n <= len(items) else None


def extract_source_ids(text: str) -> list[str]:
    """Every cited id, once each, in the order first cited."""
    ids: list[str] = []
    for match in CITATION.finditer(text):
        for part in match.group(1).split(","):
            source_id = part.strip()
            if source_id not in ids:
                ids.append(source_id)
    return ids


def check_citations(answer: str, log: SourceLog) -> tuple[list[str], list[str]]:
    """(valid, invalid) cited ids: valid ones point at evidence the agent really saw."""
    cited = extract_source_ids(answer)
    valid = [s for s in cited if log.get(s) is not None]
    return valid, [s for s in cited if s not in valid]
