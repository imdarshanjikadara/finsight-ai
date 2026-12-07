"""Split 10-K sections into chunks for retrieval.

Two steps: lines -> typed blocks (heading / prose / table), then blocks -> chunks.
"""

import re
from dataclasses import dataclass

CHARS_PER_TOKEN = 4  # rough rule of thumb for English text
PROSE_MIN_CHARS = 80  # shorter lines are headings or pieces of tables
MAX_HEADING_CHARS = 100
DEFAULT_MAX_TOKENS = 500


def estimate_tokens(text: str) -> int:
    """Approximate token count (real tokenizers differ slightly)."""
    return max(1, len(text) // CHARS_PER_TOKEN)


@dataclass(frozen=True)
class Block:
    kind: str  # "heading", "prose" or "table"
    text: str


@dataclass(frozen=True)
class Chunk:
    index: int  # position within the section
    heading: str | None  # the heading this chunk falls under
    text: str
    n_tokens: int


def _looks_like_heading(line: str) -> bool:
    """A short title-like line: starts with a capital, no closing punctuation, mostly letters."""
    return (
        len(line) <= MAX_HEADING_CHARS
        and line[:1].isupper()
        and not line.endswith((".", ",", ";", ":"))
        and sum(c.isdigit() for c in line) < len(line) / 2
    )


def to_blocks(text: str) -> list[Block]:
    """Group a section's lines into heading, prose and table blocks."""
    blocks: list[Block] = []
    short_lines: list[str] = []

    def flush() -> None:
        """Turn a run of short lines into a table block, plus a heading if it ends with one."""
        if not short_lines:
            return
        *rest, last = short_lines
        if _looks_like_heading(last):
            if rest:
                blocks.append(Block("table", " | ".join(rest)))
            blocks.append(Block("heading", last))
        else:
            blocks.append(Block("table", " | ".join(short_lines)))
        short_lines.clear()

    for line in text.split("\n"):
        if len(line) >= PROSE_MIN_CHARS:
            flush()  # a paragraph ends any run of short lines
            blocks.append(Block("prose", line))
        else:
            short_lines.append(line)
    flush()
    return blocks


def _split_long(text: str, max_tokens: int) -> list[str]:
    """Split text that's too long at sentence boundaries."""
    if estimate_tokens(text) <= max_tokens:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        if current and estimate_tokens(f"{current} {sentence}") > max_tokens:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def chunk_section(text: str, max_tokens: int = DEFAULT_MAX_TOKENS) -> list[Chunk]:
    """Split one section into chunks of at most ~max_tokens, starting anew at each heading."""
    chunks: list[Chunk] = []
    current: list[str] = []
    heading: str | None = None

    def emit() -> None:
        if current:
            body = "\n".join(current)
            chunks.append(Chunk(len(chunks), heading, body, estimate_tokens(body)))
            current.clear()

    for block in to_blocks(text):
        if block.kind == "heading":
            emit()  # a new topic starts a new chunk
            heading = block.text
            continue
        for piece in _split_long(block.text, max_tokens):
            if current and estimate_tokens("\n".join([*current, piece])) > max_tokens:
                emit()
            current.append(piece)
    emit()
    return chunks
