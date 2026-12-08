"""Turn text into embedding vectors: a provider-agnostic interface plus a Gemini implementation."""

import logging
import time
from typing import Protocol

import numpy as np
from google import genai
from google.genai import errors, types

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    """Anything that can embed documents and queries. The rest of the code depends only on this."""

    model: str
    dims: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each vector to length 1, so cosine similarity is a plain dot product."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def as_document_text(text: str) -> str:
    """Gemini Embedding 2 document format. Our first line is the chunk's context header."""
    title, _, body = text.partition("\n")
    if not body:
        title, body = "none", text
    return f"title: {title} | text: {body}"


class GeminiEmbedder:
    """Embeds text with the Gemini API, pacing requests and retrying when rate-limited."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-2",
        dims: int = 768,
        texts_per_minute: int | None = None,
        max_retries: int = 6,
    ) -> None:
        self._client = genai.Client(api_key=api_key)
        self.model = model
        self.dims = dims
        self._max_retries = max_retries
        self._seconds_per_text = 60 / texts_per_minute if texts_per_minute else 0.0
        self._next_allowed = 0.0

    @property
    def _uses_text_prefixes(self) -> bool:
        """Embedding 2 takes the task inside the text; older models use a task_type setting."""
        return self.model.startswith("gemini-embedding-2")

    def _pace(self, n_texts: int) -> None:
        """Wait just long enough to stay under the texts-per-minute quota."""
        now = time.monotonic()
        if now < self._next_allowed:
            time.sleep(self._next_allowed - now)
        self._next_allowed = max(now, self._next_allowed) + n_texts * self._seconds_per_text

    def _embed(self, texts: list[str], task_type: str | None) -> np.ndarray:
        config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dims)
        # One Content per text: gemini-embedding-2 would otherwise merge them into ONE vector.
        contents = [types.Content(parts=[types.Part.from_text(text=t)]) for t in texts]
        for attempt in range(self._max_retries + 1):
            self._pace(len(texts))
            try:
                result = self._client.models.embed_content(
                    model=self.model, contents=contents, config=config
                )
            except errors.ClientError as exc:
                if exc.code != 429 or attempt == self._max_retries:
                    raise  # only "too many requests" is worth retrying
                wait = min(60, 15 * 2**attempt)  # 15s, 30s, 60s...
                logger.warning("Rate limited by the embedding API; waiting %ds", wait)
                time.sleep(wait)
                continue
            if len(result.embeddings) != len(texts):  # never mismatch vectors and chunks silently
                raise RuntimeError(
                    f"Expected {len(texts)} embeddings, got {len(result.embeddings)}"
                )
            vectors = np.array([e.values for e in result.embeddings], dtype=np.float32)
            return normalize(vectors)  # reduced-size vectors must be re-normalized
        raise RuntimeError("Retry loop ended without returning")

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if self._uses_text_prefixes:
            return self._embed([as_document_text(t) for t in texts], task_type=None)
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> np.ndarray:
        if self._uses_text_prefixes:
            return self._embed([f"task: search result | query: {text}"], task_type=None)[0]
        return self._embed([text], "RETRIEVAL_QUERY")[0]
