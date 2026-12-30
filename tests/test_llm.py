"""Tests for the shared Gemini call: retries and token counting, without waiting or paying."""

from types import SimpleNamespace

import pytest
from google.genai import errors

from finsight import llm


class FlakyClient:
    """Fails with the given error codes first, then succeeds."""

    def __init__(self, *codes):
        self.codes = list(codes)
        self.calls = 0
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls += 1
        if self.codes:
            raise errors.APIError(self.codes.pop(0), {"error": {"message": "failed"}})
        return "ok"


@pytest.fixture
def waits(monkeypatch):
    """Record the waits instead of sleeping."""
    recorded = []
    monkeypatch.setattr(llm.time, "sleep", recorded.append)
    return recorded


def test_temporary_errors_are_retried_with_growing_waits(waits):
    client = FlakyClient(429, 503)
    assert llm.generate_with_retry(client, "m", "q", None) == "ok"
    assert waits == [5, 10]


def test_permanent_errors_are_not_retried(waits):
    client = FlakyClient(400)
    with pytest.raises(errors.APIError):
        llm.generate_with_retry(client, "m", "q", None)
    assert (client.calls, waits) == (1, [])


def test_gives_up_after_max_retries(waits):
    client = FlakyClient(503, 503, 503)
    with pytest.raises(errors.APIError):
        llm.generate_with_retry(client, "m", "q", None, max_retries=2)
    assert client.calls == 3


def test_thinking_tokens_count_as_output():
    usage = SimpleNamespace(
        prompt_token_count=100, candidates_token_count=10, thoughts_token_count=5
    )
    assert llm.token_counts(SimpleNamespace(usage_metadata=usage)) == (100, 15)
    assert llm.token_counts(SimpleNamespace(usage_metadata=None)) == (0, 0)
