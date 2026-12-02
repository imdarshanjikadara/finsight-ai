"""Tests for the SEC client, using a fake network (no real HTTP requests)."""

import httpx
import pytest

from finsight.data.sec_client import SECClient, format_cik

TEST_URL = "https://data.sec.gov/test.json"


def make_client(handler) -> SECClient:
    """Build a client whose requests go to `handler` instead of the internet."""
    return SECClient(
        user_agent="Test User test@example.com",
        transport=httpx.MockTransport(handler),
    )


@pytest.fixture
def no_sleep(monkeypatch):
    """Make time.sleep instant, so retry tests don't actually wait."""
    monkeypatch.setattr("time.sleep", lambda seconds: None)


def test_format_cik_pads_to_ten_digits():
    assert format_cik(320193) == "0000320193"
    assert format_cik("789019") == "0000789019"


def test_sends_required_user_agent_header():
    seen = {}

    def handler(request):
        seen["user_agent"] = request.headers["User-Agent"]
        return httpx.Response(200, json={"ok": True})

    with make_client(handler) as client:
        assert client.get_json(TEST_URL) == {"ok": True}
    assert seen["user_agent"] == "Test User test@example.com"


def test_retries_after_rate_limit_then_succeeds(no_sleep):
    responses = iter([httpx.Response(429), httpx.Response(200, json={"ok": True})])
    calls = []

    def handler(request):
        calls.append(request)
        return next(responses)

    with make_client(handler) as client:
        assert client.get_json(TEST_URL) == {"ok": True}
    assert len(calls) == 2  # one failed attempt, one success


def test_gives_up_after_max_retries(no_sleep):
    def handler(request):
        return httpx.Response(503)

    with make_client(handler) as client, pytest.raises(httpx.HTTPStatusError):
        client.get_json(TEST_URL)


def test_does_not_retry_not_found(no_sleep):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(404)

    with make_client(handler) as client, pytest.raises(httpx.HTTPStatusError):
        client.get_json(TEST_URL)
    assert len(calls) == 1  # a 404 is permanent, so it must not be retried
