"""HTTP client for SEC EDGAR that follows the SEC's fair-access rules."""

import time

import httpx

from finsight.config import get_settings

DATA_BASE_URL = "https://data.sec.gov"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"

# Status codes worth retrying: rate limited, or a temporary server error.
RETRY_STATUS_CODES = {429, 500, 502, 503, 504}


def format_cik(cik: int | str) -> str:
    """Return a CIK as the 10-digit, zero-padded string the SEC API expects."""
    return str(int(cik)).zfill(10)


class SECClient:
    """Fetches JSON from SEC EDGAR with rate limiting and retries."""

    def __init__(
        self,
        user_agent: str | None = None,
        max_requests_per_second: float = 8.0,
        max_retries: int = 3,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._client = httpx.Client(
            headers={"User-Agent": user_agent or get_settings().sec_user_agent},
            timeout=30.0,
            transport=transport,
            follow_redirects=True,
        )
        self._min_interval = 1.0 / max_requests_per_second
        self._max_retries = max_retries
        self._last_request_time = 0.0

    def _wait_for_rate_limit(self) -> None:
        """Sleep just long enough to stay under the request-per-second limit."""
        elapsed = time.monotonic() - self._last_request_time
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request_time = time.monotonic()

    def _get(self, url: str) -> httpx.Response:
        """GET a URL, retrying temporary failures. Shared by get_json and get_text."""
        for attempt in range(self._max_retries + 1):
            self._wait_for_rate_limit()
            response = self._client.get(url)
            if response.status_code in RETRY_STATUS_CODES and attempt < self._max_retries:
                time.sleep(2**attempt)  # exponential backoff: 1s, 2s, 4s
                continue
            response.raise_for_status()  # raises an error for any remaining 4xx/5xx
            return response
        raise RuntimeError("Retry loop ended without returning")  # should never happen

    def get_json(self, url: str) -> dict:
        """GET a URL and return its JSON."""
        return self._get(url).json()

    def get_text(self, url: str) -> str:
        """GET a URL and return its body as text (e.g. a filing's HTML)."""
        return self._get(url).text

    # --- Convenience methods for the endpoints we use ---

    def company_tickers(self) -> dict:
        """All listed companies with their ticker and CIK."""
        return self.get_json(TICKERS_URL)

    def submissions(self, cik: int | str) -> dict:
        """A company's profile and its list of recent filings."""
        return self.get_json(f"{DATA_BASE_URL}/submissions/CIK{format_cik(cik)}.json")

    def company_facts(self, cik: int | str) -> dict:
        """Every XBRL financial fact a company has reported."""
        return self.get_json(f"{DATA_BASE_URL}/api/xbrl/companyfacts/CIK{format_cik(cik)}.json")

    # --- Context manager: `with SECClient() as client:` closes the connection automatically ---

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "SECClient":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
