"""Calling Gemini: retries and token counting, shared by everything that generates text."""

import logging
import time

from google.genai import errors

logger = logging.getLogger(__name__)

RETRY_CODES = {429, 500, 503}  # rate limit, temporary server errors


def generate_with_retry(client, model: str, contents, config, max_retries: int = 3):
    """One generate_content call, waiting 5, 10, 20... seconds after temporary errors."""
    for attempt in range(max_retries + 1):
        try:
            return client.models.generate_content(model=model, contents=contents, config=config)
        except errors.APIError as exc:
            if exc.code not in RETRY_CODES or attempt == max_retries:
                raise
            wait = 5 * 2**attempt
            logger.warning("Gemini returned %s; retrying in %ss", exc.code, wait)
            time.sleep(wait)
    raise AssertionError("unreachable")


def token_counts(response) -> tuple[int, int]:
    """(input, output) tokens. Thinking tokens count as output, because they're billed as output."""
    usage = response.usage_metadata
    if usage is None:
        return 0, 0
    output = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
    return usage.prompt_token_count or 0, output
