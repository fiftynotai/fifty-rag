"""POST with retries, shared by every client that calls a model API."""

from __future__ import annotations

import logging
import random
import time
from typing import Any, Final

import httpx

_log: Final = logging.getLogger(__name__)

_RETRIED_STATUS: Final[frozenset[int]] = frozenset({408, 429, 500, 502, 503, 504, 529})
_MAX_WAIT: Final[float] = 60.0


def post_json(
    client: httpx.Client,
    url: str,
    *,
    body: dict[str, Any],
    headers: dict[str, str],
    max_retries: int,
) -> httpx.Response:
    """Send ``body``, trying again when the server is busy or cannot be reached.

    Waits as long as a ``Retry-After`` header says, else about 1, 2, 4... seconds, and never
    more than a minute.

    Raises:
        httpx.HTTPError: If the last try could not reach the server.
    """
    for attempt in range(max_retries + 1):
        wait = min(_MAX_WAIT, 2.0**attempt) * random.uniform(0.75, 1.25)
        try:
            response = client.post(url, json=body, headers=headers)
        except httpx.TransportError as exc:
            if attempt == max_retries:
                raise
            reason = type(exc).__name__
        else:
            if response.status_code not in _RETRIED_STATUS or attempt == max_retries:
                return response
            reason = f"HTTP {response.status_code}"
            asked = response.headers.get("retry-after", "")
            if asked.isdecimal():
                wait = float(asked)
        wait = min(wait, _MAX_WAIT)
        _log.debug("http.retry reason=%s attempt=%s wait=%.1f", reason, attempt + 1, wait)
        time.sleep(wait)
    raise ValueError(f"max_retries must be 0 or more, got {max_retries}")


__all__ = ["post_json"]
