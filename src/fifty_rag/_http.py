"""What every client of a model API shares: its settings, retries and errors."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Mapping
from typing import Any, Final

import httpx

from fifty_rag.errors import RagError

_log: Final = logging.getLogger(__name__)

_RETRIED_STATUS: Final[frozenset[int]] = frozenset({408, 429, 500, 502, 503, 504, 529})
_MAX_WAIT: Final[float] = 60.0
_HINTS: Final[dict[int, str]] = {
    400: ", check the model and the options",
    401: ", check the api_key",
    402: ", the account has no credit left",
    403: ", check what the api_key may do",
    404: ", check the base_url and the model",
}


class ApiClient:
    """Sends JSON to one provider. The key is only ever used in the request header.

    Raises:
        ValueError: If ``base_url``, ``api_key`` or ``model`` is missing or malformed.
    """

    def __init__(
        self,
        owner: str,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float,
        max_retries: int,
        options: Mapping[str, Any] | None,
        http_client: httpx.Client | None,
    ) -> None:
        given = {"base_url": base_url, "api_key": api_key, "model": model}
        # os.environ.get() gives None for a variable that is not set.
        missing = [k for k, v in given.items() if not isinstance(v, str) or not v.strip()]
        if missing:
            raise ValueError(f"{owner} needs {' and '.join(missing)}")
        if not base_url.startswith(("http://", "https://")):
            raise ValueError(f"{owner}: base_url must start with http:// or https://")
        if max_retries < 0:
            raise ValueError(f"max_retries must be 0 or more, got {max_retries}")
        self.model = model
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key.strip()
        self._max_retries = max_retries
        self._options = dict(options or {})
        self._client = http_client or httpx.Client(timeout=timeout)

    def __repr__(self) -> str:
        options = f", options={self._options!r}" if self._options else ""
        return f"base_url={self._base_url!r}, model={self.model!r}{options}"

    def post(self, path: str, body: Mapping[str, Any], *, error: type[RagError]) -> dict[str, Any]:
        """Send ``body`` and return the decoded reply.

        Raises:
            RagError: An ``error``, if the call fails or the reply is not a JSON object.
        """
        context: dict[str, Any] = {"model": self.model, "url": f"{self._base_url}{path}"}
        try:
            response = post_json(
                self._client,
                f"{self._base_url}{path}",
                body={"model": self.model, **body, **self._options},
                headers={"Authorization": f"Bearer {self._api_key}"},
                max_retries=self._max_retries,
            )
        except httpx.HTTPError as exc:
            wrapped = type(exc).__name__
            raise error(
                f"cannot reach {self.model!r}: {wrapped}", context={**context, "wrapped": wrapped}
            ) from exc
        status = response.status_code
        if status >= 400:
            raise error(
                f"{self.model!r} returned HTTP {status}{_HINTS.get(status, '')}",
                context={**context, "status_code": status},
            )
        try:
            decoded = response.json()
        except ValueError as exc:
            raise error(f"the reply of {self.model!r} is not JSON", context=context) from exc
        if not isinstance(decoded, dict):
            raise error(f"the reply of {self.model!r} is malformed", context=context)
        return decoded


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
    attempt = 0
    while True:
        wait = min(_MAX_WAIT, 2.0**attempt) * random.uniform(0.75, 1.25)
        try:
            response = client.post(url, json=body, headers=headers)
        except httpx.TransportError as exc:
            if attempt >= max_retries:
                raise
            reason = type(exc).__name__
        else:
            if response.status_code not in _RETRIED_STATUS or attempt >= max_retries:
                return response
            reason = f"HTTP {response.status_code}"
            asked = response.headers.get("retry-after", "")
            if asked.isdecimal():
                wait = float(asked)
        attempt += 1
        wait = min(wait, _MAX_WAIT)
        _log.debug("http.retry reason=%s attempt=%s wait=%.1f", reason, attempt, wait)
        time.sleep(wait)


__all__ = ["ApiClient", "post_json"]
