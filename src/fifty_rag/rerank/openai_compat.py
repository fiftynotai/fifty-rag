"""``OpenAICompatibleReranker``: asks a chat model to order passages by relevance.

Uses any endpoint with the OpenAI ``/chat/completions`` shape over plain ``httpx``. The answer
may be wrapped in prose or code fences: the first JSON array is read, and invalid or repeated
indices are dropped. An answer with nothing usable raises
:class:`~fifty_rag.errors.RerankError`. The API key never appears in ``repr``, logs or errors.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from typing import Any, Final

import httpx

from fifty_rag._http import post_json
from fifty_rag.errors import RerankError
from fifty_rag.rerank.prompt import DEFAULT_RERANK_SYSTEM_PROMPT, build_user_message

_log: Final = logging.getLogger(__name__)
"""Module logger. Never logs the API key or the Authorization header."""

# Matches the first ``[...]`` JSON-array-looking span in a model response, so a
# fenced / prose-wrapped array (``Here is the order: [2, 0, 1].``) still parses.
# Non-greedy and DOTALL so it stops at the first closing bracket across newlines.
_ARRAY_RE: Final = re.compile(r"\[.*?\]", re.DOTALL)


class OpenAICompatibleReranker:
    """:class:`~fifty_rag.rerank.protocol.RerankClient` over an OpenAI chat endpoint.

    Args:
        api_key: Raw API key (callers pass ``config.api_key.get_secret_value()``,
            done for them by :func:`~fifty_rag.rerank.build_reranker`). Stored
            privately; read ONLY when building the ``Authorization`` header. Never
            in ``repr``/logs/error context.
        base_url: Endpoint base, e.g. ``"https://openrouter.ai/api/v1"``. The
            reranker appends ``/chat/completions``. Required.
        model: The chat model id.
        timeout: Per-request timeout in seconds.
        max_retries: Extra tries when the server is busy or cannot be reached.
        http_client: Optional pre-built :class:`httpx.Client` (inject a
            ``MockTransport`` in tests). When omitted, the reranker owns its own.
        system_prompt: The rerank system instruction. Defaults to the built-in
            prompt; the factory forwards ``config.prompt_override`` here.
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 60.0,
        max_retries: int = 1,
        http_client: httpx.Client | None = None,
        system_prompt: str = DEFAULT_RERANK_SYSTEM_PROMPT,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._max_retries = max_retries
        self._system_prompt = system_prompt
        if http_client is not None:
            self._client = http_client
            self._owns_client = False
        else:
            self._client = httpx.Client(timeout=timeout)
            self._owns_client = True

    def __repr__(self) -> str:
        return f"OpenAICompatibleReranker(model={self._model!r}, base_url={self._base_url!r})"

    # ------------------------------------------------------------------
    # Public API (RerankClient protocol)
    # ------------------------------------------------------------------

    def rerank(self, query: str, passages: Sequence[str], *, top_n: int) -> tuple[int, ...]:
        """Rank ``passages`` via chat/completions; return best-first indices, capped at ``top_n``.

        Empty ``passages`` short-circuits to ``()`` with NO HTTP call.
        """
        n = len(passages)
        if n == 0:
            return ()
        url = self._url()
        body = self._build_body(query, passages)
        decoded = self._post(url, body, n_passages=n)
        content = self._extract_content(decoded, url=url, n_passages=n)
        return self._parse(content, n_passages=n, top_n=top_n, url=url)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _url(self) -> str:
        return f"{self._base_url}/chat/completions"

    def _headers(self) -> dict[str, str]:
        """Build headers, reading the key here and ONLY here."""
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }

    def _build_body(self, query: str, passages: Sequence[str]) -> dict[str, Any]:
        """Build the chat/completions request body (system + user messages)."""
        return {
            "model": self._model,
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": build_user_message(query, passages)},
            ],
            "temperature": 0.0,
        }

    def _post(self, url: str, body: dict[str, Any], *, n_passages: int) -> dict[str, Any]:
        """POST and return decoded JSON; wrap every failure into a :class:`RerankError`."""
        ctx: dict[str, Any] = {"backend": "openai", "model": self._model, "n_passages": n_passages}
        try:
            response = post_json(
                self._client, url, body=body, headers=self._headers(), max_retries=self._max_retries
            )
        except httpx.HTTPError as exc:
            _log.debug(
                "rerank.transport_error wrapped=%s model=%s", type(exc).__name__, self._model
            )
            raise RerankError(
                f"Rerank transport error: {type(exc).__name__}",
                context={**ctx, "wrapped": type(exc).__name__},
            ) from exc
        if response.status_code >= 400:
            _log.debug(
                "rerank.http_error status_code=%s model=%s", response.status_code, self._model
            )
            raise RerankError(
                f"Rerank backend returned HTTP {response.status_code}",
                context={**ctx, "status_code": response.status_code, "wrapped": "HTTPStatusError"},
            )
        try:
            decoded = response.json()
        except ValueError as exc:
            raise RerankError(
                "Rerank response body is not valid JSON",
                context={**ctx, "wrapped": type(exc).__name__},
            ) from exc
        if not isinstance(decoded, dict):
            raise RerankError(
                "Rerank response body is not a JSON object",
                context={**ctx, "wrapped": type(decoded).__name__},
            )
        return decoded

    @staticmethod
    def _extract_content(decoded: dict[str, Any], *, url: str, n_passages: int) -> str:
        """Pull ``choices[0].message.content`` out of a chat-completions envelope."""
        ctx: dict[str, Any] = {"backend": "openai", "url": url, "n_passages": n_passages}
        choices = decoded.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RerankError("Rerank response missing non-empty 'choices' array", context=ctx)
        first = choices[0]
        if not isinstance(first, dict):
            raise RerankError("Rerank 'choices[0]' is not an object", context=ctx)
        message = first.get("message")
        if not isinstance(message, dict):
            raise RerankError("Rerank 'choices[0].message' is not an object", context=ctx)
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise RerankError(
                "Rerank 'choices[0].message.content' is missing or empty", context=ctx
            )
        return content

    @staticmethod
    def _parse(content: str, *, n_passages: int, top_n: int, url: str) -> tuple[int, ...]:
        """Parse the model's index array defensively into a clean, capped index tuple.

        Strips surrounding prose/code fences by extracting the first ``[...]`` span,
        JSON-decodes it, coerces each entry to ``int`` (so string indices like
        ``"2"`` are accepted), drops anything out of ``[0, n_passages)``, de-dupes
        preserving first-seen order, and caps the result at ``top_n``. Raises
        :class:`RerankError` only when NOTHING usable can be recovered (no array
        found, not a list, or every entry invalid) — that surfaces to the
        retriever's safety fallback rather than silently returning input order here.
        """
        ctx: dict[str, Any] = {"backend": "openai", "url": url, "n_passages": n_passages}
        match = _ARRAY_RE.search(content)
        if match is None:
            raise RerankError("Rerank response contained no JSON array", context=ctx)
        try:
            parsed = json.loads(match.group(0))
        except ValueError as exc:
            raise RerankError(
                "Rerank response JSON array did not decode",
                context={**ctx, "wrapped": type(exc).__name__},
            ) from exc
        if not isinstance(parsed, list):
            raise RerankError("Rerank response array did not decode to a list", context=ctx)

        seen: set[int] = set()
        ordered: list[int] = []
        for entry in parsed:
            # Accept ints and integer-valued strings ("2"); skip floats/garbage.
            if isinstance(entry, bool):
                # bool is an int subclass — exclude it explicitly (a stray ``true``
                # must not become index 1).
                continue
            if isinstance(entry, int):
                idx = entry
            elif isinstance(entry, str) and entry.strip().lstrip("-").isdigit():
                idx = int(entry.strip())
            else:
                continue
            if 0 <= idx < n_passages and idx not in seen:
                seen.add(idx)
                ordered.append(idx)
        if not ordered:
            raise RerankError("Rerank response had no valid in-range indices", context=ctx)
        return tuple(ordered[:top_n])


__all__ = ["OpenAICompatibleReranker"]
