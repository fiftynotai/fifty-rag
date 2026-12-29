"""``GeminiEmbedder``: Google's public Gemini embedding API over plain ``httpx``.

Documents and queries are sent with their own task type, which improves retrieval. The API key
is sent only as a request header and never appears in ``repr``, logs or error context.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Final

import httpx

from fifty_rag._http import post_json
from fifty_rag.embed.models import EmbeddingResult
from fifty_rag.embed.protocol import TaskType
from fifty_rag.errors import EmbeddingBackendError

_log: Final = logging.getLogger(__name__)
"""Module logger. Never logs the API key or the key header — only the model,
backend, batch size, and (on failure) the wrapped exception type."""

_DEFAULT_BASE_URL: Final[str] = "https://generativelanguage.googleapis.com"
_API_VERSION: Final[str] = "v1beta"
_KEY_HEADER: Final[str] = "x-goog-api-key"


class GeminiEmbedder:
    """:class:`~fifty_rag.embed.protocol.Embedder` over the Gemini public API.

    Args:
        api_key: The raw Google API key string. Callers normally pass
            ``config.api_key.get_secret_value()`` from an
            :class:`~fifty_rag.embed.models.EmbedderConfig`; the value is
            stored privately and read ONLY when building the request header. It
            never appears in ``repr``, logs, or
            :class:`~fifty_rag.errors.EmbeddingBackendError` context.
        model: Embedding model id (default ``"gemini-embedding-2"``).
        base_url: API base; defaults to the public endpoint.
        timeout: Per-request timeout in seconds.
        max_retries: Extra tries when the server is busy or cannot be reached.
        http_client: Optional pre-built :class:`httpx.Client` — inject a
            ``MockTransport``-backed client in tests. When omitted, the embedder
            builds and owns its own client.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-embedding-2",
        base_url: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        http_client: httpx.Client | None = None,
    ) -> None:
        # Stored private; surfaced only via the key header in _headers().
        self._api_key = api_key
        self._model = model
        self._max_retries = max_retries
        self._base_url = (base_url or _DEFAULT_BASE_URL).rstrip("/")
        if http_client is not None:
            self._client = http_client
            self._owns_client = False
        else:
            self._client = httpx.Client(timeout=timeout)
            self._owns_client = True

    def __repr__(self) -> str:
        # Explicit, key-free repr — never interpolate self._api_key.
        return f"GeminiEmbedder(model={self._model!r}, base_url={self._base_url!r})"

    # ------------------------------------------------------------------
    # Public API (Embedder protocol)
    # ------------------------------------------------------------------

    def embed_documents(self, texts: Sequence[str]) -> EmbeddingResult:
        """Embed document texts via ``:batchEmbedContents`` (RETRIEVAL_DOCUMENT)."""
        if not texts:
            # Empty batch: no vectors to measure, so dim is not meaningful here.
            # The placeholder dim=1 satisfies the int field; callers must not rely
            # on it for an empty result (see EmbeddingResult's empty-batch contract).
            return EmbeddingResult(vectors=(), dim=1)
        url = f"{self._base_url}/{_API_VERSION}/models/{self._model}:batchEmbedContents"
        body = {
            "requests": [
                {
                    "model": f"models/{self._model}",
                    "content": {"parts": [{"text": t}]},
                    "taskType": TaskType.RETRIEVAL_DOCUMENT.value,
                }
                for t in texts
            ]
        }
        decoded = self._post(url, body, n_inputs=len(texts))
        vectors = self._parse_batch(decoded, n_inputs=len(texts), url=url)
        return self._build_result(vectors, url=url)

    def embed_query(self, text: str) -> EmbeddingResult:
        """Embed a single query via ``:embedContent`` (RETRIEVAL_QUERY)."""
        url = f"{self._base_url}/{_API_VERSION}/models/{self._model}:embedContent"
        body = {
            "model": f"models/{self._model}",
            "content": {"parts": [{"text": text}]},
            "taskType": TaskType.RETRIEVAL_QUERY.value,
        }
        decoded = self._post(url, body, n_inputs=1)
        vectors = self._parse_single(decoded, url=url)
        return self._build_result(vectors, url=url)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        """Build request headers, reading the key here and ONLY here."""
        return {
            "Content-Type": "application/json",
            _KEY_HEADER: self._api_key,
        }

    def _post(self, url: str, body: dict[str, Any], *, n_inputs: int) -> dict[str, Any]:
        """POST ``body`` to ``url``; return the decoded JSON object.

        Wraps every transport / non-2xx / decode failure into
        :class:`EmbeddingBackendError`. The error context carries the model and
        a key-free triage payload — never the key, never the headers.
        """
        ctx: dict[str, Any] = {"backend": "gemini", "model": self._model, "n_inputs": n_inputs}
        try:
            response = post_json(
                self._client, url, body=body, headers=self._headers(), max_retries=self._max_retries
            )
        except httpx.HTTPError as exc:
            _log.debug(
                "gemini.transport_error wrapped=%s model=%s", type(exc).__name__, self._model
            )
            raise EmbeddingBackendError(
                f"Gemini transport error: {type(exc).__name__}",
                context={**ctx, "wrapped": type(exc).__name__},
            ) from exc
        if response.status_code >= 400:
            _log.debug(
                "gemini.http_error status_code=%s model=%s", response.status_code, self._model
            )
            raise EmbeddingBackendError(
                f"Gemini returned HTTP {response.status_code}",
                context={**ctx, "status_code": response.status_code, "wrapped": "HTTPStatusError"},
            )
        try:
            decoded = response.json()
        except ValueError as exc:
            raise EmbeddingBackendError(
                "Gemini response body is not valid JSON",
                context={**ctx, "wrapped": type(exc).__name__},
            ) from exc
        if not isinstance(decoded, dict):
            raise EmbeddingBackendError(
                "Gemini response body is not a JSON object",
                context={**ctx, "wrapped": type(decoded).__name__},
            )
        return decoded

    @staticmethod
    def _parse_batch(
        decoded: dict[str, Any], *, n_inputs: int, url: str
    ) -> tuple[tuple[float, ...], ...]:
        """Parse a ``batchEmbedContents`` response into ordered vectors."""
        ctx: dict[str, Any] = {"backend": "gemini", "url": url}
        embeddings = decoded.get("embeddings")
        if not isinstance(embeddings, list):
            raise EmbeddingBackendError(
                "Gemini batch response missing 'embeddings' array",
                context=ctx,
            )
        if len(embeddings) != n_inputs:
            raise EmbeddingBackendError(
                "Gemini batch response embedding count does not match input count",
                context={**ctx, "n_inputs": n_inputs, "n_embeddings": len(embeddings)},
            )
        return tuple(
            GeminiEmbedder._extract_values(item, index=i, url=url)
            for i, item in enumerate(embeddings)
        )

    @staticmethod
    def _parse_single(decoded: dict[str, Any], *, url: str) -> tuple[tuple[float, ...], ...]:
        """Parse an ``embedContent`` response into a one-vector tuple."""
        embedding = decoded.get("embedding")
        if not isinstance(embedding, dict):
            raise EmbeddingBackendError(
                "Gemini single response missing 'embedding' object",
                context={"backend": "gemini", "url": url},
            )
        return (GeminiEmbedder._extract_values(embedding, index=0, url=url),)

    @staticmethod
    def _extract_values(item: Any, *, index: int, url: str) -> tuple[float, ...]:
        """Pull ``values`` out of one embedding object, defensively."""
        ctx: dict[str, Any] = {"backend": "gemini", "url": url, "index": index}
        if not isinstance(item, dict):
            raise EmbeddingBackendError("Gemini embedding entry is not an object", context=ctx)
        values = item.get("values")
        if not isinstance(values, list) or not values:
            raise EmbeddingBackendError(
                "Gemini embedding entry missing non-empty 'values'", context=ctx
            )
        try:
            return tuple(float(v) for v in values)
        except (TypeError, ValueError) as exc:
            raise EmbeddingBackendError(
                "Gemini embedding 'values' are not all numeric",
                context=ctx,
            ) from exc

    @staticmethod
    def _build_result(vectors: tuple[tuple[float, ...], ...], *, url: str) -> EmbeddingResult:
        """Wrap vectors in an :class:`EmbeddingResult`, deriving + checking dim."""
        dim = len(vectors[0])
        for i, vec in enumerate(vectors):
            if len(vec) != dim:
                raise EmbeddingBackendError(
                    "Gemini returned vectors of inconsistent dimensionality",
                    context={
                        "backend": "gemini",
                        "url": url,
                        "index": i,
                        "dim": dim,
                        "got": len(vec),
                    },
                )
        return EmbeddingResult(vectors=vectors, dim=dim)


__all__ = ["GeminiEmbedder"]
