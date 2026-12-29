"""``OpenAICompatibleEmbedder``: any endpoint with the OpenAI ``/embeddings`` shape.

Works with OpenAI, OpenRouter, vLLM, Ollama and similar servers. The API key is sent only as a
request header and never appears in ``repr``, logs or error context.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Final

import httpx

from fifty_rag._http import post_json
from fifty_rag.embed.models import EmbeddingResult
from fifty_rag.errors import EmbeddingBackendError

_log: Final = logging.getLogger(__name__)
"""Module logger. Never logs the API key or the Authorization header."""


class OpenAICompatibleEmbedder:
    """:class:`~fifty_rag.embed.protocol.Embedder` over an OpenAI ``/embeddings`` endpoint.

    Args:
        api_key: Raw API key (callers pass ``config.api_key.get_secret_value()``).
            Stored privately; read ONLY when building the ``Authorization``
            header. Never in ``repr``/logs/error context.
        base_url: Endpoint base, e.g. ``"http://localhost:8000/v1"``. The
            embedder appends ``/embeddings``. Required.
        model: The local model id.
        query_instruction: Instruction prefix prepended to QUERIES ONLY
            (``embed_query``); documents are never prefixed. ``None`` (the
            default) disables the prefix entirely.
        timeout: Per-request timeout in seconds.
        max_retries: Extra tries when the server is busy or cannot be reached.
        http_client: Optional pre-built :class:`httpx.Client` (inject a
            ``MockTransport`` in tests). When omitted, the embedder owns its own.
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        query_instruction: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._max_retries = max_retries
        self._query_instruction = query_instruction
        if http_client is not None:
            self._client = http_client
            self._owns_client = False
        else:
            self._client = httpx.Client(timeout=timeout)
            self._owns_client = True

    def __repr__(self) -> str:
        return f"OpenAICompatibleEmbedder(model={self._model!r}, base_url={self._base_url!r})"

    # ------------------------------------------------------------------
    # Public API (Embedder protocol)
    # ------------------------------------------------------------------

    def embed_documents(self, texts: Sequence[str]) -> EmbeddingResult:
        """Embed document texts via ``/embeddings`` (no native task_type)."""
        if not texts:
            # Empty batch: no vectors to measure, so dim is not meaningful here.
            # The placeholder dim=1 satisfies the int field; callers must not rely
            # on it for an empty result (see EmbeddingResult's empty-batch contract).
            return EmbeddingResult(vectors=(), dim=1)
        return self._embed(list(texts))

    def embed_query(self, text: str) -> EmbeddingResult:
        """Embed a single query via ``/embeddings``.

        When a ``query_instruction`` was configured, it is prepended to the query
        text (queries only — ``embed_documents`` never prepends). This is the Qwen3
        instruct-prefix analogue of Gemini's RETRIEVAL_QUERY task type; the wire
        endpoint is still the same ``/embeddings`` as documents.
        """
        query = f"{self._query_instruction}{text}" if self._query_instruction else text
        return self._embed([query])

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _url(self) -> str:
        return f"{self._base_url}/embeddings"

    def _headers(self) -> dict[str, str]:
        """Build headers, reading the key here and ONLY here."""
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }

    def _embed(self, inputs: list[str]) -> EmbeddingResult:
        url = self._url()
        body = {"model": self._model, "input": inputs}
        decoded = self._post(url, body, n_inputs=len(inputs))
        vectors = self._parse(decoded, n_inputs=len(inputs), url=url)
        dim = len(vectors[0])
        for i, vec in enumerate(vectors):
            if len(vec) != dim:
                raise EmbeddingBackendError(
                    "OpenAI-compatible backend returned inconsistent vector dimensionality",
                    context={
                        "backend": "openai",
                        "url": url,
                        "index": i,
                        "dim": dim,
                        "got": len(vec),
                    },
                )
        return EmbeddingResult(vectors=vectors, dim=dim)

    def _post(self, url: str, body: dict[str, Any], *, n_inputs: int) -> dict[str, Any]:
        """POST and return decoded JSON; wrap every failure into a backend error."""
        ctx: dict[str, Any] = {"backend": "openai", "model": self._model, "n_inputs": n_inputs}
        try:
            response = post_json(
                self._client, url, body=body, headers=self._headers(), max_retries=self._max_retries
            )
        except httpx.HTTPError as exc:
            _log.debug(
                "openai_embed.transport_error wrapped=%s model=%s", type(exc).__name__, self._model
            )
            raise EmbeddingBackendError(
                f"OpenAI-compatible transport error: {type(exc).__name__}",
                context={**ctx, "wrapped": type(exc).__name__},
            ) from exc
        if response.status_code >= 400:
            _log.debug(
                "openai_embed.http_error status_code=%s model=%s", response.status_code, self._model
            )
            raise EmbeddingBackendError(
                f"OpenAI-compatible backend returned HTTP {response.status_code}",
                context={**ctx, "status_code": response.status_code, "wrapped": "HTTPStatusError"},
            )
        try:
            decoded = response.json()
        except ValueError as exc:
            raise EmbeddingBackendError(
                "OpenAI-compatible response body is not valid JSON",
                context={**ctx, "wrapped": type(exc).__name__},
            ) from exc
        if not isinstance(decoded, dict):
            raise EmbeddingBackendError(
                "OpenAI-compatible response body is not a JSON object",
                context={**ctx, "wrapped": type(decoded).__name__},
            )
        return decoded

    @staticmethod
    def _parse(
        decoded: dict[str, Any], *, n_inputs: int, url: str
    ) -> tuple[tuple[float, ...], ...]:
        """Parse ``{"data": [{"embedding": [...], "index": i}, ...]}`` into ordered vectors.

        Honors the ``index`` field when present (the OpenAI spec does not
        guarantee response order), falling back to list order when it is absent.
        """
        ctx: dict[str, Any] = {"backend": "openai", "url": url}
        data = decoded.get("data")
        if not isinstance(data, list):
            raise EmbeddingBackendError(
                "OpenAI-compatible response missing 'data' array", context=ctx
            )
        if len(data) != n_inputs:
            raise EmbeddingBackendError(
                "OpenAI-compatible response embedding count does not match input count",
                context={**ctx, "n_inputs": n_inputs, "n_embeddings": len(data)},
            )
        # Place each vector at its declared index; fall back to enumeration order.
        slots: list[tuple[float, ...] | None] = [None] * n_inputs
        for pos, item in enumerate(data):
            if not isinstance(item, dict):
                raise EmbeddingBackendError(
                    "OpenAI-compatible 'data' entry is not an object",
                    context={**ctx, "pos": pos},
                )
            raw_index = item.get("index", pos)
            try:
                index = int(raw_index)
            except (TypeError, ValueError) as exc:
                raise EmbeddingBackendError(
                    "OpenAI-compatible 'data' entry has a non-integer 'index'",
                    context={**ctx, "pos": pos},
                ) from exc
            if not 0 <= index < n_inputs:
                raise EmbeddingBackendError(
                    "OpenAI-compatible 'data' entry 'index' out of range",
                    context={**ctx, "pos": pos, "index": index},
                )
            embedding = item.get("embedding")
            if not isinstance(embedding, list) or not embedding:
                raise EmbeddingBackendError(
                    "OpenAI-compatible 'data' entry missing non-empty 'embedding'",
                    context={**ctx, "pos": pos, "index": index},
                )
            try:
                slots[index] = tuple(float(v) for v in embedding)
            except (TypeError, ValueError) as exc:
                raise EmbeddingBackendError(
                    "OpenAI-compatible 'embedding' values are not all numeric",
                    context={**ctx, "pos": pos, "index": index},
                ) from exc
        if any(slot is None for slot in slots):
            raise EmbeddingBackendError(
                "OpenAI-compatible response did not cover every input index",
                context=ctx,
            )
        return tuple(slot for slot in slots if slot is not None)


__all__ = ["OpenAICompatibleEmbedder"]
