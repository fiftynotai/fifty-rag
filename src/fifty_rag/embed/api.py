"""``ApiEmbedder``: an embedding model of any provider with an OpenAI-style ``/embeddings``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx

from fifty_rag._http import ApiClient
from fifty_rag.embed.models import EmbeddingResult
from fifty_rag.errors import EmbeddingBackendError


class ApiEmbedder:
    """An :class:`~fifty_rag.Embedder` over an OpenAI-style ``/embeddings`` endpoint.

    Most providers and local servers have one. The key never appears in ``repr``, logs or
    errors.

    Args:
        base_url: The provider's address, up to and without ``/embeddings``.
        api_key: Your key there. A local server that needs none takes any text.
        model: The embedding model's id at that provider.
        query_prefix: Put before every query, for models trained with one, e.g. ``"query: "``.
        document_prefix: Put before every document text, e.g. ``"passage: "``.
        timeout: Seconds allowed per request.
        max_retries: Extra tries when the server is busy or cannot be reached.
        options: Extra request fields, e.g. ``{"dimensions": 512}``.
        http_client: Your own ``httpx.Client``, if you need one.

    Raises:
        ValueError: If ``base_url``, ``api_key`` or ``model`` is missing.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        query_prefix: str = "",
        document_prefix: str = "",
        timeout: float = 60.0,
        max_retries: int = 3,
        options: dict[str, Any] | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._api = ApiClient(
            "ApiEmbedder",
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout=timeout,
            max_retries=max_retries,
            options=options,
            http_client=http_client,
        )
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix

    def __repr__(self) -> str:
        prefix = f", document_prefix={self._document_prefix!r}" if self._document_prefix else ""
        return f"ApiEmbedder({self._api!r}{prefix})"

    def embed_documents(self, texts: Sequence[str]) -> EmbeddingResult:
        """Embed document texts, in order. No texts make no request."""
        if not texts:
            return EmbeddingResult(vectors=(), dim=1)
        return self._embed([self._document_prefix + text for text in texts])

    def embed_query(self, text: str) -> EmbeddingResult:
        """Embed one query."""
        return self._embed([self._query_prefix + text])

    def _embed(self, texts: list[str]) -> EmbeddingResult:
        reply = self._api.post("/embeddings", {"input": texts}, error=EmbeddingBackendError)
        try:
            # The items may come in any order.
            items = {int(d.get("index", i)): d["embedding"] for i, d in enumerate(reply["data"])}
            vectors = tuple(tuple(map(float, items[i])) for i in range(len(texts)))
            if len(items) != len(texts) or not vectors[0]:
                raise ValueError("wrong number of vectors")
            return EmbeddingResult(vectors=vectors, dim=len(vectors[0]))
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise EmbeddingBackendError(
                f"the reply of {self._api.model!r} does not have one vector per text",
                context={"model": self._api.model, "n_texts": len(texts)},
            ) from exc


__all__ = ["ApiEmbedder"]
