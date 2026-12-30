"""The :class:`Embedder` interface. Implement it to plug in another embedding model.

It is synchronous, like the rest of the package. From async code, run searches in a thread,
as :func:`fifty_rag.agent.search_tool` does.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from fifty_rag.embed.models import EmbeddingResult


@runtime_checkable
class Embedder(Protocol):
    """Provider-agnostic, synchronous text embedder.

    Two methods, both batched at the HTTP-payload level (one request carries N
    texts), both returning a structured :class:`EmbeddingResult`:

    * :meth:`embed_documents` — embed corpus chunk texts. The returned result has one vector per
      input text, in input order.
    * :meth:`embed_query` — embed a single query string. Returns a one-vector result.

    Error contract:
        Implementations MUST raise
        :class:`fifty_rag.errors.EmbeddingBackendError` (with structured,
        key-free ``context``) on any failure — network errors, HTTP non-2xx,
        malformed response envelopes, timeouts, or missing fields. Provider
        ``httpx`` exceptions MUST be wrapped at the method boundary so they never
        leak.
    """

    def embed_documents(self, texts: Sequence[str]) -> EmbeddingResult:
        """Embed a batch of document texts.

        Args:
            texts: The chunk texts to embed, in order. An empty sequence yields
                an empty :class:`EmbeddingResult` without an HTTP call.

        Returns:
            One vector per input text, in input order.

        Raises:
            fifty_rag.errors.EmbeddingBackendError: On any backend failure.
        """
        ...

    def embed_query(self, text: str) -> EmbeddingResult:
        """Embed a single query string.

        Args:
            text: The query text.

        Returns:
            An :class:`EmbeddingResult` carrying exactly one vector.

        Raises:
            fifty_rag.errors.EmbeddingBackendError: On any backend failure.
        """
        ...


__all__ = ["Embedder"]
