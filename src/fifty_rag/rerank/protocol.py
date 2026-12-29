"""The :class:`RerankClient` interface. Implement it to plug in another reranker."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable


@runtime_checkable
class RerankClient(Protocol):
    """Provider-agnostic, synchronous passage reranker.

    One method: given a query and a list of candidate passage texts, return the
    passage INDICES in descending relevance order (best first), trimmed to at most
    ``top_n``. Indices index into the ``passages`` argument the caller passed.

    Why indices (not reordered text)?
        The retriever owns the frozen :class:`~fifty_rag.retrieve.models.RetrievedChunk`
        objects and their citations; returning indices lets it reorder its own
        chunks by tuple position without the reranker ever touching a
        ``RetrievedChunk`` or its ``score``. The reranker reads passage TEXT only.

    Error contract:
        Implementations MUST raise :class:`fifty_rag.errors.RerankError` (with
        structured, key-free ``context``) on any failure — network errors, HTTP
        non-2xx, malformed response envelopes, timeouts, or model output that does
        not parse into a usable index list. Provider ``httpx`` exceptions MUST be
        wrapped at the method boundary so they never leak. (Mirrors the
        :class:`~fifty_rag.embed.protocol.Embedder` error contract.)
    """

    def rerank(self, query: str, passages: Sequence[str], *, top_n: int) -> tuple[int, ...]:
        """Rank ``passages`` by relevance to ``query``; return best-first indices.

        Args:
            query: The user query the passages are candidates for.
            passages: The candidate passage texts, in their current (retrieval)
                order. An empty sequence yields an empty result without a backend
                call (empty in → empty out).
            top_n: Cap on how many indices to return. The result has at most
                ``top_n`` entries; each entry is a distinct, in-range index into
                ``passages``.

        Returns:
            A tuple of 0-based indices into ``passages`` in descending relevance
            order (best first), of length ``min(top_n, len(passages))`` at most.
            Indices are distinct and every index is in ``[0, len(passages))``.

        Raises:
            fifty_rag.errors.RerankError: On any backend or parse failure.
        """
        ...


__all__ = ["RerankClient"]
