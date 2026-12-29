"""``Retriever``: embeds a query, searches a store and returns scored, cited chunks."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Final

from fifty_rag.embed.protocol import Embedder
from fifty_rag.errors import RerankError
from fifty_rag.rerank.protocol import RerankClient
from fifty_rag.retrieve.models import Citation, RetrievalResult, RetrievedChunk
from fifty_rag.store.filters import Where
from fifty_rag.store.protocol import VectorStore

_log: Final = logging.getLogger(__name__)

LangDetector = Callable[[str], str | None]
"""Maps a query to the language to search, or ``None`` to search all of them."""


class Retriever:
    """Similarity search over any :class:`~fifty_rag.store.protocol.VectorStore`.

    Args:
        store: The store to search.
        embedder: Must be the embedder (same model) the store was indexed with.
        reranker: Optional second stage that reorders the hits.
        rerank_top_n: How many hits the reranker sees before trimming to ``k``.
        lang_detector: Optional function that picks the language to search from the query,
            such as :func:`~fifty_rag.retrieve.lang.detect_lang`. Without it, every
            language is searched.
    """

    def __init__(
        self,
        *,
        store: VectorStore,
        embedder: Embedder,
        reranker: RerankClient | None = None,
        rerank_top_n: int = 20,
        lang_detector: LangDetector | None = None,
    ) -> None:
        if rerank_top_n <= 0:
            raise ValueError(f"rerank_top_n must be positive, got {rerank_top_n}")
        self._store = store
        self._embedder = embedder
        self._reranker = reranker
        self._rerank_top_n = rerank_top_n
        self._lang_detector = lang_detector

    def retrieve(
        self,
        query: str,
        *,
        k: int = 5,
        lang: str | None = None,
        where: Where | None = None,
        threshold: float | None = None,
    ) -> RetrievalResult:
        """Return the ``k`` chunks most similar to ``query``.

        Args:
            query: The question or search text.
            k: Most hits to return.
            lang: Search only this language. Overrides the detector.
            where: Metadata filter, see :mod:`fifty_rag.store.filters`. A ``lang`` key in it
                also overrides the detector.
            threshold: Drop hits scoring below this value in ``[0, 1]``.

        Raises:
            ValueError: If an argument is out of range, the filter is invalid, or the
                language is given both as ``lang`` and in ``where``.
            EmbeddingBackendError: If the query cannot be embedded.
            VectorStoreError: If the store fails.
        """
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        if threshold is not None and not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {threshold}")

        filters = dict(where or {})
        if lang is not None and "lang" in filters:
            raise ValueError("give the language as lang= or in where=, not both")
        if lang is None and "lang" not in filters and self._lang_detector is not None:
            lang = self._lang_detector(query)
        if lang is not None:
            filters["lang"] = lang

        vector = self._embedder.embed_query(query).vectors[0]
        fetch = max(k, self._rerank_top_n) if self._reranker is not None else k
        chunks = [
            RetrievedChunk(
                text=hit.document,
                score=hit.score,
                citation=Citation.from_metadata(hit.metadata),
            )
            for hit in self._store.query(vector, k=fetch, where=filters or None)
            if threshold is None or hit.score >= threshold
        ]
        # Break ties by position so the order does not depend on the store.
        chunks.sort(key=lambda c: (-c.score, c.citation.doc_id, c.citation.index))
        final = self._maybe_rerank(query, chunks, k=k)
        _log.debug("retrieve.done lang=%s k=%s returned=%s", lang, k, len(final))
        return RetrievalResult(query=query, lang=lang, chunks=tuple(final))

    def _maybe_rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        k: int,
    ) -> list[RetrievedChunk]:
        """Reorder ``candidates`` with the reranker, if there is one, and keep ``k``.

        If the reranker fails or returns nothing usable, the vector ranking is kept: a
        rerank outage must not fail the search.
        """
        if self._reranker is None or not candidates:
            return candidates[:k]

        passages = [c.text for c in candidates]
        try:
            order = self._reranker.rerank(query, passages, top_n=k)
        except RerankError as exc:
            _log.warning(
                "retrieve.rerank_failed k=%s n_candidates=%s error_type=%s error_message=%s",
                k,
                len(candidates),
                type(exc).__name__,
                str(exc),
            )
            return candidates[:k]
        except Exception as exc:  # rerank must never break retrieval
            _log.warning(
                "retrieve.rerank_unexpected_error k=%s n_candidates=%s error_type=%s",
                k,
                len(candidates),
                type(exc).__name__,
            )
            return candidates[:k]

        reranked = [candidates[i] for i in order if 0 <= i < len(candidates)]
        # A reranker that returned nothing usable (or only out-of-range indices)
        # must not collapse the turn to zero hits — fall back to baseline top-k.
        if not reranked:
            _log.warning("retrieve.rerank_empty_order k=%s n_candidates=%s", k, len(candidates))
            return candidates[:k]
        return reranked[:k]


__all__ = ["LangDetector", "Retriever"]
