"""``Retriever``: embeds a query, searches a store and returns scored, cited chunks."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Final, Literal, get_args

from fifty_rag.embed.protocol import Embedder
from fifty_rag.errors import RerankError
from fifty_rag.rerank.protocol import RerankClient
from fifty_rag.retrieve.models import Citation, RetrievalResult, RetrievedChunk
from fifty_rag.store.filters import Where
from fifty_rag.store.models import StoreHit
from fifty_rag.store.protocol import VectorStore

_log: Final = logging.getLogger(__name__)

SearchMode = Literal["hybrid", "vector", "keyword"]
"""``vector`` compares meaning, ``keyword`` matches words, ``hybrid`` combines the two."""

# How many hits each side of a hybrid search contributes at least.
_CANDIDATES: Final[int] = 50
# Reciprocal rank fusion: the usual constant. A hit ranked first by both sides scores 1.
_RRF: Final[int] = 60

LangDetector = Callable[[str], str | None]
"""Maps a query to the language to search, or ``None`` to search all of them."""


class Retriever:
    """Meaning and keyword search over any :class:`~fifty_rag.store.protocol.VectorStore`.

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
        mode: SearchMode = "hybrid",
        context: int = 0,
    ) -> RetrievalResult:
        """Return the ``k`` chunks that best match ``query``.

        Args:
            query: The question or search text.
            k: Most hits to return.
            lang: Search only this language. Overrides the detector.
            where: Metadata filter, see :mod:`fifty_rag.store.filters`. A ``lang`` key in it
                also overrides the detector.
            threshold: Drop hits whose similarity is below this value in ``[0, 1]``. Hits
                without a similarity, found by keywords alone, are dropped too.
            mode: ``"hybrid"`` finds both the same meaning and the same words, such as names
                and product codes. ``"vector"`` or ``"keyword"`` uses only one of them.
                Keyword search makes no embedding call.
            context: How many chunks before and after each hit to include in its ``context``.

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

        if mode not in get_args(SearchMode):
            raise ValueError(f"mode must be one of {get_args(SearchMode)}, got {mode!r}")
        if threshold is not None and mode == "keyword":
            raise ValueError("threshold needs a similarity, which keyword search does not have")
        if context < 0:
            raise ValueError(f"context must be 0 or more, got {context}")

        filters = dict(where or {})
        if lang is not None and "lang" in filters:
            raise ValueError("give the language as lang= or in where=, not both")
        if lang is None and "lang" not in filters and self._lang_detector is not None:
            lang = self._lang_detector(query)
        if lang is not None:
            filters["lang"] = lang

        fetch = max(k, self._rerank_top_n) if self._reranker is not None else k
        chunks = [
            RetrievedChunk(
                text=hit.document,
                score=score,
                similarity=similarity,
                citation=Citation.from_metadata(hit.metadata),
            )
            for hit, score, similarity in self._find(query, fetch, filters or None, mode)
            if threshold is None or (similarity is not None and similarity >= threshold)
        ]
        # Break ties by position so the order does not depend on the store.
        chunks.sort(key=lambda c: (-c.score, c.citation.doc_id, c.citation.index))
        final = self._maybe_rerank(query, chunks[:fetch], k=k)
        if context:
            final = [self._with_context(chunk, context) for chunk in final]
        _log.debug("retrieve.done mode=%s lang=%s k=%s returned=%s", mode, lang, k, len(final))
        return RetrievalResult(query=query, lang=lang, chunks=tuple(final))

    def _find(
        self, query: str, fetch: int, where: Where | None, mode: SearchMode
    ) -> list[tuple[StoreHit, float, float | None]]:
        """Return hits, unordered, with their score and similarity."""
        if mode == "keyword":
            hits = self._store.keyword_search(query, k=fetch, where=where)
            best = max((h.score for h in hits), default=1.0)
            return [(h, h.score / best, None) for h in hits]
        vector = self._embedder.embed_query(query).vectors[0]
        if mode == "vector":
            hits = self._store.query(vector, k=fetch, where=where)
            return [(h, h.score, h.score) for h in hits]

        fetch = max(fetch, _CANDIDATES)
        similar = self._store.query(vector, k=fetch, where=where)
        worded = self._store.keyword_search(query, k=fetch, where=where)
        scores: dict[str, float] = {}
        for ranking in (similar, worded):
            for rank, hit in enumerate(ranking, 1):
                scores[hit.id] = scores.get(hit.id, 0.0) + (_RRF + 1) / (_RRF + rank) / 2
        similarity = {h.id: h.score for h in similar}
        return [
            (hit, min(1.0, scores[hit.id]), similarity.get(hit.id))
            for hit in {h.id: h for h in [*worded, *similar]}.values()
        ]

    def _with_context(self, chunk: RetrievedChunk, size: int) -> RetrievedChunk:
        cited = chunk.citation
        around = self._store.get(
            {
                "doc_id": cited.doc_id,
                "lang": cited.lang or "",
                "index": {"$gte": cited.index - size, "$lte": cited.index + size},
            }
        )
        around.sort(key=lambda c: c.metadata["index"])
        text = ""
        for neighbour in around:
            text = _join(text, neighbour.document)
        return chunk.model_copy(update={"context": text or chunk.text})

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


def _join(before: str, after: str) -> str:
    """Join neighbouring chunks, without repeating the text they share."""
    for size in range(min(len(before), len(after)), 9, -1):
        if before.endswith(after[:size]):
            return before + after[size:]
    return f"{before}\n\n{after}" if before else after


__all__ = ["LangDetector", "Retriever", "SearchMode"]
