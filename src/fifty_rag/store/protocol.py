"""The :class:`VectorStore` interface. Implement it to plug in another database."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from fifty_rag.store.filters import Where
from fifty_rag.store.models import EmbeddingRecord, StoreHit


@runtime_checkable
class VectorStore(Protocol):
    """Storage and similarity search for one collection of chunks.

    Implementations raise :class:`~fifty_rag.errors.VectorStoreError` when the backend
    fails and ``ValueError`` for an invalid filter (:func:`~fifty_rag.store.filters.parse_where`
    does that check). ``tests/store/test_conformance.py`` in the repository is the suite
    both built-in stores pass.
    """

    def upsert(self, records: Sequence[EmbeddingRecord]) -> int:
        """Insert records, replacing any with the same id. Return how many were sent."""
        ...

    def query(
        self, vector: Sequence[float], *, k: int, where: Where | None = None
    ) -> list[StoreHit]:
        """Return up to ``k`` records matching ``where``, most similar first."""
        ...

    def ids(self, where: Where | None = None) -> list[str]:
        """Return the ids of all records matching ``where`` (all records when ``None``)."""
        ...

    def delete(self, ids: Sequence[str]) -> None:
        """Delete records by id. Unknown ids are ignored."""
        ...

    def count(self) -> int:
        """Return how many records are stored."""
        ...


__all__ = ["VectorStore"]
