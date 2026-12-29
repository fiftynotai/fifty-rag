"""``InMemoryStore``: a store with no dependencies, for tests, demos and small corpora."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence

from fifty_rag.errors import VectorStoreError
from fifty_rag.store.filters import Where, matches, parse_where
from fifty_rag.store.models import EmbeddingRecord, StoreHit


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    norm = math.hypot(*a) * math.hypot(*b)
    if norm == 0.0:
        return 0.0
    return min(1.0, max(0.0, sum(x * y for x, y in zip(a, b, strict=True)) / norm))


class InMemoryStore:
    """Exact cosine search over a dict. Nothing is written to disk."""

    def __init__(self) -> None:
        self._records: dict[str, EmbeddingRecord] = {}
        self._dim: int | None = None
        self._lock = threading.Lock()

    def upsert(self, records: Sequence[EmbeddingRecord]) -> int:
        """Insert records, replacing any with the same id."""
        with self._lock:
            dim = self._dim
            for record in records:
                dim = len(record.embedding) if dim is None else dim
                self._check_dim(len(record.embedding), dim)
            self._dim = dim
            self._records.update({r.id: r for r in records})
        return len(records)

    def query(
        self, vector: Sequence[float], *, k: int, where: Where | None = None
    ) -> list[StoreHit]:
        """Return up to ``k`` matching records, most similar first."""
        conditions = parse_where(where)
        with self._lock:
            dim, records = self._dim, list(self._records.values())
        if dim is not None:
            self._check_dim(len(vector), dim)
        hits = [
            StoreHit(
                id=r.id,
                document=r.document,
                metadata=r.metadata,
                score=_cosine(vector, r.embedding),
            )
            for r in records
            if matches(r.metadata, conditions)
        ]
        hits.sort(key=lambda h: -h.score)
        return hits[:k]

    def ids(self, where: Where | None = None) -> list[str]:
        """Return the ids of all matching records."""
        conditions = parse_where(where)
        with self._lock:
            return [r.id for r in self._records.values() if matches(r.metadata, conditions)]

    def delete(self, ids: Sequence[str]) -> None:
        """Delete records by id. Unknown ids are ignored."""
        with self._lock:
            for record_id in ids:
                self._records.pop(record_id, None)

    def count(self) -> int:
        """Return how many records are stored."""
        with self._lock:
            return len(self._records)

    @staticmethod
    def _check_dim(got: int, expected: int) -> None:
        if got != expected:
            raise VectorStoreError(
                f"vector has {got} dimensions but the store holds {expected}",
                context={"dim": expected, "got": got},
            )


__all__ = ["InMemoryStore"]
