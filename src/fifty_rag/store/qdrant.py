"""``QdrantStore``: vectors in Qdrant, on a server, in Qdrant Cloud or in a local folder.

Requires the ``qdrant`` extra: ``pip install 'fifty-rag[qdrant]'``.
"""

from __future__ import annotations

import hashlib
import re
import threading
import uuid
import warnings
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any, Final, TypeVar

from fifty_rag.errors import VectorStoreError
from fifty_rag.store.filters import RANGE_OPS, Where, parse_where
from fifty_rag.store.keywords import term_weight, tokenize
from fifty_rag.store.models import EmbeddingRecord, StoredChunk, StoreHit

_T = TypeVar("_T")

_DENSE: Final[str] = "dense"
_KEYWORDS: Final[str] = "keywords"
_UPSERT_BATCH: Final[int] = 200
_PAGE: Final[int] = 1000
# Word weights are stored when a chunk is written, before the real average is known.
_AVERAGE_WORDS: Final[float] = 150.0
_PLAIN_KEY_RE: Final = re.compile(r"[A-Za-z0-9_-]+")


class QdrantStore:
    """A :class:`~fifty_rag.store.protocol.VectorStore` over one Qdrant collection.

    The collection is created on the first write.

    Args:
        url: Server address, e.g. ``http://localhost:6333``.
        path: Folder to keep the data in instead, without a server. One process at a time.
        api_key: Key for Qdrant Cloud or a protected server.
        collection: Collection name. Use one per corpus.
        timeout: Seconds to wait for the server.
    """

    def __init__(
        self,
        url: str | None = None,
        *,
        path: str | Path | None = None,
        api_key: str | None = None,
        collection: str = "fifty_rag",
        timeout: int = 60,
    ) -> None:
        if (url is None) == (path is None):
            raise ValueError("give either url or path")
        client_type = _import().QdrantClient
        try:
            if path is not None:
                client = client_type(path=str(path))
            else:
                client = client_type(url=url, api_key=api_key, timeout=timeout)
        except Exception as exc:  # the client raises many types here
            raise VectorStoreError(
                f"cannot open Qdrant: {type(exc).__name__}",
                context={"wrapped": type(exc).__name__},
            ) from exc
        self._setup(client, collection)

    @classmethod
    def from_client(cls, client: Any, *, collection: str = "fifty_rag") -> QdrantStore:
        """Use a ``QdrantClient`` you already have."""
        store = cls.__new__(cls)
        store._setup(client, collection)
        return store

    def _setup(self, client: Any, collection: str) -> None:
        self._client = client
        self._name = collection
        self._models = _import().models
        self._exists = False
        # Without a server the client keeps its data in SQLite, unprotected against threads.
        is_local = type(getattr(client, "_client", None)).__name__ == "QdrantLocal"
        self._lock: AbstractContextManager[Any] = threading.RLock() if is_local else nullcontext()

    def __repr__(self) -> str:
        return f"QdrantStore(collection={self._name!r})"

    def close(self) -> None:
        """Close the connection, or release the local folder."""
        self._client.close()

    def upsert(self, records: Sequence[EmbeddingRecord]) -> int:
        """Insert records, replacing any with the same id."""
        m = self._models

        def run() -> None:
            self._create(len(records[0].embedding))
            for start in range(0, len(records), _UPSERT_BATCH):
                self._client.upsert(
                    self._name,
                    points=[
                        m.PointStruct(
                            id=_point_id(r.id),
                            vector={
                                _DENSE: list(r.embedding),
                                _KEYWORDS: self._sparse(r.tokens, weighted=True),
                            },
                            payload={"id": r.id, "document": r.document, "metadata": r.metadata},
                        )
                        for r in records[start : start + _UPSERT_BATCH]
                    ],
                    wait=True,
                )

        if records:
            self._run("upsert", run)
        return len(records)

    def query(
        self, vector: Sequence[float], *, k: int, where: Where | None = None
    ) -> list[StoreHit]:
        """Return up to ``k`` matching records, most similar first."""
        hits = self._search("query", list(vector), _DENSE, k, where)
        return [h.model_copy(update={"score": min(1.0, h.score)}) for h in hits]

    def keyword_search(self, query: str, *, k: int, where: Where | None = None) -> list[StoreHit]:
        """Return up to ``k`` matching records that share a word with ``query``, best first."""
        tokens = sorted(set(tokenize(query)))
        if not tokens:
            return []
        sparse = self._sparse(tokens, weighted=False)
        hits = self._search("keyword_search", sparse, _KEYWORDS, k, where)
        return [h for h in hits if h.score > 0]

    def _search(
        self, action: str, query: Any, using: str, k: int, where: Where | None
    ) -> list[StoreHit]:
        condition = self._filter(where)

        def run() -> list[StoreHit]:
            if not self._has_collection():
                return []
            found = self._client.query_points(
                self._name,
                query=query,
                using=using,
                limit=k,
                query_filter=condition,
                with_payload=True,
            )
            return [StoreHit(**p.payload, score=max(0.0, p.score)) for p in found.points]

        return self._run(action, run)

    def get(self, where: Where | None = None, *, limit: int | None = None) -> list[StoredChunk]:
        """Return the matching records."""
        return [StoredChunk(**payload) for payload in self._scroll(where, True, limit)]

    def ids(self, where: Where | None = None) -> list[str]:
        """Return the ids of all matching records."""
        return [payload["id"] for payload in self._scroll(where, ["id"], None)]

    def _scroll(
        self, where: Where | None, fields: bool | list[str], limit: int | None
    ) -> list[dict[str, Any]]:
        condition = self._filter(where)

        def run() -> list[dict[str, Any]]:
            payloads: list[dict[str, Any]] = []
            offset = None
            while self._has_collection() and (limit is None or len(payloads) < limit):
                points, offset = self._client.scroll(
                    self._name,
                    scroll_filter=condition,
                    limit=_PAGE if limit is None else min(_PAGE, limit - len(payloads)),
                    offset=offset,
                    with_payload=fields,
                )
                payloads.extend(p.payload for p in points)
                if offset is None:
                    break
            return payloads

        return self._run("scroll", run)

    def delete(self, ids: Sequence[str]) -> None:
        """Delete records by id. Unknown ids are ignored."""

        def run() -> None:
            if self._has_collection():
                points = [_point_id(i) for i in ids]
                self._client.delete(self._name, points_selector=points, wait=True)

        if ids:
            self._run("delete", run)

    def count(self) -> int:
        """Return how many records are stored."""

        def run() -> int:
            if not self._has_collection():
                return 0
            return int(self._client.count(self._name, exact=True).count)

        return self._run("count", run)

    def _sparse(self, tokens: Sequence[str], *, weighted: bool) -> Any:
        weights: dict[int, float] = {}
        for token, count in Counter(tokens).items():
            index = int.from_bytes(hashlib.sha256(token.encode()).digest()[:4])
            weight = term_weight(count, len(tokens), _AVERAGE_WORDS) if weighted else 1.0
            weights[index] = weights.get(index, 0.0) + weight
        return self._models.SparseVector(indices=list(weights), values=list(weights.values()))

    def _filter(self, where: Where | None) -> Any:
        m = self._models

        def equals(key: str, value: object) -> Any:
            if isinstance(value, bool | str):
                return m.FieldCondition(key=key, match=m.MatchValue(value=value))
            # Matching a number exactly only works for integers; a range covers floats too.
            return m.FieldCondition(key=key, range=m.Range(gte=value, lte=value))

        must: list[Any] = []
        ranges: dict[str, dict[str, float]] = {}
        for name, op, value in parse_where(where):
            key = f"metadata.{name}" if _PLAIN_KEY_RE.fullmatch(name) else f'metadata."{name}"'
            if op in RANGE_OPS:
                ranges.setdefault(key, {})[op[1:]] = value
            elif op == "$in":
                must.append(m.Filter(should=[equals(key, option) for option in value]))
            else:
                must.append(equals(key, value))
        must += [m.FieldCondition(key=key, range=m.Range(**r)) for key, r in ranges.items()]
        return m.Filter(must=must) if must else None

    def _has_collection(self) -> bool:
        if not self._exists:
            self._exists = bool(self._client.collection_exists(self._name))
        return self._exists

    def _create(self, dim: int) -> None:
        if self._has_collection():
            return
        m = self._models
        try:
            self._client.create_collection(
                self._name,
                vectors_config={_DENSE: m.VectorParams(size=dim, distance=m.Distance.COSINE)},
                sparse_vectors_config={
                    _KEYWORDS: m.SparseVectorParams(modifier=m.Modifier.IDF),
                },
            )
        except Exception:
            # Another process may have created it a moment ago.
            if not self._has_collection():
                raise
        with warnings.catch_warnings():  # a local folder says it does not need them
            warnings.simplefilter("ignore", UserWarning)
            for field in ("doc_id", "lang", "source", "indexed_prefix"):
                self._client.create_payload_index(
                    self._name, f"metadata.{field}", field_schema=m.PayloadSchemaType.KEYWORD
                )
        self._exists = True

    def _run(self, action: str, fn: Callable[[], _T]) -> _T:
        try:
            with self._lock:
                return fn()
        except Exception as exc:  # the client raises many types here
            raise VectorStoreError(
                f"Qdrant {action} on {self._name!r} failed: {type(exc).__name__}",
                context={
                    "collection": self._name,
                    "action": action,
                    "wrapped": type(exc).__name__,
                },
            ) from exc


def _import() -> Any:
    try:
        import qdrant_client
    except ImportError as exc:
        raise VectorStoreError(
            "QdrantStore needs qdrant-client: pip install 'fifty-rag[qdrant]'",
            context={"wrapped": type(exc).__name__},
        ) from exc
    return qdrant_client


def _point_id(record_id: str) -> str:
    """Qdrant only takes numbers and UUIDs as ids."""
    return str(uuid.UUID(bytes=hashlib.sha256(record_id.encode()).digest()[:16]))


__all__ = ["QdrantStore"]
