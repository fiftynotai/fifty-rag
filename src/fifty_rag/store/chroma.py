"""``ChromaStore``: persistent storage in an embedded ChromaDB folder. No server needed.

Requires the ``chroma`` extra: ``pip install 'fifty-rag[chroma]'``. ``chromadb`` is
imported only when a store is opened, so ``import fifty_rag`` works without it.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final, Literal, TypeVar

from pydantic import BaseModel, ConfigDict

from fifty_rag.errors import VectorStoreError
from fifty_rag.store.filters import Where, parse_where
from fifty_rag.store.keywords import bm25, tokenize
from fifty_rag.store.models import EmbeddingRecord, StoredChunk, StoreHit

DEFAULT_COLLECTION: Final[str] = "fifty_rag"
_DEFAULT_BATCH: Final[int] = 5000

_T = TypeVar("_T")

# Chroma builds one shared system per path on the first client, so concurrent first
# opens must not see each other's half-built state.
_OPEN_LOCK: Final = threading.Lock()


def _open_client(path: str) -> Any:  # chromadb is an optional import
    with _OPEN_LOCK:
        try:
            import chromadb
        except ImportError as exc:
            raise VectorStoreError(
                "ChromaStore needs chromadb: pip install 'fifty-rag[chroma]'",
                context={"wrapped": type(exc).__name__},
            ) from exc
        try:
            return chromadb.PersistentClient(path=path)
        except Exception as exc:  # chromadb raises many types here
            raise VectorStoreError(
                f"cannot open the Chroma store: {type(exc).__name__}",
                context={"path": path, "wrapped": type(exc).__name__},
            ) from exc


def _to_chroma_where(where: Where | None) -> dict[str, Any] | None:
    clauses = [{key: {op: value}} for key, op, value in parse_where(where)]
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


# Chroma can only look for text inside the document, so the normalized words are stored
# after the text, behind a separator that is removed again on the way out.
_SEPARATOR: Final[str] = "\x1e"


def _pack(record: EmbeddingRecord) -> str:
    return f"{record.document}{_SEPARATOR} {' '.join(record.tokens)} "


def _unpack(packed: str) -> tuple[str, list[str]]:
    document, separator, words = packed.rpartition(_SEPARATOR)
    return (document, words.split()) if separator else (packed, tokenize(packed))


class ChromaStore:
    """A :class:`~fifty_rag.store.protocol.VectorStore` over one Chroma collection.

    Args:
        path: Folder for the database. Created if it does not exist.
        collection: Collection name. Use one per corpus to keep several in one folder.
            Chroma allows 3 to 512 characters from ``[a-zA-Z0-9._-]``.
    """

    def __init__(self, path: str | Path, *, collection: str = DEFAULT_COLLECTION) -> None:
        self._client = _open_client(str(path))
        self._name = collection

    @classmethod
    def from_client(cls, client: Any, *, collection: str = DEFAULT_COLLECTION) -> ChromaStore:
        """Use a Chroma client you already have, such as ``chromadb.HttpClient``."""
        store = cls.__new__(cls)
        store._client = client
        store._name = collection
        return store

    def __repr__(self) -> str:
        return f"ChromaStore(collection={self._name!r})"

    def upsert(self, records: Sequence[EmbeddingRecord]) -> int:
        """Insert records, replacing any with the same id."""

        def run(collection: Any) -> None:
            size = self._batch_size()
            for start in range(0, len(records), size):
                batch = records[start : start + size]
                # Chroma merges metadata into an existing record, so a key that is gone
                # from the new version would survive. Setting it to None removes it.
                old = collection.get(ids=[r.id for r in batch], include=["metadatas"])
                gone = {
                    record_id: dict.fromkeys(metadata or {})
                    for record_id, metadata in zip(old["ids"], old["metadatas"], strict=True)
                }
                collection.upsert(
                    ids=[r.id for r in batch],
                    embeddings=[list(r.embedding) for r in batch],
                    documents=[_pack(r) for r in batch],
                    metadatas=[{**gone.get(r.id, {}), **r.metadata} for r in batch],
                )

        if records:
            self._run("upsert", run)
        return len(records)

    def query(
        self, vector: Sequence[float], *, k: int, where: Where | None = None
    ) -> list[StoreHit]:
        """Return up to ``k`` matching records, most similar first."""
        chroma_where = _to_chroma_where(where)

        def run(collection: Any) -> list[StoreHit]:
            raw = collection.query(
                query_embeddings=[list(vector)],
                n_results=k,
                where=chroma_where,
                include=["documents", "metadatas", "distances"],
            )
            rows = zip(
                raw["ids"][0],
                raw["documents"][0],
                raw["metadatas"][0],
                raw["distances"][0],
                strict=True,
            )
            return [
                StoreHit(
                    id=record_id,
                    document=_unpack(document)[0],
                    metadata=dict(metadata),
                    # Cosine distance is 1 - similarity.
                    score=min(1.0, max(0.0, 1.0 - float(distance))),
                )
                for record_id, document, metadata, distance in rows
            ]

        return self._run("query", run)

    def keyword_search(self, query: str, *, k: int, where: Where | None = None) -> list[StoreHit]:
        """Return up to ``k`` matching records that share a word with ``query``, best first.

        Chroma has no ranked keyword search, so every chunk holding one of the words is read
        and scored here. With hundreds of thousands of chunks, prefer Postgres or Qdrant.
        """
        chroma_where = _to_chroma_where(where)
        terms = sorted(set(tokenize(query)))
        if not terms:
            return []
        clauses: list[dict[str, Any]] = [{"$contains": f" {term} "} for term in terms]
        contains = clauses[0] if len(clauses) == 1 else {"$or": clauses}
        found = self._run("get", lambda c: self._read(c, chroma_where, contains=contains))
        total = self.count() if where is None else len(self.ids(where))
        scores = bm25(query, [tokens for _, tokens in found], total=max(total, len(found)))
        hits = [
            StoreHit(**chunk.model_dump(), score=score)
            for (chunk, _), score in zip(found, scores, strict=True)
            if score > 0
        ]
        hits.sort(key=lambda h: -h.score)
        return hits[:k]

    def get(self, where: Where | None = None, *, limit: int | None = None) -> list[StoredChunk]:
        """Return the matching records."""
        chroma_where = _to_chroma_where(where)
        found = self._run("get", lambda c: self._read(c, chroma_where, limit=limit))
        return [chunk for chunk, _ in found]

    @staticmethod
    def _read(
        collection: Any,
        where: dict[str, Any] | None,
        *,
        contains: dict[str, Any] | None = None,
        limit: int | None = None,
    ) -> list[tuple[StoredChunk, list[str]]]:
        raw = collection.get(
            where=where, where_document=contains, limit=limit, include=["documents", "metadatas"]
        )
        found = []
        for record_id, packed, metadata in zip(
            raw["ids"], raw["documents"], raw["metadatas"], strict=True
        ):
            document, tokens = _unpack(packed)
            chunk = StoredChunk(id=record_id, document=document, metadata=dict(metadata))
            found.append((chunk, tokens))
        return found

    def ids(self, where: Where | None = None) -> list[str]:
        """Return the ids of all matching records."""
        chroma_where = _to_chroma_where(where)
        return self._run("get", lambda c: list(c.get(where=chroma_where, include=[])["ids"]))

    def delete(self, ids: Sequence[str]) -> None:
        """Delete records by id. Unknown ids are ignored."""

        def run(collection: Any) -> None:
            size = self._batch_size()
            for start in range(0, len(ids), size):
                collection.delete(ids=list(ids[start : start + size]))

        if ids:
            self._run("delete", run)

    def count(self) -> int:
        """Return how many records are stored."""
        return self._run("count", lambda c: int(c.count()))

    def _batch_size(self) -> int:
        get_max = getattr(self._client, "get_max_batch_size", None)
        return int(get_max()) if get_max is not None else _DEFAULT_BATCH

    def _collection(self) -> Any:
        collection = self._client.get_or_create_collection(
            name=self._name,
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )
        # The setting is ignored for a collection that already exists. Scores would be
        # wrong under another metric, so refuse it.
        config = collection.configuration
        space = (config.get("hnsw") or config.get("spann") or {}).get("space", "cosine")
        if space != "cosine":
            raise VectorStoreError(
                f"collection {self._name!r} uses the {space!r} metric; fifty-rag needs 'cosine'",
                context={"collection": self._name, "space": space},
            )
        return collection

    def _run(self, action: str, fn: Callable[[Any], _T]) -> _T:
        try:
            return fn(self._collection())
        except VectorStoreError:
            raise
        except Exception as exc:  # chromadb raises many types here
            raise VectorStoreError(
                f"Chroma {action} on {self._name!r} failed: {type(exc).__name__}",
                context={
                    "collection": self._name,
                    "action": action,
                    "wrapped": type(exc).__name__,
                },
            ) from exc


StoreState = Literal["ok", "missing", "unopenable", "empty"]


class StoreInventory(BaseModel):
    """What :func:`inspect_chroma_store` found.

    ``state`` is ``missing`` (no such folder), ``unopenable`` (``wrapped`` names the
    exception class), ``empty`` (no chunks or no such collection) or ``ok``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    collection: str
    state: StoreState
    chunks: int = 0
    wrapped: str | None = None


def inspect_chroma_store(
    path: str | Path, *, collection: str = DEFAULT_COLLECTION
) -> StoreInventory:
    """Check a store for a health endpoint. Never raises.

    It creates neither the folder nor the collection. Opening an existing but empty
    folder does make Chroma write its database file there.
    """
    location = str(path)

    def report(state: StoreState, chunks: int = 0, wrapped: str | None = None) -> StoreInventory:
        return StoreInventory(
            path=location, collection=collection, state=state, chunks=chunks, wrapped=wrapped
        )

    try:
        if not location.strip() or not Path(location).is_dir():
            return report("missing")
        client = _open_client(location)
        present = {c.name: c for c in client.list_collections()}
        chunks = int(present[collection].count()) if collection in present else 0
    except VectorStoreError as exc:
        return report("unopenable", wrapped=str(exc.context.get("wrapped")))
    except Exception as exc:  # every failure is a verdict
        return report("unopenable", wrapped=type(exc).__name__)
    return report("ok" if chunks else "empty", chunks)


__all__ = [
    "DEFAULT_COLLECTION",
    "ChromaStore",
    "StoreInventory",
    "StoreState",
    "inspect_chroma_store",
]
