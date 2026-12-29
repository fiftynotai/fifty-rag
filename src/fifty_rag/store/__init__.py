"""Vector stores: the interface, and stores in memory, Chroma, PostgreSQL and Qdrant."""

from __future__ import annotations

from fifty_rag.store.chroma import (
    ChromaStore,
    StoreInventory,
    StoreState,
    inspect_chroma_store,
)
from fifty_rag.store.filters import Where, matches, parse_where
from fifty_rag.store.memory import InMemoryStore
from fifty_rag.store.models import (
    EmbeddingRecord,
    StoredChunk,
    StoreHit,
    build_record,
    deterministic_id,
)
from fifty_rag.store.postgres import PostgresStore
from fifty_rag.store.protocol import VectorStore
from fifty_rag.store.qdrant import QdrantStore

__all__ = [
    "ChromaStore",
    "EmbeddingRecord",
    "InMemoryStore",
    "PostgresStore",
    "QdrantStore",
    "StoreHit",
    "StoreInventory",
    "StoreState",
    "StoredChunk",
    "VectorStore",
    "Where",
    "build_record",
    "deterministic_id",
    "inspect_chroma_store",
    "matches",
    "parse_where",
]
