"""Vector stores: the interface, an in-memory store and a ChromaDB store."""

from __future__ import annotations

from fifty_rag.store.chroma import (
    ChromaStore,
    StoreInventory,
    StoreState,
    inspect_chroma_store,
)
from fifty_rag.store.filters import Where, matches, parse_where
from fifty_rag.store.memory import InMemoryStore
from fifty_rag.store.models import EmbeddingRecord, StoreHit, build_record, deterministic_id
from fifty_rag.store.protocol import VectorStore

__all__ = [
    "ChromaStore",
    "EmbeddingRecord",
    "InMemoryStore",
    "StoreHit",
    "StoreInventory",
    "StoreState",
    "VectorStore",
    "Where",
    "build_record",
    "deterministic_id",
    "inspect_chroma_store",
    "matches",
    "parse_where",
]
