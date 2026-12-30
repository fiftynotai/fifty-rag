"""What goes into a vector store and what comes out of it."""

from __future__ import annotations

import hashlib
import json

from pydantic import BaseModel, ConfigDict, Field

from fifty_rag.chunk.models import Chunk
from fifty_rag.ingest.models import Scalar
from fifty_rag.store.keywords import tokenize


class EmbeddingRecord(BaseModel):
    """One chunk, its vector and flat metadata, ready to store."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, description="Deterministic id, see deterministic_id().")
    embedding: tuple[float, ...] = Field(description="The chunk's vector.")
    document: str = Field(min_length=1, description="The chunk's text.")
    metadata: dict[str, Scalar] = Field(description="Flat metadata, usable in filters.")
    keywords: str = Field(
        default="", description="Extra words keyword search finds the chunk by, e.g. its title."
    )

    @property
    def tokens(self) -> list[str]:
        """The words keyword search finds this record by."""
        return tokenize(f"{self.keywords}\n{self.document}")


class StoredChunk(BaseModel):
    """One chunk as a store returns it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    document: str
    metadata: dict[str, Scalar]


class StoreHit(StoredChunk):
    """One search hit."""

    score: float = Field(
        ge=0,
        description="From query(): cosine similarity in [0, 1]. From keyword_search(): a BM25 "
        "score, only good for ordering the hits of one search.",
    )


def deterministic_id(*, doc_id: str, lang: str | None, pages: tuple[int, ...], index: int) -> str:
    """Return the id for a chunk's position, so indexing it again overwrites it."""
    key = json.dumps([doc_id, lang, list(pages), index], ensure_ascii=False)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def build_record(chunk: Chunk, embedding: tuple[float, ...]) -> EmbeddingRecord:
    """Combine a chunk and its vector into a record with flat metadata."""
    metadata: dict[str, Scalar] = {
        **chunk.metadata,
        "doc_id": chunk.doc_id,
        "heading_path": json.dumps(list(chunk.heading_path), ensure_ascii=False),
        "pages": ",".join(str(p) for p in chunk.pages),
        "page_first": chunk.pages[0],
        "page_last": chunk.pages[-1],
        "index": chunk.index,
        # Always present ("" when unset), so a document without a language can be selected.
        "lang": chunk.lang or "",
    }
    for key in ("file", "source", "title", "version"):
        value = getattr(chunk, key)
        if value is not None:
            metadata[key] = value
    if chunk.context is not None:
        metadata["context_text"] = chunk.context
    return EmbeddingRecord(
        id=deterministic_id(
            doc_id=chunk.doc_id, lang=chunk.lang, pages=chunk.pages, index=chunk.index
        ),
        embedding=embedding,
        document=chunk.text,
        metadata=metadata,
        keywords=chunk.context_header,
    )


__all__ = ["EmbeddingRecord", "StoreHit", "StoredChunk", "build_record", "deterministic_id"]
