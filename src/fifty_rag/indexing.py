"""``index_chunks``: embed chunks, store them and remove what they replace."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from fifty_rag.chunk.models import Chunk
from fifty_rag.embed.protocol import Embedder
from fifty_rag.errors import EmbeddingBackendError
from fifty_rag.ingest.models import Scalar
from fifty_rag.store.models import EmbeddingRecord, build_record
from fifty_rag.store.protocol import VectorStore

_log: Final = logging.getLogger(__name__)


class SkippedFile(BaseModel):
    """A file that could not be loaded and was skipped."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    file: str
    reason: str


class IndexResult(BaseModel):
    """What an indexing call did."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    documents: int = Field(default=0, ge=0, description="Documents stored.")
    chunks: int = Field(default=0, ge=0, description="Chunks stored.")
    removed: int = Field(default=0, ge=0, description="Outdated chunks deleted.")
    unchanged: int = Field(default=0, ge=0, description="Documents already up to date.")
    deleted: tuple[str, ...] = Field(
        default=(), description="Ids of documents deleted because their file is gone."
    )
    skipped: tuple[SkippedFile, ...] = Field(
        default=(), description="Files skipped with on_error='skip'."
    )


def text_to_embed(chunk: Chunk) -> str:
    """Return the chunk's text under its title and headings, which the text may rely on."""
    header = chunk.context_header
    return f"{header}\n\n{chunk.text}" if header else chunk.text


def index_chunks(
    chunks: Sequence[Chunk],
    *,
    embedder: Embedder,
    store: VectorStore,
    batch_size: int = 100,
    markers: Mapping[tuple[str, str | None], Mapping[str, Scalar]] | None = None,
) -> IndexResult:
    """Store chunks, replacing any earlier version of the same documents.

    The chunks given for a document (one ``doc_id`` and ``lang``) are taken as all of its
    chunks: whatever else the store holds for it is deleted. Everything is embedded before
    the store is touched, so a failed embedding call leaves the old version in place.

    Args:
        chunks: Chunks of one or more whole documents.
        embedder: Any embedder. Use the same model for every call on one store.
        store: Any vector store.
        batch_size: Most texts per embedding request.
        markers: Reserved metadata to store per ``(doc_id, lang)``. Used by the pipeline to
            recognize documents that have not changed.

    Raises:
        ValueError: If ``batch_size`` is not positive or two chunks share a position.
        EmbeddingBackendError: If an embedding request fails.
        VectorStoreError: If the store fails.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    records: list[EmbeddingRecord] = []
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        result = embedder.embed_documents([text_to_embed(c) for c in batch])
        if len(result.vectors) != len(batch):
            raise EmbeddingBackendError(
                "Embedder returned a different number of vectors than texts",
                context={"n_texts": len(batch), "n_vectors": len(result.vectors)},
            )
        for chunk, vector in zip(batch, result.vectors, strict=True):
            record = build_record(chunk, vector)
            record.metadata.update((markers or {}).get((chunk.doc_id, chunk.lang), {}))
            records.append(record)

    new_ids = {r.id for r in records}
    if len(new_ids) != len(records):
        raise ValueError("two chunks have the same doc_id, lang, pages and index")
    if not records:
        return IndexResult()

    store.upsert(records)
    documents = {(r.metadata["doc_id"], r.metadata["lang"]) for r in records}
    stale = [
        record_id
        for doc_id, lang in documents
        for record_id in store.ids({"doc_id": doc_id, "lang": lang})
        if record_id not in new_ids
    ]
    store.delete(stale)
    _log.debug(
        "index.done documents=%s chunks=%s removed=%s", len(documents), len(records), len(stale)
    )
    return IndexResult(documents=len(documents), chunks=len(records), removed=len(stale))


__all__ = ["IndexResult", "SkippedFile", "index_chunks", "text_to_embed"]
