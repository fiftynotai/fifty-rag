"""What a search returns: scored chunks with their citations."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from fifty_rag.ingest.models import RESERVED_METADATA_KEYS, Scalar


class Citation(BaseModel):
    """Where a chunk came from."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    doc_id: str = Field(description="Id of the source document.")
    lang: str | None = Field(default=None, description="Document language, if set.")
    file: str | None = Field(default=None, description="File name or relative path.")
    source: str | None = Field(default=None, description="Where the document came from.")
    title: str | None = Field(default=None, description="Document title.")
    version: str | None = Field(default=None, description="Document version.")
    heading_path: tuple[str, ...] = Field(
        default=(), description="Headings above the chunk. () when none was found."
    )
    pages: tuple[int, ...] = Field(default=(), description="Zero-based page indices.")
    index: int = Field(ge=0, description="Zero-based position of the chunk in its document.")
    metadata: dict[str, Scalar] = Field(default_factory=dict, description="Your own metadata.")

    @property
    def page_numbers(self) -> tuple[int, ...]:
        """Pages as a reader counts them, starting at 1."""
        return tuple(page + 1 for page in self.pages)

    @classmethod
    def from_metadata(cls, meta: dict[str, Scalar]) -> Citation:
        """Rebuild a citation from the metadata :func:`~fifty_rag.store.build_record` wrote.

        Raises:
            KeyError: If ``doc_id`` or ``index`` is missing.
            ValueError: If a value is malformed.
        """
        optional: dict[str, Any] = {
            key: str(meta[key])
            for key in ("lang", "file", "source", "title", "version")
            if meta.get(key)
        }
        pages = str(meta.get("pages", ""))
        return cls(
            doc_id=str(meta["doc_id"]),
            heading_path=tuple(json.loads(str(meta.get("heading_path") or "[]"))),
            pages=tuple(int(p) for p in pages.split(",")) if pages else (),
            index=int(meta["index"]),
            metadata={k: v for k, v in meta.items() if k not in RESERVED_METADATA_KEYS},
            **optional,
        )


class RetrievedChunk(BaseModel):
    """One search hit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1, description="The chunk's text.")
    score: float = Field(
        ge=0,
        le=1,
        description="How well it ranked, in [0, 1]. The similarity in vector mode; otherwise "
        "only comparable within one search.",
    )
    similarity: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Cosine similarity to the query. None if only the keywords matched.",
    )
    context: str | None = Field(
        default=None,
        description="More text around the hit: its neighbours if you asked for "
        "them, or what the chunker chose to give back.",
    )
    citation: Citation = Field(description="Where the text came from.")


class RetrievalResult(BaseModel):
    """The hits for one query, best first.

    With a reranker the order is the reranker's, so scores may not be descending.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    query: str = Field(description="The query as given.")
    lang: str | None = Field(default=None, description="Language searched; None means all.")
    chunks: tuple[RetrievedChunk, ...] = Field(default=(), description="The hits, best first.")


__all__ = ["Citation", "RetrievalResult", "RetrievedChunk"]
