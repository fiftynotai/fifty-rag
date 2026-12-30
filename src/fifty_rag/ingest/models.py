"""Typed, immutable models for a loaded document."""

from __future__ import annotations

import re
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, field_validator

Scalar = str | int | float | bool
"""A value that can be stored as metadata and filtered on."""

UNSAFE_KEY_RE: Final = re.compile(r"[.\"\\\[\]\x00-\x1f]")
"""Characters that mean something else in a database's own path syntax."""

RESERVED_METADATA_KEYS: Final[frozenset[str]] = frozenset(
    {
        "context_text",
        "doc_id",
        "file",
        "fingerprint",
        "heading_path",
        "index",
        "indexed_prefix",
        "lang",
        "page_first",
        "page_last",
        "pages",
        "source",
        "title",
        "version",
    }
)
"""Keys the package writes itself. All of them can be used in a search filter."""


def check_custom_metadata(metadata: dict[str, Scalar]) -> dict[str, Scalar]:
    """Return ``metadata`` unchanged, or raise ``ValueError`` for a key we cannot store."""
    clash = sorted(RESERVED_METADATA_KEYS & metadata.keys())
    if clash:
        raise ValueError(f"reserved metadata key(s): {', '.join(clash)}")
    if any(not key or key.startswith(("$", "chroma:")) for key in metadata):
        raise ValueError("metadata keys must be non-empty and not start with '$' or 'chroma:'")
    if any(UNSAFE_KEY_RE.search(key) for key in metadata):
        raise ValueError(
            "metadata keys cannot contain dots, quotes, brackets or control characters"
        )
    return metadata


class PageText(BaseModel):
    """One page, slide or sheet of text. Other formats have a single page 0."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int = Field(ge=0, description="Zero-based page index within the document.")
    text: str = Field(description="Normalized page text (may be empty).")


class DocumentMetadata(BaseModel):
    """What is known about a document besides its text.

    ``doc_id`` identifies the document: indexing the same id again replaces it. Two
    languages of one document may share an id when each has its ``lang`` set.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    doc_id: str = Field(min_length=1, description="Stable document id.")
    file: str | None = Field(default=None, description="File name or relative path.")
    lang: str | None = Field(default=None, min_length=1, description="Language code, e.g. 'en'.")
    source: str | None = Field(default=None, description="Where the document came from.")
    title: str | None = Field(default=None, description="Human-readable title.")
    version: str | None = Field(default=None, description="Document version.")
    extra: dict[str, Scalar] = Field(
        default_factory=dict, description="Your own metadata, usable in search filters."
    )

    _check_extra = field_validator("extra")(check_custom_metadata)


class IngestedDocument(BaseModel):
    """A loaded, normalized document ready for chunking."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metadata: DocumentMetadata
    ext: str = Field(min_length=1, description="Format the text came from, e.g. 'pdf'.")
    text: str = Field(description="Whole-document text (pages joined by newlines).")
    pages: tuple[PageText, ...] = Field(description="Per-page text in document order.")
    markdown: bool = Field(default=False, description="Whether '#' lines are headings.")

    @property
    def page_count(self) -> int:
        """Number of pages (1 for formats without pages)."""
        return len(self.pages)


__all__ = [
    "RESERVED_METADATA_KEYS",
    "DocumentMetadata",
    "IngestedDocument",
    "PageText",
    "Scalar",
    "check_custom_metadata",
]
