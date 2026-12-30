"""The :class:`Chunker` interface. Implement it to split documents your own way."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator

from fifty_rag.ingest.models import IngestedDocument, Scalar, check_custom_metadata


class Piece(BaseModel):
    """One part of a document, as a chunker returns it. Only ``text`` is required.

    The package adds the document's id, title, metadata and so on.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(description="What is embedded and searched. Blank pieces are dropped.")
    context: str | None = Field(
        default=None,
        description="A larger or different text to give back with a hit, e.g. the whole section.",
    )
    heading_path: tuple[str, ...] = Field(default=(), description="Headings above it.")
    pages: tuple[int, ...] | None = Field(
        default=None, description="Zero-based pages. By default found by looking for the text."
    )
    metadata: dict[str, Scalar] = Field(
        default_factory=dict, description="Values to filter on, added to the document's own."
    )

    _check_metadata = field_validator("metadata")(check_custom_metadata)


@runtime_checkable
class Chunker(Protocol):
    """Splits a document. Any class with this method fits, no base class needed.

    Give it a ``__repr__`` that shows its settings: the pipeline uses it to notice that
    files must be indexed again after a setting changed.
    """

    def chunk(self, document: IngestedDocument) -> Iterable[Piece | str]:
        """Return the document's parts in order, as :class:`Piece` or plain text.

        ``document.pages`` has the text by page and ``document.text`` all of it.
        """
        ...


ChunkFunction = Callable[[IngestedDocument], Iterable[Piece | str]]
"""A plain function works as a chunker too."""

__all__ = ["ChunkFunction", "Chunker", "Piece"]
