"""Models for chunking: the :class:`Chunk` and its :class:`ChunkConfig`."""

from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field, field_validator

from fifty_rag.ingest.models import Scalar, check_custom_metadata


class Chunk(BaseModel):
    """A retrieval-sized slice of a document, with everything needed to cite it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1, description="Chunk text (non-empty).")
    context: str | None = Field(
        default=None, description="Larger text to give back with a hit instead of the chunk's own."
    )
    doc_id: str = Field(min_length=1, description="Id of the document it came from.")
    lang: str | None = Field(default=None, min_length=1, description="Document language.")
    file: str | None = Field(default=None, description="File name or relative path.")
    source: str | None = Field(default=None, description="Where the document came from.")
    title: str | None = Field(default=None, description="Document title.")
    version: str | None = Field(default=None, description="Document version.")
    heading_path: tuple[str, ...] = Field(
        default=(), description="Headings above the chunk, outermost first. () when none found."
    )
    pages: tuple[int, ...] = Field(min_length=1, description="Zero-based source page indices.")
    index: int = Field(ge=0, description="Zero-based position within the document.")
    metadata: dict[str, Scalar] = Field(default_factory=dict, description="Your own metadata.")

    @property
    def context_header(self) -> str:
        """Title and headings, which say what the text is about when it does not itself."""
        parts = [self.title or "", *self.heading_path]
        return " > ".join(part for part in parts if part and not self.text.startswith(part))

    _check_metadata = field_validator("metadata")(check_custom_metadata)


class ChunkConfig(BaseModel):
    """Chunk sizes, in characters unless you pass another ``size_fn`` (such as a token count).

    A section, page or record is kept whole up to ``max_chars``. Larger ones are split into
    pieces of about ``target_chars`` that overlap by up to ``overlap_chars``.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    target_chars: int = Field(default=1000, gt=0, description="Size to aim for when splitting.")
    max_chars: int = Field(default=1400, gt=0, description="Largest chunk.")
    overlap_chars: int = Field(default=150, ge=0, description="Overlap between split pieces.")
    size_fn: Callable[[str], int] = Field(default=len, description="Measures a text's size.")

    def model_post_init(self, _context: object) -> None:
        """Check how the sizes relate to each other."""
        if self.max_chars < self.target_chars:
            raise ValueError(
                f"max_chars ({self.max_chars}) must be >= target_chars ({self.target_chars})"
            )
        if self.overlap_chars >= self.target_chars:
            raise ValueError(
                f"overlap_chars ({self.overlap_chars}) must be < target_chars ({self.target_chars})"
            )


__all__ = ["Chunk", "ChunkConfig"]
