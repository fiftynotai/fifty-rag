"""``chunk_document``: run a chunker and turn its pieces into citable chunks."""

from __future__ import annotations

from fifty_rag.chunk.chunkers import SectionChunker
from fifty_rag.chunk.models import Chunk, ChunkConfig
from fifty_rag.chunk.protocol import Chunker, ChunkFunction, Piece
from fifty_rag.chunk.recursive import trim
from fifty_rag.ingest.models import IngestedDocument


def chunk_document(
    document: IngestedDocument, chunker: Chunker | ChunkFunction | ChunkConfig | None = None
) -> list[Chunk]:
    """Split a document into citable chunks, in document order.

    Args:
        document: The loaded document.
        chunker: Any :class:`~fifty_rag.chunk.protocol.Chunker`, or a function that takes the
            document and returns its parts. A :class:`~fifty_rag.ChunkConfig` sets the sizes
            of the default, :class:`~fifty_rag.SectionChunker`.

    Raises:
        TypeError: If the chunker returns something else than text and pieces.
    """
    if chunker is None or isinstance(chunker, ChunkConfig):
        chunker = SectionChunker(chunker)
    items = chunker.chunk(document) if isinstance(chunker, Chunker) else chunker(document)
    if isinstance(items, str):
        raise TypeError(f"{chunker!r} must return a list of chunks, not one text")
    meta = document.metadata
    finder = _PageFinder(document)
    chunks: list[Chunk] = []
    for item in items:
        if not isinstance(item, str | Piece):
            raise TypeError(
                f"{chunker!r} must return texts or Piece objects, not {type(item).__name__}"
            )
        piece = Piece(text=item) if isinstance(item, str) else item
        text = trim(piece.text)
        if not text:
            continue
        chunks.append(
            Chunk(
                text=text,
                context=piece.context if piece.context and piece.context.strip() else None,
                doc_id=meta.doc_id,
                lang=meta.lang,
                file=meta.file,
                source=meta.source,
                title=meta.title,
                version=meta.version,
                heading_path=piece.heading_path,
                pages=piece.pages or finder.find(piece),
                index=len(chunks),
                metadata={**meta.extra, **piece.metadata},
            )
        )
    return chunks


class _PageFinder:
    """Finds the pages a text came from. Differences in spacing do not matter."""

    def __init__(self, document: IngestedDocument) -> None:
        self._document = document
        self._text: str | None = None
        self._ends: list[tuple[int, int]] = []  # (page, end of its text)
        self._last = 0

    def find(self, piece: Piece) -> tuple[int, ...]:
        """Return the pages of a piece: all pages with text if it is not found anywhere."""
        if self._text is None:
            self._text = ""
            parts, end = [], 0
            for page in self._document.pages:
                if part := "".join(page.text.split()):
                    parts.append(part)
                    end += len(part)
                    self._ends.append((page.index, end))
            self._text = "".join(parts)
        if len(self._ends) > 1:
            for text in (piece.text, piece.context or ""):
                wanted = "".join(text.split())
                # Text that occurs twice is more likely to be the one after the last piece.
                start = self._text.find(wanted, self._last)
                start = start if start >= 0 else self._text.find(wanted)
                if wanted and start >= 0:
                    self._last = start
                    first = next(i for i, (_, end) in enumerate(self._ends) if start < end)
                    stop = start + len(wanted)
                    last = next(i for i, (_, end) in enumerate(self._ends) if stop <= end)
                    return tuple(page for page, _ in self._ends[first : last + 1])
        return tuple(page for page, _ in self._ends) or (0,)


__all__ = ["chunk_document"]
