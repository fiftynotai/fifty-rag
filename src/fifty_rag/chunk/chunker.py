"""Split a document into chunks along its headings, falling back to size-based splits."""

from __future__ import annotations

from fifty_rag.chunk.models import Chunk, ChunkConfig
from fifty_rag.chunk.recursive import recursive_split
from fifty_rag.chunk.structure import detect_markdown_segments, detect_segments
from fifty_rag.ingest.models import IngestedDocument


def chunk_document(document: IngestedDocument, config: ChunkConfig | None = None) -> list[Chunk]:
    """Split a document into citable chunks, in document order.

    Formats that mark their headings are split at them. PDF, plain text and unstyled DOCX
    files are split at numbered or labelled section lines (see :mod:`fifty_rag.chunk.structure`). Pages are never merged, so each
    chunk cites one exact page.
    """
    cfg = config if config is not None else ChunkConfig()
    meta = document.metadata
    detect = detect_markdown_segments if document.markdown else detect_segments
    chunks: list[Chunk] = []

    for page in document.pages:
        if not page.text.strip():
            continue
        for heading_path, segment in detect(page.text):
            if cfg.size_fn(segment) <= cfg.max_chars:
                pieces = [segment]
            else:
                pieces = recursive_split(
                    segment,
                    target_chars=cfg.target_chars,
                    max_chars=cfg.max_chars,
                    overlap_chars=cfg.overlap_chars,
                    size_fn=cfg.size_fn,
                )
            for piece in pieces:
                text = piece.strip()
                if text:
                    chunks.append(
                        Chunk(
                            text=text,
                            doc_id=meta.doc_id,
                            lang=meta.lang,
                            file=meta.file,
                            source=meta.source,
                            title=meta.title,
                            version=meta.version,
                            heading_path=heading_path,
                            pages=(page.index,),
                            index=len(chunks),
                            metadata=meta.extra,
                        )
                    )
    return chunks


__all__ = ["chunk_document"]
