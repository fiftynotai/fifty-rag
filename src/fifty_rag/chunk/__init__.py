"""Split documents into retrieval-sized, citable chunks."""

from __future__ import annotations

from fifty_rag.chunk.chunker import chunk_document
from fifty_rag.chunk.models import Chunk, ChunkConfig
from fifty_rag.chunk.recursive import recursive_split
from fifty_rag.chunk.structure import detect_markdown_segments, detect_segments

__all__ = [
    "Chunk",
    "ChunkConfig",
    "chunk_document",
    "detect_markdown_segments",
    "detect_segments",
    "recursive_split",
]
