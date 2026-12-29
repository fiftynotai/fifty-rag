"""fifty-rag: a plug-and-play RAG pipeline.

Start with :class:`RagPipeline`. The parts it is made of (loading, chunking, embedding,
storage, search, reranking) are importable from their subpackages.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from fifty_rag.chunk import Chunk, ChunkConfig, chunk_document
from fifty_rag.embed import (
    Embedder,
    EmbedderConfig,
    FakeEmbedder,
    GeminiEmbedder,
    OpenAICompatibleEmbedder,
    build_embedder,
)
from fifty_rag.errors import (
    EmbeddingBackendError,
    EmbeddingError,
    EmptyDocumentError,
    ExtractionError,
    IngestionError,
    ManifestError,
    RagError,
    RerankError,
    VectorStoreError,
)
from fifty_rag.indexing import IndexResult, SkippedFile, index_chunks
from fifty_rag.ingest import (
    DocumentMetadata,
    IngestedDocument,
    ingest_corpus,
    ingest_document,
    ingest_text,
)
from fifty_rag.pipeline import RagPipeline
from fifty_rag.rerank import (
    FakeReranker,
    OpenAICompatibleReranker,
    RerankClient,
    RerankerConfig,
    build_reranker,
)
from fifty_rag.retrieve import (
    Citation,
    RetrievalResult,
    RetrievedChunk,
    Retriever,
    detect_lang,
)
from fifty_rag.store import (
    ChromaStore,
    InMemoryStore,
    VectorStore,
    inspect_chroma_store,
)

try:
    __version__ = version("fifty-rag")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0.0.0"

__all__ = [
    "ChromaStore",
    "Chunk",
    "ChunkConfig",
    "Citation",
    "DocumentMetadata",
    "Embedder",
    "EmbedderConfig",
    "EmbeddingBackendError",
    "EmbeddingError",
    "EmptyDocumentError",
    "ExtractionError",
    "FakeEmbedder",
    "FakeReranker",
    "GeminiEmbedder",
    "InMemoryStore",
    "IndexResult",
    "IngestedDocument",
    "IngestionError",
    "ManifestError",
    "OpenAICompatibleEmbedder",
    "OpenAICompatibleReranker",
    "RagError",
    "RagPipeline",
    "RerankClient",
    "RerankError",
    "RerankerConfig",
    "RetrievalResult",
    "RetrievedChunk",
    "Retriever",
    "SkippedFile",
    "VectorStore",
    "VectorStoreError",
    "__version__",
    "build_embedder",
    "build_reranker",
    "chunk_document",
    "detect_lang",
    "index_chunks",
    "ingest_corpus",
    "ingest_document",
    "ingest_text",
    "inspect_chroma_store",
]
