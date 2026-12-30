"""fifty-rag: a plug-and-play RAG pipeline.

Start with :class:`RagPipeline`. The parts it is made of (loading, chunking, embedding,
storage, search, reranking) are importable from their subpackages.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from fifty_rag.answer import Answer, Source
from fifty_rag.chat import ApiChat, ChatModel
from fifty_rag.chunk import (
    Chunk,
    ChunkConfig,
    Chunker,
    FixedSizeChunker,
    PageChunker,
    Piece,
    RecordChunker,
    SectionChunker,
    SemanticChunker,
    SmallToBigChunker,
    chunk_document,
)
from fifty_rag.embed import (
    ApiEmbedder,
    Embedder,
    FakeEmbedder,
)
from fifty_rag.errors import (
    ChatError,
    EmbeddingBackendError,
    EmbeddingError,
    EmptyDocumentError,
    EvaluationError,
    ExtractionError,
    IngestionError,
    ManifestError,
    RagError,
    RerankError,
    VectorStoreError,
)
from fifty_rag.evaluate import EvalCase, EvalReport, evaluate, load_eval_cases
from fifty_rag.indexing import IndexResult, SkippedFile, index_chunks
from fifty_rag.ingest import (
    DocumentMetadata,
    IngestedDocument,
    ingest_corpus,
    ingest_document,
    ingest_text,
)
from fifty_rag.ingest.ocr import ApiOCR, TesseractOCR
from fifty_rag.pipeline import RagPipeline
from fifty_rag.rerank import (
    ApiReranker,
    ChatReranker,
    FakeReranker,
    RerankClient,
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
    PostgresStore,
    QdrantStore,
    VectorStore,
    inspect_chroma_store,
)

try:
    __version__ = version("fifty-rag")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0.0.0"

__all__ = [
    "Answer",
    "ApiChat",
    "ApiEmbedder",
    "ApiOCR",
    "ApiReranker",
    "ChatError",
    "ChatModel",
    "ChatReranker",
    "ChromaStore",
    "Chunk",
    "ChunkConfig",
    "Chunker",
    "Citation",
    "DocumentMetadata",
    "Embedder",
    "EmbeddingBackendError",
    "EmbeddingError",
    "EmptyDocumentError",
    "EvalCase",
    "EvalReport",
    "EvaluationError",
    "ExtractionError",
    "FakeEmbedder",
    "FakeReranker",
    "FixedSizeChunker",
    "InMemoryStore",
    "IndexResult",
    "IngestedDocument",
    "IngestionError",
    "ManifestError",
    "PageChunker",
    "Piece",
    "PostgresStore",
    "QdrantStore",
    "RagError",
    "RagPipeline",
    "RecordChunker",
    "RerankClient",
    "RerankError",
    "RetrievalResult",
    "RetrievedChunk",
    "Retriever",
    "SectionChunker",
    "SemanticChunker",
    "SkippedFile",
    "SmallToBigChunker",
    "Source",
    "TesseractOCR",
    "VectorStore",
    "VectorStoreError",
    "__version__",
    "chunk_document",
    "detect_lang",
    "evaluate",
    "index_chunks",
    "ingest_corpus",
    "ingest_document",
    "ingest_text",
    "inspect_chroma_store",
    "load_eval_cases",
]
