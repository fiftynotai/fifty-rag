"""``RagPipeline``: files or text in, cited search results out."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Literal

from fifty_rag.chunk.chunker import chunk_document
from fifty_rag.chunk.models import Chunk, ChunkConfig
from fifty_rag.embed.protocol import Embedder
from fifty_rag.errors import IngestionError
from fifty_rag.indexing import IndexResult, SkippedFile, index_chunks
from fifty_rag.ingest.ingest import find_documents, ingest_document, ingest_text
from fifty_rag.ingest.models import DocumentMetadata, IngestedDocument, Scalar
from fifty_rag.rerank.protocol import RerankClient
from fifty_rag.retrieve.models import RetrievalResult
from fifty_rag.retrieve.retriever import LangDetector, Retriever
from fifty_rag.store.filters import Where
from fifty_rag.store.protocol import VectorStore


class RagPipeline:
    """Index documents and search them.

    Args:
        embedder: Turns text into vectors. Keep the same model for the life of a store.
        store: Where the vectors live.
        reranker: Optional second stage that reorders search hits.
        rerank_top_n: How many hits the reranker sees before trimming to ``k``.
        chunk_config: Chunk sizes.
        lang_detector: Optional. Limits each search to the query's language; every document
            must then be indexed with a ``lang``.
        batch_size: Most texts per embedding request.
    """

    def __init__(
        self,
        *,
        embedder: Embedder,
        store: VectorStore,
        reranker: RerankClient | None = None,
        rerank_top_n: int = 20,
        chunk_config: ChunkConfig | None = None,
        lang_detector: LangDetector | None = None,
        batch_size: int = 100,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self._embedder = embedder
        self._store = store
        self._chunk_config = chunk_config
        self._needs_lang = lang_detector is not None
        self._batch_size = batch_size
        self._retriever = Retriever(
            store=store,
            embedder=embedder,
            reranker=reranker,
            rerank_top_n=rerank_top_n,
            lang_detector=lang_detector,
        )

    def index(
        self,
        path: str | Path,
        *,
        prefix: str = "",
        lang: str | None = None,
        source: str | None = None,
        metadata: Mapping[str, Scalar] | None = None,
        on_error: Literal["raise", "skip"] = "raise",
    ) -> IndexResult:
        """Index one file, or every PDF, DOCX, TXT and Markdown file under a folder.

        A document's id is its path relative to the folder (or its file name), so indexing
        the folder again updates it. Files deleted from the folder stay in the store until
        you call :meth:`delete`.

        Args:
            path: A file or a folder.
            prefix: Put before every document id. Use a different one per folder when two
                folders may hold files with the same name, or one replaces the other.
            lang: Language code to store on every document.
            source: Where the documents came from, for citations.
            metadata: Your own values to store on every document and filter on later.
            on_error: ``"skip"`` goes on past files that cannot be read and lists them in
                the result. ``"raise"`` stops at the first; earlier files may be stored.

        Raises:
            IngestionError: If a file cannot be read, or ``path`` does not exist.
            EmbeddingError: If embedding or storing fails.
        """
        if on_error not in ("raise", "skip"):
            raise ValueError(f"on_error must be 'raise' or 'skip', got {on_error!r}")
        root = Path(path)
        if root.is_dir():
            files = [(file, file.relative_to(root).as_posix()) for file in find_documents(root)]
        else:
            files = [(root, root.name)]
        skipped: list[SkippedFile] = []

        def load() -> Iterable[IngestedDocument]:
            for file, name in files:
                meta = DocumentMetadata(
                    doc_id=prefix + name,
                    file=name,
                    lang=lang,
                    source=source,
                    extra=dict(metadata or {}),
                )
                try:
                    document = ingest_document(file, meta)
                except IngestionError as exc:
                    if on_error == "raise":
                        raise
                    skipped.append(SkippedFile(file=name, reason=str(exc)))
                else:
                    yield document

        result = self.index_documents(load())
        return result.model_copy(update={"skipped": tuple(skipped)})

    def index_text(
        self,
        text: str,
        *,
        doc_id: str,
        format: Literal["txt", "md"] = "txt",
        lang: str | None = None,
        source: str | None = None,
        title: str | None = None,
        metadata: Mapping[str, Scalar] | None = None,
    ) -> IndexResult:
        """Index text you already have, replacing any document with the same id.

        Raises:
            EmptyDocumentError: If ``text`` is blank.
            EmbeddingError: If embedding or storing fails.
        """
        meta = DocumentMetadata(
            doc_id=doc_id, lang=lang, source=source, title=title, extra=dict(metadata or {})
        )
        return self.index_documents([ingest_text(text, meta, ext=format)])

    def index_documents(self, documents: Iterable[IngestedDocument]) -> IndexResult:
        """Index loaded documents, e.g. from :func:`~fifty_rag.ingest.ingest_corpus`.

        Documents are stored in groups as they are read, so a large collection does not
        have to fit in memory.

        Raises:
            ValueError: If the pipeline has a ``lang_detector`` and a document has no
                ``lang``: searches would never find it.
            EmbeddingError: If embedding or storing fails.
        """
        total = IndexResult()
        pending: list[Chunk] = []

        def flush() -> None:
            nonlocal total
            done = index_chunks(
                pending, embedder=self._embedder, store=self._store, batch_size=self._batch_size
            )
            total = IndexResult(
                documents=total.documents + done.documents,
                chunks=total.chunks + done.chunks,
                removed=total.removed + done.removed,
            )
            pending.clear()

        for document in documents:
            if self._needs_lang and document.metadata.lang is None:
                raise ValueError(
                    f"document {document.metadata.doc_id!r} needs a lang: "
                    "this pipeline has a lang_detector"
                )
            pending.extend(chunk_document(document, self._chunk_config))
            if len(pending) >= self._batch_size:
                flush()
        flush()
        return total

    def delete(self, doc_id: str, *, lang: str | None = None) -> int:
        """Delete a document (only its ``lang`` version, if given). Return chunks removed."""
        where: dict[str, Scalar] = {"doc_id": doc_id}
        if lang is not None:
            where["lang"] = lang
        ids = self._store.ids(where)
        self._store.delete(ids)
        return len(ids)

    def search(
        self,
        query: str,
        *,
        k: int = 5,
        lang: str | None = None,
        where: Where | None = None,
        threshold: float | None = None,
    ) -> RetrievalResult:
        """Return the ``k`` best chunks. See :meth:`Retriever.retrieve` for the arguments."""
        return self._retriever.retrieve(query, k=k, lang=lang, where=where, threshold=threshold)

    def count(self) -> int:
        """Return how many chunks are stored."""
        return self._store.count()


__all__ = ["RagPipeline"]
