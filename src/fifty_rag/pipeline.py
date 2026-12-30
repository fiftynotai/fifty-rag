"""``RagPipeline``: files or text in, cited search results out."""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Final, Literal

from fifty_rag.answer import ANSWER_PROMPT, Answer, write_answer
from fifty_rag.chat import ChatModel
from fifty_rag.chunk.chunker import chunk_document
from fifty_rag.chunk.chunkers import SectionChunker
from fifty_rag.chunk.models import Chunk, ChunkConfig
from fifty_rag.chunk.protocol import Chunker, ChunkFunction
from fifty_rag.embed.protocol import Embedder
from fifty_rag.errors import EmptyDocumentError, ExtractionError, IngestionError
from fifty_rag.indexing import IndexResult, SkippedFile, index_chunks
from fifty_rag.ingest.extract import IMAGE_SUFFIXES, SUFFIXES, Loader
from fifty_rag.ingest.ingest import find_documents, ingest_document, ingest_text
from fifty_rag.ingest.models import DocumentMetadata, IngestedDocument, Scalar
from fifty_rag.ingest.ocr import DEFAULT_OCR, OCR
from fifty_rag.rerank.protocol import RerankClient
from fifty_rag.retrieve.models import RetrievalResult
from fifty_rag.retrieve.retriever import LangDetector, Retriever, SearchMode
from fifty_rag.store.filters import Where
from fifty_rag.store.protocol import VectorStore

# Raise it when the same file would now be stored differently, so it is indexed again.
_INDEX_FORMAT: Final[int] = 2
_OCR_SUFFIXES: Final[frozenset[str]] = IMAGE_SUFFIXES | {".pdf"}


class RagPipeline:
    """Index documents, search them and answer questions from them.

    Every method that does slow work has an ``a``-prefixed twin for async code, such as
    :meth:`asearch`. It runs in a thread, so the event loop stays free.

    Args:
        embedder: Turns text into vectors. Keep the same model for the life of a store.
        store: Where the vectors live.
        reranker: Optional second stage that reorders search hits.
        rerank_top_n: How many hits the reranker sees before trimming to ``k``.
        chunker: How documents are split: a built-in :class:`~fifty_rag.Chunker`, your own, or
            a function from a document to its parts. A :class:`~fifty_rag.ChunkConfig` only
            changes the sizes of the default, :class:`~fifty_rag.SectionChunker`.
        chunkers: Another chunker, or other sizes, for some file types:
            ``{".csv": RecordChunker(), ".md": ChunkConfig(target_chars=500)}``.
        lang_detector: Optional. Limits each search to the query's language; every document
            must then be indexed with a ``lang``.
        batch_size: Most texts per embedding request.
        chat: Writes the answers of :meth:`ask`.
        ocr: Reads PDF pages without text, and images. The default is
            :class:`~fifty_rag.TesseractOCR`, which works on your own machine. Pages are sent
            to an AI model only if you pass :class:`~fifty_rag.GeminiOCR` or
            :class:`~fifty_rag.OpenAICompatibleOCR`. ``None`` turns it off. Images inside a
            folder are read only if you pass an engine, since most are not documents.
        loaders: Your own readers for more file types, or instead of a built-in one:
            ``{".rtf": read_rtf}``, where ``read_rtf`` takes a path and returns Markdown.
    """

    def __init__(
        self,
        *,
        embedder: Embedder,
        store: VectorStore,
        reranker: RerankClient | None = None,
        rerank_top_n: int = 20,
        chunker: Chunker | ChunkFunction | ChunkConfig | None = None,
        chunkers: Mapping[str, Chunker | ChunkFunction | ChunkConfig] | None = None,
        lang_detector: LangDetector | None = None,
        batch_size: int = 100,
        chat: ChatModel | None = None,
        ocr: OCR | None = DEFAULT_OCR,
        loaders: Mapping[str, Loader] | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self._embedder = embedder
        self._store = store
        self._needs_lang = lang_detector is not None
        self._batch_size = batch_size
        self._chat = chat
        self._ocr = ocr
        self._loaders = {suffix.lower(): loader for suffix, loader in (loaders or {}).items()}
        if not all(suffix.startswith(".") for suffix in self._loaders):
            raise ValueError("loaders are keyed by suffix with its dot, e.g. '.rtf'")
        self._chunker = _as_chunker(chunker)
        self._chunkers = {s.lower(): _as_chunker(c) for s, c in (chunkers or {}).items()}
        if not all(suffix.startswith(".") for suffix in self._chunkers):
            raise ValueError("chunkers are keyed by suffix with its dot, e.g. '.csv'")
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
        remove_missing: bool = False,
        force: bool = False,
    ) -> IndexResult:
        """Index one file, or every supported file under a folder.

        A document's id is its path relative to the folder (or its file name), so indexing
        the folder again updates it. Files that have not changed since are not embedded again.

        Args:
            path: A file or a folder.
            prefix: Put before every document id. Use a different one per folder when two
                folders may hold files with the same name, or one replaces the other.
            lang: Language code to store on every document.
            source: Where the documents came from, for citations.
            metadata: Your own values to store on every document and filter on later.
            on_error: ``"skip"`` goes on past files that cannot be read and lists them in
                the result. ``"raise"`` stops at the first; earlier files may be stored.
            remove_missing: Also delete documents that came from a folder with this same
                ``prefix`` and whose file is no longer in this folder. Give each folder its
                own ``prefix`` before using it, or indexing one deletes the others.
            force: Index files again even if they have not changed.

        Raises:
            IngestionError: If a file cannot be read, ``path`` does not exist, or
                ``remove_missing`` is set and the folder has no supported files.
            EmbeddingError: If embedding or storing fails.
        """
        if on_error not in ("raise", "skip"):
            raise ValueError(f"on_error must be 'raise' or 'skip', got {on_error!r}")
        root = Path(path)
        is_folder = root.is_dir()
        if remove_missing and not is_folder:
            raise IngestionError(f"remove_missing needs a folder, got {str(root)!r}")
        if is_folder:
            with_images = self._ocr is not None and self._ocr is not DEFAULT_OCR
            extra = {*self._loaders, *(IMAGE_SUFFIXES if with_images else ())}
            found = find_documents(root, extra_suffixes=extra)
            files = [(file, file.relative_to(root).as_posix()) for file in found]
            if remove_missing and not files:
                # More likely a wrong path or an unmounted disk than a wish to delete all.
                raise IngestionError(f"{str(root)!r} has no supported files, nothing deleted")
        else:
            files = [(root, root.name)]
        origin: dict[str, Scalar] = {"indexed_prefix": prefix} if is_folder else {}
        skipped: list[SkippedFile] = []
        unchanged = 0

        def load() -> Iterable[tuple[DocumentMetadata, list[Chunk], dict[str, Scalar]]]:
            nonlocal unchanged
            for file, name in files:
                meta = DocumentMetadata(
                    doc_id=prefix + name,
                    file=name,
                    lang=lang,
                    source=source,
                    extra=dict(metadata or {}),
                )
                self._check_lang(meta)
                try:
                    fingerprint = self._fingerprint(file, meta, origin)
                    if not force and self._is_current(meta, fingerprint):
                        unchanged += 1
                        continue
                    document = ingest_document(file, meta, ocr=self._ocr, loaders=self._loaders)
                    chunks = self._chunk(document)
                except IngestionError as exc:
                    if on_error == "raise":
                        raise
                    skipped.append(SkippedFile(file=name, reason=str(exc)))
                else:
                    yield meta, chunks, {**origin, "fingerprint": fingerprint}

        result = self._index(load())
        deleted: list[str] = []
        if remove_missing:
            present = {prefix + name for _, name in files}
            firsts = self._store.get({"indexed_prefix": prefix, "index": 0})
            deleted = sorted({str(c.metadata["doc_id"]) for c in firsts} - present)
            for doc_id in deleted:
                self._store.delete(self._store.ids({"doc_id": doc_id, "indexed_prefix": prefix}))
        return result.model_copy(
            update={
                "skipped": tuple(skipped),
                "unchanged": unchanged,
                "deleted": tuple(deleted),
            }
        )

    def index_text(
        self,
        text: str,
        *,
        doc_id: str,
        format: Literal["txt", "md", "html"] = "txt",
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

        def load() -> Iterable[tuple[DocumentMetadata, list[Chunk], dict[str, Scalar]]]:
            for document in documents:
                self._check_lang(document.metadata)
                yield document.metadata, self._chunk(document), {}

        return self._index(load())

    def _index(
        self, documents: Iterable[tuple[DocumentMetadata, list[Chunk], dict[str, Scalar]]]
    ) -> IndexResult:
        total = IndexResult()
        pending: list[Chunk] = []
        markers: dict[tuple[str, str | None], dict[str, Scalar]] = {}

        def flush() -> None:
            nonlocal total
            done = index_chunks(
                pending,
                embedder=self._embedder,
                store=self._store,
                batch_size=self._batch_size,
                markers=markers,
            )
            total = IndexResult(
                documents=total.documents + done.documents,
                chunks=total.chunks + done.chunks,
                removed=total.removed + done.removed,
            )
            pending.clear()
            markers.clear()

        for meta, chunks, marker in documents:
            if "fingerprint" in marker:
                # The count shows later whether all of the document's chunks were stored.
                marker = {**marker, "fingerprint": f"{marker['fingerprint']}:{len(chunks)}"}
            markers[(meta.doc_id, meta.lang)] = marker
            pending.extend(chunks)
            if len(pending) >= self._batch_size:
                flush()
        flush()
        return total

    def _chunker_for(self, file: str | None, ext: str) -> Chunker | ChunkFunction:
        suffix = Path(file or "").suffix.lower()
        return self._chunkers.get(suffix) or self._chunkers.get(f".{ext}") or self._chunker

    def _chunk(self, document: IngestedDocument) -> list[Chunk]:
        meta = document.metadata
        chunks = chunk_document(document, self._chunker_for(meta.file, document.ext))
        if not chunks:  # storing nothing would silently leave an older version in place
            raise EmptyDocumentError(
                f"the chunker made no chunks from {meta.file or meta.doc_id!r}",
                context={"file": meta.file, "doc_id": meta.doc_id},
            )
        return chunks

    def _check_lang(self, meta: DocumentMetadata) -> None:
        if self._needs_lang and meta.lang is None:
            raise ValueError(
                f"document {meta.doc_id!r} needs a lang: this pipeline has a lang_detector"
            )

    def _fingerprint(self, file: Path, meta: DocumentMetadata, origin: Mapping[str, Scalar]) -> str:
        """Identify everything that decides what is stored for a file."""
        suffix = file.suffix.lower()
        chunker = self._chunker_for(file.name, SUFFIXES.get(suffix, suffix.lstrip(".")))
        parts = [
            _INDEX_FORMAT,
            _digest(file),
            meta.model_dump_json(),
            sorted(origin.items()),
            _describe(chunker),
            _describe(self._embedder),
            self._describe_ocr() if suffix in _OCR_SUFFIXES else None,
        ]
        return hashlib.sha256(repr(parts).encode()).hexdigest()

    def _describe_ocr(self) -> str:
        if self._ocr is DEFAULT_OCR and not DEFAULT_OCR.available:
            return "missing"  # so that installing it reads the scans that were left out
        return _describe(self._ocr)

    def _is_current(self, meta: DocumentMetadata, fingerprint: str) -> bool:
        """Whether the store holds this exact version of a document, complete."""
        where: dict[str, Scalar] = {"doc_id": meta.doc_id, "lang": meta.lang or ""}
        stored = self._store.get(where, limit=1)
        marker = str(stored[0].metadata.get("fingerprint", "")) if stored else ""
        known, _, count = marker.partition(":")
        if known != fingerprint:
            return False
        ids = self._store.ids(where)
        return len(ids) == int(count) == len(self._store.ids({**where, "fingerprint": marker}))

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
        mode: SearchMode = "hybrid",
        context: int = 0,
    ) -> RetrievalResult:
        """Return the ``k`` best chunks. See :meth:`Retriever.retrieve` for the arguments."""
        return self._retriever.retrieve(
            query, k=k, lang=lang, where=where, threshold=threshold, mode=mode, context=context
        )

    def ask(
        self,
        question: str,
        *,
        k: int = 5,
        lang: str | None = None,
        where: Where | None = None,
        threshold: float | None = None,
        mode: SearchMode = "hybrid",
        context: int = 1,
        system_prompt: str = ANSWER_PROMPT,
    ) -> Answer:
        """Search, then have the chat model answer from what was found, with citations.

        Takes the arguments of :meth:`search`. ``system_prompt`` replaces the instructions
        to the model; keep asking for ``[1]``-style citations, or ``sources`` stays empty.

        Raises:
            ValueError: If the pipeline has no ``chat`` model.
            ChatError: If the chat model fails.
        """
        if self._chat is None:
            raise ValueError("ask() needs a chat model: RagPipeline(..., chat=...)")
        found = self.search(
            question, k=k, lang=lang, where=where, threshold=threshold, mode=mode, context=context
        )
        return write_answer(question, found.chunks, self._chat, system_prompt=system_prompt)

    async def aindex(self, path: str | Path, **options: Any) -> IndexResult:
        """Async :meth:`index`."""
        return await asyncio.to_thread(self.index, path, **options)

    async def aindex_text(self, text: str, **options: Any) -> IndexResult:
        """Async :meth:`index_text`."""
        return await asyncio.to_thread(self.index_text, text, **options)

    async def asearch(self, query: str, **options: Any) -> RetrievalResult:
        """Async :meth:`search`."""
        return await asyncio.to_thread(self.search, query, **options)

    async def aask(self, question: str, **options: Any) -> Answer:
        """Async :meth:`ask`."""
        return await asyncio.to_thread(self.ask, question, **options)

    async def adelete(self, doc_id: str, *, lang: str | None = None) -> int:
        """Async :meth:`delete`."""
        return await asyncio.to_thread(self.delete, doc_id, lang=lang)

    def count(self) -> int:
        """Return how many chunks are stored."""
        return self._store.count()


def _digest(path: Path) -> str:
    try:
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()
    except OSError as exc:
        raise ExtractionError(
            f"cannot read {path.name!r}: {type(exc).__name__}", context={"file": path.name}
        ) from exc


def _as_chunker(chunker: Chunker | ChunkFunction | ChunkConfig | None) -> Chunker | ChunkFunction:
    if chunker is None or isinstance(chunker, ChunkConfig):
        return SectionChunker(chunker)
    return chunker


def _describe(part: object) -> str:
    """Name a part and its settings, without the memory addresses, which change on every run."""
    return re.sub(r" at 0x[0-9a-fA-F]+", "", repr(part))


__all__ = ["RagPipeline"]
