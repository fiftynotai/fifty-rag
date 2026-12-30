"""Turn files, folders, plain text or a manifest into :class:`IngestedDocument` objects."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Literal

from fifty_rag.errors import EmptyDocumentError, IngestionError, ManifestError
from fifty_rag.ingest.extract import SUFFIXES, Loader, extract
from fifty_rag.ingest.formats import Extracted, html_to_markdown
from fifty_rag.ingest.manifest import load_corpus_manifest
from fifty_rag.ingest.models import DocumentMetadata, IngestedDocument, PageText
from fifty_rag.ingest.normalize import normalize_text
from fifty_rag.ingest.ocr import DEFAULT_OCR, OCR


def _assemble(raw: Extracted, meta: DocumentMetadata, ext: str) -> IngestedDocument:
    # Spaces in a PDF are guessed from positions on the page. Elsewhere, someone typed them.
    keep_layout = ext != "pdf"
    pages = tuple(
        PageText(index=i, text=normalize_text(t, keep_layout=keep_layout))
        for i, t in enumerate(raw.pages)
    )
    text = "\n".join(p.text for p in pages if p.text)
    if not text.strip():
        raise EmptyDocumentError(
            f"document {meta.file or meta.doc_id!r} has no extractable text",
            context={"file": meta.file, "doc_id": meta.doc_id},
        )
    if meta.title is None and raw.title:
        meta = meta.model_copy(update={"title": raw.title})
    return IngestedDocument(metadata=meta, ext=ext, text=text, pages=pages, markdown=raw.markdown)


def ingest_document(
    path: Path,
    meta: DocumentMetadata,
    *,
    ocr: OCR | None = DEFAULT_OCR,
    loaders: Mapping[str, Loader] | None = None,
) -> IngestedDocument:
    """Load one file. The file's own title is used when ``meta`` has none.

    Args:
        path: The file.
        meta: Its id and whatever else is known about it.
        ocr: Reads images and PDF pages without text. Tesseract by default, on your own
            machine. ``None`` turns it off.
        loaders: Your own readers by lowercase suffix, e.g. ``{".rtf": read_rtf}``.

    Raises:
        ExtractionError: If the file cannot be read or its type is unsupported.
        EmptyDocumentError: If the file holds no text.
    """
    ext = path.suffix.lower().lstrip(".")
    return _assemble(extract(path, ocr=ocr, loaders=loaders), meta, SUFFIXES.get(f".{ext}", ext))


def ingest_text(
    text: str, meta: DocumentMetadata, *, ext: Literal["txt", "md", "html"] = "txt"
) -> IngestedDocument:
    """Wrap text you already have. Use ``ext="md"`` or ``"html"`` to detect its headings.

    Raises:
        EmptyDocumentError: If ``text`` is blank.
    """
    title = None
    if ext == "html":
        text, title = html_to_markdown(text)
    return _assemble(Extracted([text], markdown=ext != "txt", title=title), meta, ext)


def find_documents(root: Path, *, extra_suffixes: Collection[str] = ()) -> list[Path]:
    """List the supported files under ``root``, recursively, in a stable order.

    ``extra_suffixes`` are lowercase, with their dot. Hidden files and folders are skipped,
    and so are Office's ``~$`` lock files.

    Raises:
        IngestionError: If ``root`` is not a folder.
    """
    if not root.is_dir():
        raise IngestionError(f"not a folder: {str(root)!r}", context={"path": str(root)})
    return sorted(
        path
        for path in root.rglob("*")
        if (path.suffix.lower() in SUFFIXES or path.suffix.lower() in extra_suffixes)
        and not any(part.startswith((".", "~$")) for part in path.relative_to(root).parts)
        and path.is_file()
    )


def ingest_corpus(
    root: Path,
    manifest_path: Path,
    *,
    ocr: OCR | None = DEFAULT_OCR,
    loaders: Mapping[str, Loader] | None = None,
) -> list[IngestedDocument]:
    """Load every document listed in a manifest, in manifest order.

    Each row's ``file`` is resolved against ``root`` and must stay inside it. ``ocr``
    and ``loaders`` are those of :func:`ingest_document`.

    Raises:
        ManifestError: If the manifest is invalid or a row points outside ``root``.
        ExtractionError: If a listed file cannot be read.
        EmptyDocumentError: If a listed file holds no text.
    """
    manifest = load_corpus_manifest(manifest_path)
    root_resolved = root.resolve()
    docs: list[IngestedDocument] = []
    for row in manifest.rows:
        path = root / row.file
        if not path.resolve().is_relative_to(root_resolved):
            raise ManifestError(
                "manifest file path escapes the corpus root",
                context={"file": row.file, "root": str(root_resolved)},
            )
        docs.append(ingest_document(path, row.to_metadata(), ocr=ocr, loaders=loaders))
    return docs


__all__ = ["find_documents", "ingest_corpus", "ingest_document", "ingest_text"]
