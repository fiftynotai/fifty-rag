"""Turn files, folders, plain text or a manifest into :class:`IngestedDocument` objects."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fifty_rag.errors import EmptyDocumentError, IngestionError, ManifestError
from fifty_rag.ingest.extract import SUFFIXES, extract_pages, format_of
from fifty_rag.ingest.manifest import load_corpus_manifest
from fifty_rag.ingest.models import DocumentMetadata, Ext, IngestedDocument, PageText
from fifty_rag.ingest.normalize import normalize_text


def _assemble(raw_pages: list[PageText], meta: DocumentMetadata, ext: Ext) -> IngestedDocument:
    pages = tuple(PageText(index=p.index, text=normalize_text(p.text)) for p in raw_pages)
    text = "\n".join(p.text for p in pages if p.text).strip()
    if not text:
        raise EmptyDocumentError(
            f"document {meta.file or meta.doc_id!r} has no extractable text",
            context={"file": meta.file, "doc_id": meta.doc_id},
        )
    return IngestedDocument(metadata=meta, ext=ext, text=text, pages=pages)


def ingest_document(path: Path, meta: DocumentMetadata) -> IngestedDocument:
    """Load one file.

    Raises:
        ExtractionError: If the file cannot be read or its type is unsupported.
        EmptyDocumentError: If the file holds no text.
    """
    return _assemble(extract_pages(path), meta, format_of(path))


def ingest_text(
    text: str, meta: DocumentMetadata, *, ext: Literal["txt", "md"] = "txt"
) -> IngestedDocument:
    """Wrap text you already have. Use ``ext="md"`` to detect Markdown headings.

    Raises:
        EmptyDocumentError: If ``text`` is blank.
    """
    return _assemble([PageText(index=0, text=text)], meta, ext)


def find_documents(root: Path) -> list[Path]:
    """List the supported files under ``root``, recursively, in a stable order.

    Hidden files and folders are skipped, and so are Word's ``~$`` lock files.

    Raises:
        IngestionError: If ``root`` is not a folder.
    """
    if not root.is_dir():
        raise IngestionError(f"not a folder: {str(root)!r}", context={"path": str(root)})
    return sorted(
        path
        for path in root.rglob("*")
        if path.suffix.lower() in SUFFIXES
        and not any(part.startswith((".", "~$")) for part in path.relative_to(root).parts)
        and path.is_file()
    )


def ingest_corpus(root: Path, manifest_path: Path) -> list[IngestedDocument]:
    """Load every document listed in a manifest, in manifest order.

    Each row's ``file`` is resolved against ``root`` and must stay inside it.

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
        docs.append(ingest_document(path, row.to_metadata()))
    return docs


__all__ = ["find_documents", "ingest_corpus", "ingest_document", "ingest_text"]
