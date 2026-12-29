"""Load files, folders, text and manifests into normalized documents."""

from __future__ import annotations

from fifty_rag.ingest.extract import extract_docx_text, extract_pages, extract_pdf_pages
from fifty_rag.ingest.ingest import (
    find_documents,
    ingest_corpus,
    ingest_document,
    ingest_text,
)
from fifty_rag.ingest.manifest import CorpusManifest, ManifestRow, load_corpus_manifest
from fifty_rag.ingest.models import DocumentMetadata, IngestedDocument, PageText, Scalar
from fifty_rag.ingest.normalize import normalize_text

__all__ = [
    "CorpusManifest",
    "DocumentMetadata",
    "IngestedDocument",
    "ManifestRow",
    "PageText",
    "Scalar",
    "extract_docx_text",
    "extract_pages",
    "extract_pdf_pages",
    "find_documents",
    "ingest_corpus",
    "ingest_document",
    "ingest_text",
    "load_corpus_manifest",
    "normalize_text",
]
