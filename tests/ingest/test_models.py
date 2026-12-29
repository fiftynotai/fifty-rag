"""Ingest models are frozen and reject unknown fields."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from fifty_rag.ingest.models import DocumentMetadata, IngestedDocument, PageText


def _doc() -> IngestedDocument:
    meta = DocumentMetadata(file="x.en.pdf", doc_id="x", lang="en")
    return IngestedDocument(
        metadata=meta,
        ext="pdf",
        text="page one\npage two",
        pages=(PageText(index=0, text="page one"), PageText(index=1, text="page two")),
    )


def test_pagetext_is_frozen() -> None:
    pt = PageText(index=0, text="body")
    with pytest.raises(ValidationError):
        pt.text = "mutated"  # type: ignore[misc]


def test_document_metadata_is_frozen() -> None:
    meta = DocumentMetadata(file="x.en.pdf", doc_id="x", lang="en")
    with pytest.raises(ValidationError):
        meta.doc_id = "mutated"  # type: ignore[misc]


def test_ingested_document_is_frozen() -> None:
    doc = _doc()
    with pytest.raises(ValidationError):
        doc.text = "mutated"  # type: ignore[misc]


def test_pagetext_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        PageText(index=0, text="body", unexpected="nope")  # type: ignore[call-arg]


def test_document_metadata_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        DocumentMetadata(  # type: ignore[call-arg]
            file="x.en.pdf", doc_id="x", lang="en", unexpected="nope"
        )


def test_ingested_document_forbids_extra_fields() -> None:
    meta = DocumentMetadata(file="x.en.pdf", doc_id="x", lang="en")
    with pytest.raises(ValidationError):
        IngestedDocument(  # type: ignore[call-arg]
            metadata=meta, ext="pdf", text="t", pages=(), unexpected="nope"
        )


def test_page_count_equals_len_pages() -> None:
    doc = _doc()
    assert doc.page_count == len(doc.pages) == 2


def test_page_count_zero_when_no_pages() -> None:
    meta = DocumentMetadata(file="x.en.pdf", doc_id="x", lang="en")
    doc = IngestedDocument(metadata=meta, ext="pdf", text="t", pages=())
    assert doc.page_count == 0


@pytest.mark.parametrize("key", ["doc_id", "lang", "pages", "", "$gt", "chroma:document"])
def test_custom_metadata_rejects_unusable_keys(key: str) -> None:
    with pytest.raises(ValidationError):
        DocumentMetadata(doc_id="x", extra={key: "v"})
