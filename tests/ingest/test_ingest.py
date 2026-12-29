"""Loading files, folders, text and manifests."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from fifty_rag.errors import (
    EmptyDocumentError,
    ExtractionError,
    IngestionError,
    ManifestError,
)
from fifty_rag.ingest.ingest import find_documents, ingest_corpus, ingest_document, ingest_text
from fifty_rag.ingest.models import DocumentMetadata, IngestedDocument
from tests.ingest.conftest import row, write_manifest
from tests.ingest.synthetic import make_arabic_pdf, make_blank_pdf, make_docx, make_text_pdf


def _by_id(docs: list[IngestedDocument]) -> dict[str, IngestedDocument]:
    return {d.metadata.doc_id: d for d in docs}


def test_ingest_corpus_loads_every_manifest_row(
    corpus: Callable[[], tuple[Path, Path]],
) -> None:
    root, manifest_path = corpus()
    docs = ingest_corpus(root, manifest_path)
    # Count derived from the fixture manifest (3 rows), NOT a real-corpus magic number.
    assert len(docs) == 3
    assert set(_by_id(docs)) == {"leave-guide", "contracts-guide", "finance-guide"}


def test_ingest_corpus_attaches_metadata_from_manifest(
    corpus: Callable[[], tuple[Path, Path]],
) -> None:
    root, manifest_path = corpus()
    docs = _by_id(ingest_corpus(root, manifest_path))

    leave = docs["leave-guide"]
    assert leave.metadata.lang == "ar"
    assert leave.metadata.source == "email"
    assert leave.metadata.title == "Leave Guide"
    assert leave.metadata.version == "2"
    assert leave.metadata.file == "ar/leave-guide.ar.pdf"
    assert leave.ext == "pdf"

    contracts = docs["contracts-guide"]
    assert contracts.metadata.lang == "en"
    assert contracts.ext == "docx"


def test_arabic_document_text_is_correct(
    corpus: Callable[[], tuple[Path, Path]],
) -> None:
    root, manifest_path = corpus()
    leave = _by_id(ingest_corpus(root, manifest_path))["leave-guide"]
    assert leave.text  # non-empty
    assert "�" not in leave.text  # no mojibake
    for ch in "وثيقةعربيةرقمية":
        assert ch in leave.text


def test_docx_document_text_is_correct(
    corpus: Callable[[], tuple[Path, Path]],
) -> None:
    root, manifest_path = corpus()
    contracts = _by_id(ingest_corpus(root, manifest_path))["contracts-guide"]
    assert "Contracts and procurement" in contracts.text
    assert "<w:" not in contracts.text
    assert contracts.page_count == 1


def test_pdf_per_page_structure_preserved(
    corpus: Callable[[], tuple[Path, Path]],
) -> None:
    root, manifest_path = corpus()
    finance = _by_id(ingest_corpus(root, manifest_path))["finance-guide"]
    assert finance.page_count == 2
    assert [p.index for p in finance.pages] == [0, 1]
    assert "page one" in finance.pages[0].text
    assert "page two" in finance.pages[1].text
    # Whole-doc text contains both pages.
    assert "page one" in finance.text
    assert "page two" in finance.text


def test_ingest_document_normalizes_text(tmp_path: Path) -> None:
    p = make_text_pdf(tmp_path / "doc.en.pdf", ["Spaced    out     text body content here."])
    meta = DocumentMetadata(file="doc.en.pdf", doc_id="doc", lang="en")
    doc = ingest_document(p, meta)
    assert "  " not in doc.text  # whitespace collapsed


def test_empty_text_pdf_raises_empty_document_error(tmp_path: Path) -> None:
    """The single defensive fail-fast: conformant-marked file with no text."""
    p = make_blank_pdf(tmp_path / "scan.ar.pdf")
    meta = DocumentMetadata(file="scan.ar.pdf", doc_id="scan", lang="ar")
    with pytest.raises(EmptyDocumentError) as exc:
        ingest_document(p, meta)
    # The error names the file.
    assert "scan.ar.pdf" in str(exc.value)
    assert exc.value.context["file"] == "scan.ar.pdf"


def test_whitespace_only_docx_raises_empty_document_error(tmp_path: Path) -> None:
    p = make_docx(tmp_path / "blank.en.docx", "   \n\t  ")
    meta = DocumentMetadata(file="blank.en.docx", doc_id="blank", lang="en")
    with pytest.raises(EmptyDocumentError):
        ingest_document(p, meta)


def test_empty_doc_does_not_silently_return(tmp_path: Path) -> None:
    """Guard: ingestion must NOT emit a doc with empty text — it must raise."""
    p = make_blank_pdf(tmp_path / "scan.en.pdf")
    meta = DocumentMetadata(file="scan.en.pdf", doc_id="scan", lang="en")
    raised = False
    try:
        ingest_document(p, meta)
    except EmptyDocumentError:
        raised = True
    assert raised, "expected EmptyDocumentError, not a silent empty document"


def test_arabic_pdf_end_to_end(tmp_path: Path) -> None:
    p = make_arabic_pdf(tmp_path / "x.ar.pdf", ["نظام داخلي"])
    meta = DocumentMetadata(file="x.ar.pdf", doc_id="x", lang="ar", source="email")
    doc = ingest_document(p, meta)
    assert doc.metadata.lang == "ar"
    assert doc.page_count == 1
    assert "�" not in doc.text


def test_listed_file_that_does_not_exist(corpus_root: Path) -> None:
    manifest = write_manifest(corpus_root, [row("en/ghost.pdf", "ghost", "en")])
    with pytest.raises(ExtractionError):
        ingest_corpus(corpus_root, manifest)


@pytest.mark.parametrize("absolute", [False, True])
def test_manifest_cannot_reach_outside_its_folder(corpus_root: Path, absolute: bool) -> None:
    secret = make_text_pdf(corpus_root.parent / "secret.pdf", ["secret"])
    file = str(secret) if absolute else "../secret.pdf"
    manifest = write_manifest(corpus_root, [row(file, "x")])
    with pytest.raises(ManifestError, match="escapes the corpus root") as exc:
        ingest_corpus(corpus_root, manifest)
    assert exc.value.context["file"] == file


def test_ingest_text() -> None:
    doc = ingest_text("  some   text ", DocumentMetadata(doc_id="a"))
    assert (doc.text, doc.ext, doc.page_count) == ("some text", "txt", 1)
    with pytest.raises(EmptyDocumentError):
        ingest_text(" \n ", DocumentMetadata(doc_id="a"))


def test_find_documents_is_recursive_sorted_and_skips_hidden(tmp_path: Path) -> None:
    for name in ("b.md", "a.TXT", "sub/c.markdown", ".git/d.md", ".e.txt", "f.csv", "~$g.docx"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("x")
    found = [p.relative_to(tmp_path).as_posix() for p in find_documents(tmp_path)]
    assert found == ["a.TXT", "b.md", "sub/c.markdown"]
    with pytest.raises(IngestionError):
        find_documents(tmp_path / "b.md")
