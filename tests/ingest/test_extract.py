"""Text extraction from each format."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from fifty_rag.errors import ExtractionError
from fifty_rag.ingest.extract import (
    extract_docx_text,
    extract_pages,
    extract_pdf_pages,
    extract_plain_text,
)
from fifty_rag.ingest.models import PageText
from tests.ingest.synthetic import (
    make_arabic_pdf,
    make_blank_pdf,
    make_docx,
    make_text_pdf,
)


def test_extract_pdf_pages_returns_one_string_per_page(tmp_path: Path) -> None:
    p = make_text_pdf(tmp_path / "doc.en.pdf", ["First page text.", "Second page text."])
    pages = extract_pdf_pages(p)
    assert len(pages) == 2
    assert "First page" in pages[0]
    assert "Second page" in pages[1]


def test_extract_pdf_pages_reads_all_pages_not_just_sample(tmp_path: Path) -> None:
    bodies = [f"Page number {i} unique body content here." for i in range(9)]
    p = make_text_pdf(tmp_path / "long.en.pdf", bodies)
    pages = extract_pdf_pages(p)
    assert len(pages) == 9
    assert "Page number 8" in pages[8]


def test_extract_pages_pdf_yields_indexed_pagetext(tmp_path: Path) -> None:
    p = make_text_pdf(tmp_path / "doc.en.pdf", ["Alpha body text.", "Beta body text."])
    pages = extract_pages(p)
    assert [pt.index for pt in pages] == [0, 1]
    assert all(isinstance(pt, PageText) for pt in pages)
    assert "Alpha" in pages[0].text


def test_extract_docx_text_strips_tags(tmp_path: Path) -> None:
    p = make_docx(tmp_path / "doc.en.docx", "Contracts and procurement guide body content.")
    text = extract_docx_text(p)
    assert "Contracts and procurement" in text
    assert "<w:" not in text  # tags stripped


def test_extract_pages_docx_is_single_page_index_zero(tmp_path: Path) -> None:
    p = make_docx(tmp_path / "doc.en.docx", "Single page DOCX body.")
    pages = extract_pages(p)
    assert len(pages) == 1
    assert pages[0].index == 0
    assert "Single page DOCX body" in pages[0].text


def test_blank_pdf_yields_empty_page_text(tmp_path: Path) -> None:
    """A no-text-layer PDF extracts (no error here) to empty/whitespace text."""
    p = make_blank_pdf(tmp_path / "scan.ar.pdf")
    pages = extract_pdf_pages(p)
    assert "".join(pages).strip() == ""


def test_arabic_pdf_codepoints_survive_extraction(tmp_path: Path) -> None:
    """Arabic round-trips through the PDF text layer with no mojibake."""
    p = make_arabic_pdf(tmp_path / "leave.ar.pdf", ["وثيقة عربية"])
    pages = extract_pdf_pages(p)
    joined = "".join(pages)
    assert "�" not in joined  # no replacement character
    for ch in "وثيقةعربية":
        assert ch in joined


def test_unsupported_format_raises(tmp_path: Path) -> None:
    p = tmp_path / "note.csv"
    p.write_text("plain text", encoding="utf-8")
    with pytest.raises(ExtractionError):
        extract_pages(p)


def test_corrupt_pdf_raises_extraction_error(tmp_path: Path) -> None:
    p = tmp_path / "broken.en.pdf"
    p.write_bytes(b"not a real pdf at all")
    with pytest.raises(ExtractionError):
        extract_pdf_pages(p)


def test_corrupt_docx_raises_extraction_error(tmp_path: Path) -> None:
    p = tmp_path / "broken.en.docx"
    p.write_bytes(b"not a real zip archive")
    with pytest.raises(ExtractionError):
        extract_docx_text(p)


def _docx(path: Path, body: str) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", f"<w:document><w:body>{body}</w:body></w:document>")
    return path


def test_docx_keeps_paragraphs_words_and_symbols(tmp_path: Path) -> None:
    body = (
        "<w:p><w:r><w:t>Article 1</w:t></w:r></w:p>"
        '<w:p><w:pPr><w:tabs><w:tab w:val="left"/></w:tabs></w:pPr>'
        "<w:r><w:t>Sp</w:t></w:r><w:r><w:t>lit</w:t></w:r>"
        "<w:r><w:tab/><w:t>R&amp;D &lt;b&gt;</w:t><w:br/><w:t>next</w:t></w:r></w:p>"
    )
    text = extract_docx_text(_docx(tmp_path / "a.docx", body))
    assert [line.strip() for line in text.splitlines()] == ["Article 1", "Split R&D <b>", "next"]


def test_docx_leaves_out_field_codes_and_deleted_text(tmp_path: Path) -> None:
    body = (
        "<w:p><w:r><w:instrText>TOC 1-3</w:instrText><w:t>seen</w:t></w:r>"
        "<w:del><w:r><w:delText>gone</w:delText></w:r></w:del></w:p>"
    )
    assert extract_docx_text(_docx(tmp_path / "a.docx", body)).strip() == "seen"


def test_plain_text(tmp_path: Path) -> None:
    good = tmp_path / "a.md"
    good.write_bytes("\ufeff# عنوان".encode())
    assert extract_plain_text(good) == "# عنوان"
    bad = tmp_path / "b.txt"
    bad.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ExtractionError):
        extract_plain_text(bad)
