"""``chunk_document`` end to end."""

from __future__ import annotations

from fifty_rag.chunk.chunker import chunk_document
from fifty_rag.chunk.models import ChunkConfig
from fifty_rag.ingest import DocumentMetadata, ingest_text
from tests.chunk.synthetic import make_document


def test_structured_en_doc_one_chunk_per_article_no_fallback() -> None:
    page = (
        "Article 1\nThe employee shall comply with the internal regulations.\n\n"
        "Article 2\nAnnual leave is granted in accordance with the schedule.\n\n"
        "Article 3\nViolations are subject to the penalties listed in the appendix."
    )
    doc = make_document([page], doc_id="hr-guide", lang="en")
    chunks = chunk_document(doc)

    assert len(chunks) == 3
    assert [c.heading_path for c in chunks] == [("Article 1",), ("Article 2",), ("Article 3",)]
    assert all(c.pages == (0,) for c in chunks)
    assert all(c.doc_id == "hr-guide" and c.lang == "en" for c in chunks)
    assert [c.index for c in chunks] == [0, 1, 2]
    assert "comply with the internal regulations" in chunks[0].text


def test_structured_ar_doc_markers_western_and_arabic_indic_digits() -> None:
    page = (
        "المادة 1\nيلتزم الموظف بالنظام الداخلي للجهة.\n\n"
        "المادة ٢\nتمنح الإجازة السنوية وفقاً للجدول المعتمد.\n\n"
        "المادة (3)\nتخضع المخالفات للعقوبات المنصوص عليها."
    )
    doc = make_document([page], doc_id="leave-guide", lang="ar")
    chunks = chunk_document(doc)

    assert len(chunks) == 3
    assert chunks[0].heading_path == ("المادة 1",)
    assert chunks[1].heading_path == ("المادة ٢",)
    assert chunks[2].heading_path == ("المادة 3",)  # bracketed form normalized
    # Arabic survives byte-for-byte (no reshaping/reorder, no mojibake).
    assert "�" not in chunks[0].text
    for ch in set("يلتزمالموظفبالنظامالداخلي"):
        assert ch in chunks[0].text


def test_no_fallback_when_structure_present() -> None:
    """Lock the 'minimize fallback' intent: small structured sections never split.

    Each detected section is well under max_chars, so output count must equal the
    number of detected sections — one chunk per section, none from the fallback.
    """
    sections = [f"Article {i}\nShort article body number {i}." for i in range(1, 11)]
    page = "\n\n".join(sections)
    doc = make_document([page], lang="en")
    chunks = chunk_document(doc)
    assert len(chunks) == 10
    assert [c.heading_path for c in chunks] == [(f"Article {i}",) for i in range(1, 11)]


def test_oversized_section_falls_back_with_overlap_and_inherited_heading() -> None:
    big_body = ". ".join(f"Clause sentence number {i} with content" for i in range(120))
    page = f"Article 5\n{big_body}"
    doc = make_document([page], lang="en")
    cfg = ChunkConfig(target_chars=300, max_chars=400, overlap_chars=50)
    chunks = chunk_document(doc, cfg)

    assert len(chunks) > 1  # the section was split
    # Every piece inherits the same heading + page.
    assert all(c.heading_path == ("Article 5",) for c in chunks)
    assert all(c.pages == (0,) for c in chunks)
    assert all(len(c.text) <= 400 for c in chunks)
    # Overlap present between consecutive fallback pieces.
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        tail = set(prev.text.split()[-6:])
        head = set(nxt.text.split()[:6])
        assert tail & head


def test_markerless_page_takes_fallback_with_empty_heading() -> None:
    body = " ".join(f"tablecell{i}" for i in range(400))  # no detectable markers
    doc = make_document([body], lang="en")
    cfg = ChunkConfig(target_chars=300, max_chars=400, overlap_chars=40)
    chunks = chunk_document(doc, cfg)

    assert len(chunks) > 1
    assert all(c.heading_path == () for c in chunks)  # never fabricated
    assert all(c.pages == (0,) for c in chunks)


def test_page_provenance_three_pages() -> None:
    doc = make_document(
        [
            "Article 1\nPage zero article body.",
            "Article 2\nPage one article body.",
            "Article 3\nPage two article body.",
        ],
        lang="en",
    )
    chunks = chunk_document(doc)
    by_page = {c.pages[0]: c for c in chunks}
    assert set(by_page) == {0, 1, 2}
    assert "Page zero" in by_page[0].text
    assert "Page two" in by_page[2].text


def test_docx_single_page_all_chunks_page_zero() -> None:
    page = "Article 1\nFirst.\n\nArticle 2\nSecond."
    doc = make_document([page], ext="docx")
    chunks = chunk_document(doc)
    assert all(c.pages == (0,) for c in chunks)


def test_ordinal_is_contiguous_across_pages() -> None:
    doc = make_document(
        [
            "Article 1\nBody.\n\nArticle 2\nBody.",
            "Article 3\nBody.\n\nArticle 4\nBody.",
        ],
        lang="en",
    )
    chunks = chunk_document(doc)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_size_fn_seam_is_injectable() -> None:
    """Swapping size_fn changes the splitting decision — proving the seam works.

    A word-counting size_fn with a tiny budget forces the fallback to split a
    section that the default char size_fn would keep whole.
    """
    page = "Article 1\n" + " ".join(f"word{i}" for i in range(60))
    doc = make_document([page], lang="en")

    # Default (char) sizing: ~470 chars < 1400 default max -> single chunk.
    default_chunks = chunk_document(doc)
    assert len(default_chunks) == 1

    # Word-count sizing with a small budget -> must split into multiple chunks.
    word_cfg = ChunkConfig(
        target_chars=10, max_chars=15, overlap_chars=2, size_fn=lambda s: len(s.split())
    )
    word_chunks = chunk_document(doc, word_cfg)
    assert len(word_chunks) > 1
    assert all(len(c.text.split()) <= 15 for c in word_chunks)
    assert all(c.heading_path == ("Article 1",) for c in word_chunks)


def test_never_emits_empty_chunks() -> None:
    page = "Article 1\n\n\nBody after blank lines.\n\n\nArticle 2\nMore."
    doc = make_document([page], lang="en")
    chunks = chunk_document(doc)
    assert all(c.text.strip() for c in chunks)


def test_whitespace_only_page_contributes_no_chunks() -> None:
    """A blank page yields no chunks, no error."""
    doc = make_document(["Article 1\nReal body.", "   "], lang="en", normalize=False)
    chunks = chunk_document(doc)
    assert all(c.pages == (0,) for c in chunks)
    assert len(chunks) >= 1


def test_single_short_doc_one_chunk() -> None:
    doc = make_document(["A short guide with no markers at all."], lang="en")
    chunks = chunk_document(doc)
    assert len(chunks) == 1
    assert chunks[0].heading_path == ()
    assert chunks[0].index == 0


def test_default_config_used_when_none_passed() -> None:
    doc = make_document(["Article 1\nBody text here."], lang="en")
    assert chunk_document(doc, None) == chunk_document(doc)


def test_markdown_uses_its_headings_and_carries_metadata() -> None:
    meta = DocumentMetadata(doc_id="d", title="T", source="s", extra={"team": "x"})
    doc = ingest_text("# A\n\n1. first item\n2. second item\n", meta, ext="md")
    (chunk,) = chunk_document(doc)
    assert chunk.heading_path == ("A",)
    assert (chunk.title, chunk.source, chunk.metadata) == ("T", "s", {"team": "x"})
