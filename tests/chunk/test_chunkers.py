"""The built-in chunkers, and chunkers of your own."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import pytest

from fifty_rag import (
    Chunk,
    ChunkConfig,
    Chunker,
    DocumentMetadata,
    FakeEmbedder,
    FixedSizeChunker,
    IngestedDocument,
    PageChunker,
    Piece,
    RecordChunker,
    SectionChunker,
    SemanticChunker,
    SmallToBigChunker,
    chunk_document,
    ingest_text,
)
from fifty_rag.embed import EmbeddingResult
from tests.chunk.synthetic import make_document

SMALL = ChunkConfig(target_chars=60, max_chars=80, overlap_chars=0)


def _markdown(text: str, **meta: Any) -> IngestedDocument:
    return ingest_text(text, DocumentMetadata(doc_id="d", **meta), ext="md")


# --- your own -------------------------------------------------------------------


def test_a_function_returning_texts_is_enough() -> None:
    doc = _markdown("a;b; ;c", title="T", extra={"team": "x"})
    chunks = chunk_document(doc, lambda d: d.text.split(";"))
    assert [(c.text, c.index) for c in chunks] == [("a", 0), ("b", 1), ("c", 2)]
    assert (chunks[0].title, chunks[0].metadata) == ("T", {"team": "x"})


def test_a_class_can_set_everything() -> None:
    class Speakers:
        def chunk(self, document: IngestedDocument) -> Iterable[Piece]:
            for line in document.text.splitlines():
                name, _, words = line.partition(": ")
                yield Piece(text=words, context=line, metadata={"speaker": name}, pages=(0,))

    assert isinstance(Speakers(), Chunker)
    doc = ingest_text("Ann: hi\nBob: hello", DocumentMetadata(doc_id="d", extra={"x": 1}))
    ann, bob = chunk_document(doc, Speakers())
    assert (ann.text, ann.context, ann.metadata) == ("hi", "Ann: hi", {"x": 1, "speaker": "Ann"})
    assert bob.index == 1


def test_pages_of_plain_texts_are_found() -> None:
    doc = make_document(["One same.", "", "Two same.", "Three."])

    def pages(*texts: str | Piece) -> list[tuple[int, ...]]:
        return [c.pages for c in chunk_document(doc, lambda _: texts)]

    assert pages("One", "same.", "Two", "same.") == [(0,), (0,), (2,), (2,)]
    assert pages("same.\nTwo   same.") == [(0, 2)]
    assert pages("not in there") == [(0, 2, 3)]
    assert pages(Piece(text="a summary", context="Three.")) == [(3,)]


@pytest.mark.parametrize("result", ["one text", [1], [None]])
def test_wrong_return_values_are_explained(result: Any) -> None:
    with pytest.raises(TypeError, match="must return"):
        chunk_document(_markdown("a"), lambda _: result)


# --- built in ----------------------------------------------------------------------


def test_section_is_the_default() -> None:
    doc = _markdown("# A\n\n" + "Some words. " * 30)
    assert chunk_document(doc) == chunk_document(doc, SectionChunker())
    assert chunk_document(doc, SMALL) == chunk_document(doc, SectionChunker(SMALL))


def test_fixed_size_ignores_headings_and_pages() -> None:
    doc = make_document(["Article 1\n" + "word " * 30, "Article 2\n" + "term " * 30])
    chunks = chunk_document(doc, FixedSizeChunker(SMALL))
    assert all(len(c.text) <= 60 for c in chunks)
    assert all(len(c.text) > 50 for c in chunks[:-1])
    assert (0, 1) in [c.pages for c in chunks]
    assert " ".join(c.text for c in chunks).split() == doc.text.split()


def test_one_chunk_per_page() -> None:
    doc = make_document(["Article 1\nx\n\nArticle 2\ny", "", "long " * 1000])
    first, *rest = chunk_document(doc, PageChunker())
    assert first.text == "Article 1\nx\n\nArticle 2\ny"
    assert len(rest) == 2
    assert {c.pages for c in rest} == {(2,)}


def test_one_chunk_per_record() -> None:
    rows = make_document(["Section: A | n: 1\nSection: B | n: 2"], ext="csv")
    assert [c.text for c in chunk_document(rows, RecordChunker())] == rows.text.split("\n")
    sheet = _markdown("# Prices\n\nname: a | n: 1\nname: b | n: 2").model_copy(
        update={"ext": "xlsx"}
    )
    chunks = chunk_document(sheet, RecordChunker())
    assert [(c.text, c.heading_path) for c in chunks] == [
        ("name: a | n: 1", ("Prices",)),
        ("name: b | n: 2", ("Prices",)),
    ]
    faq = _markdown("Q: one?\nA: 1\n\nQ: two?\n\n```\na\n\nb\n```\n\nQ: three?")
    assert [c.text for c in chunk_document(faq, RecordChunker())] == [
        "Q: one?\nA: 1",
        "Q: two?",
        "```\na\n\nb\n```",
        "Q: three?",
    ]


def test_small_to_big() -> None:
    long = "# Fees\n\n" + " ".join(f"Fee number {i} is due." for i in range(12))
    chunks = chunk_document(_markdown(long + "\n\n# End\n\nShort."), SmallToBigChunker(small=SMALL))
    *fees, end = chunks
    assert len(fees) > 3
    assert {c.context for c in fees} == {long}
    assert all(len(c.text) <= 80 and c.heading_path == ("Fees",) for c in fees)
    assert (end.text, end.context) == ("# End\n\nShort.", None)

    pages = make_document(["a. " * 60, "b. " * 60])
    by_page = chunk_document(pages, SmallToBigChunker(PageChunker(), small=SMALL))
    assert {c.context for c in by_page} == {p.text for p in pages.pages}


class _Topics(FakeEmbedder):
    """Puts texts about cats and texts about tax in different directions."""

    def embed_documents(self, texts: Sequence[str]) -> EmbeddingResult:
        result = super().embed_documents(texts)
        vectors = tuple((float(t.count("cat")), float(t.count("tax"))) for t in texts)
        return result.model_copy(update={"vectors": vectors, "dim": 2})


def _semantic(text: str, embedder: FakeEmbedder, **options: Any) -> list[Chunk]:
    config = ChunkConfig(target_chars=400, max_chars=1000, overlap_chars=0)
    return chunk_document(_markdown(text), SemanticChunker(embedder, config, **options))


def test_semantic_cuts_where_the_topic_changes() -> None:
    cats = " ".join(f"My cat number {i} sleeps all day." for i in range(9))
    tax = " ".join(f"The tax form {i} is due in May." for i in range(9))
    chunks = _semantic(f"{cats} {tax}", _Topics())
    assert [c.text for c in chunks] == [cats, tax]


def test_semantic_leaves_short_text_alone_and_respects_max() -> None:
    embedder = _Topics()
    assert len(_semantic("My cat. The tax.", embedder)) == 1
    assert embedder.document_calls == []
    text = " ".join(f"The cat number {i} sleeps." for i in range(400)) + " " + "x" * 3000
    chunks = _semantic(text, embedder, sensitivity=0)
    assert all(len(c.text) <= 1000 for c in chunks)
    assert "".join("".join(c.text for c in chunks).split()) == "".join(text.split())
    assert max(len(call) for call in embedder.document_calls) <= 100
    with pytest.raises(ValueError, match="sensitivity"):
        SemanticChunker(embedder, sensitivity=2)
