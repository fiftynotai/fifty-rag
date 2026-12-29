"""``RagPipeline`` end to end, over both stores."""

from __future__ import annotations

from pathlib import Path

import pytest

from fifty_rag import (
    ChunkConfig,
    EmptyDocumentError,
    ExtractionError,
    FakeEmbedder,
    FakeReranker,
    IndexResult,
    IngestionError,
    RagPipeline,
    VectorStore,
    detect_lang,
    ingest_corpus,
)
from tests.ingest.synthetic import make_blank_pdf, make_docx, make_text_pdf


@pytest.fixture
def rag(store: VectorStore) -> RagPipeline:
    return RagPipeline(embedder=FakeEmbedder(), store=store)


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    root = tmp_path / "docs"
    make_text_pdf(root / "refunds.pdf", ["Refunds are paid within thirty days.", "Contact us."])
    make_docx(root / "hr" / "leave.docx", "Annual leave is twenty five days.")
    (root / "guide.md").write_text("# Setup\n\nIntro.\n\n## Linux\n\nInstall the package.\n")
    (root / "notes.txt").write_text("Office opens at nine.")
    (root / "image.png").write_bytes(b"\x89PNG")
    (root / ".hidden").mkdir()
    (root / ".hidden" / "secret.txt").write_text("hidden text")
    (root / "~$leave.docx").write_bytes(b"lock file")
    return root


def test_index_folder_and_search(rag: RagPipeline, docs: Path) -> None:
    result = rag.index(docs, source="wiki", metadata={"team": "support"})
    assert result == IndexResult(documents=4, chunks=6)
    assert rag.count() == 6

    hit = rag.search("when are refunds paid?", k=1).chunks[0]
    assert hit.text == "Refunds are paid within thirty days."
    assert hit.citation.doc_id == hit.citation.file == "refunds.pdf"
    assert hit.citation.page_numbers == (1,)
    assert hit.citation.source == "wiki"
    assert hit.citation.metadata == {"team": "support"}

    assert rag.search("annual leave", k=1).chunks[0].citation.doc_id == "hr/leave.docx"
    linux = rag.search("install the package linux", k=1).chunks[0]
    assert linux.citation.heading_path == ("Setup", "Linux")


def test_reindexing_a_changed_folder_updates_it(rag: RagPipeline, docs: Path) -> None:
    rag.index(docs)
    (docs / "guide.md").write_text("# Setup\n\nRewritten.\n")
    assert rag.index(str(docs)).removed == 1
    assert rag.count() == 5


def test_single_file_and_prefix(rag: RagPipeline, docs: Path) -> None:
    rag.index(docs / "notes.txt")
    rag.index(docs / "notes.txt", prefix="b/")
    assert {h.citation.doc_id for h in rag.search("office").chunks} == {"notes.txt", "b/notes.txt"}


def test_index_text_replaces_same_id(rag: RagPipeline) -> None:
    rag.index_text("old words", doc_id="faq", title="FAQ")
    rag.index_text("# Hours\n\nnew words", doc_id="faq", format="md")
    (hit,) = rag.search("words").chunks
    assert hit.citation.heading_path == ("Hours",)
    assert hit.citation.title is None


def test_unreadable_files_raise_or_are_skipped(rag: RagPipeline, docs: Path) -> None:
    make_blank_pdf(docs / "a-scan.pdf")
    (docs / "b-broken.pdf").write_bytes(b"nope")
    with pytest.raises(EmptyDocumentError):
        rag.index(docs)
    result = rag.index(docs, on_error="skip")
    assert result.documents == 4
    assert [s.file for s in result.skipped] == ["a-scan.pdf", "b-broken.pdf"]
    assert all(s.reason for s in result.skipped)
    with pytest.raises(ValueError):
        rag.index(docs, on_error="ignore")  # type: ignore[arg-type]


def test_missing_or_unsupported_path(rag: RagPipeline, docs: Path) -> None:
    with pytest.raises(IngestionError):
        rag.index(docs / "nope.txt")
    with pytest.raises(IngestionError):
        rag.index(docs / "nope")
    with pytest.raises(ExtractionError):
        rag.index(docs / "image.png")


def test_delete(rag: RagPipeline) -> None:
    rag.index_text("english", doc_id="d", lang="en")
    rag.index_text("french", doc_id="d", lang="fr")
    rag.index_text("other", doc_id="e")
    assert rag.delete("d", lang="fr") == 1
    assert rag.delete("d") == 1
    assert rag.delete("d") == 0
    assert rag.count() == 1


def test_filters_keep_tenants_apart(rag: RagPipeline) -> None:
    rag.index_text("the secret plan", doc_id="a", metadata={"tenant": "acme"})
    rag.index_text("the secret plan", doc_id="b", metadata={"tenant": "globex"})
    hits = rag.search("secret plan", where={"tenant": "acme"}).chunks
    assert [h.citation.doc_id for h in hits] == ["a"]


def test_reserved_metadata_key_is_rejected(rag: RagPipeline) -> None:
    with pytest.raises(ValueError, match="reserved"):
        rag.index_text("x", doc_id="a", metadata={"doc_id": "b"})


def test_lang_detector(store: VectorStore) -> None:
    rag = RagPipeline(embedder=FakeEmbedder(), store=store, lang_detector=detect_lang)
    rag.index_text("refund rules", doc_id="d", lang="en")
    rag.index_text("قواعد الاسترداد", doc_id="d", lang="ar")
    assert rag.search("refund").lang == "en"
    (hit,) = rag.search("الاسترداد").chunks
    assert hit.citation.lang == "ar"
    with pytest.raises(ValueError, match="needs a lang"):
        rag.index_text("no language", doc_id="e")


def test_reranker_and_chunk_config_are_used(store: VectorStore) -> None:
    reranker = FakeReranker()
    rag = RagPipeline(
        embedder=FakeEmbedder(),
        store=store,
        reranker=reranker,
        chunk_config=ChunkConfig(target_chars=50, max_chars=60, overlap_chars=0),
        batch_size=2,
    )
    result = rag.index_text("some words here. " * 20, doc_id="d")
    assert result.chunks > 3
    rag.search("words", k=2)
    assert len(reranker.calls) == 1


def test_many_documents_are_stored_in_groups(store: VectorStore, tmp_path: Path) -> None:
    for i in range(7):
        (tmp_path / f"{i}.txt").write_text(f"document number {i}")
    embedder = FakeEmbedder()
    result = RagPipeline(embedder=embedder, store=store, batch_size=3).index(tmp_path)
    assert (result.documents, result.chunks) == (7, 7)
    assert [len(c) for c in embedder.document_calls] == [3, 3, 1]


def test_index_documents_from_a_manifest(rag: RagPipeline, docs: Path) -> None:
    manifest = docs / "manifest.json"
    manifest.write_text('{"files": [{"file": "hr/leave.docx", "doc_id": "leave", "lang": "en"}]}')
    rag.index_documents(ingest_corpus(docs, manifest))
    assert rag.search("leave").chunks[0].citation.doc_id == "leave"
