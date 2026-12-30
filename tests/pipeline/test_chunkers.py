"""Choosing chunkers in the pipeline, on every store."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from fifty_rag import (
    ChunkConfig,
    EmptyDocumentError,
    FakeEmbedder,
    IngestedDocument,
    PageChunker,
    Piece,
    RagPipeline,
    RecordChunker,
    SmallToBigChunker,
    VectorStore,
)

SMALL = ChunkConfig(target_chars=60, max_chars=80, overlap_chars=0)


def _rag(store: VectorStore, **options: Any) -> RagPipeline:
    return RagPipeline(embedder=FakeEmbedder(), store=store, **options)


def test_each_file_type_can_have_its_own(store: VectorStore, tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_text("name,n\nx,1\ny,2\n")
    (tmp_path / "b.tsv").write_text("name\tn\nx\t1\ny\t2\n")
    (tmp_path / "c.md").write_text("Some words. " * 12)
    (tmp_path / "d.txt").write_text("Some words. " * 12)
    rag = _rag(store, chunkers={".CSV": RecordChunker(), ".md": SMALL})
    rag.index(tmp_path)

    def count(name: str) -> int:
        return len(store.ids({"doc_id": name}))

    assert [count(n) for n in ("a.csv", "b.tsv", "c.md", "d.txt")] == [2, 2, 3, 1]
    rag.index_text("Some words. " * 12, doc_id="t", format="md")
    assert count("t") == 3
    with pytest.raises(ValueError, match="chunkers are keyed"):
        _rag(store, chunkers={"csv": RecordChunker()})


def test_changing_a_chunker_indexes_only_its_files_again(
    store: VectorStore, tmp_path: Path
) -> None:
    (tmp_path / "a.csv").write_text("name,n\nx,1\ny,2\n")
    (tmp_path / "b.md").write_text("words")
    _rag(store).index(tmp_path)
    for size in (50, 60):
        records = RecordChunker(
            ChunkConfig(target_chars=size, overlap_chars=0, size_fn=lambda t: len(t))
        )
        result = _rag(store, chunkers={".csv": records}).index(tmp_path)
        assert (result.documents, result.unchanged) == (1, 1)
    assert _rag(store, chunkers={".csv": records}).index(tmp_path).unchanged == 2


def test_small_to_big_returns_each_section_once(store: VectorStore) -> None:
    rag = _rag(store, chunker=SmallToBigChunker(small=SMALL))
    sections = [
        f"# S{n}\n\n" + " ".join(f"Fee {n} part {i} of the refund." for i in range(12))
        for n in range(3)
    ]
    rag.index_text("\n\n".join(sections), doc_id="d", format="md")
    assert store.count() > 9
    for mode in ("vector", "keyword", "hybrid"):
        hits = rag.search("refund fee", k=3, mode=mode, context=1).chunks  # type: ignore[arg-type]
        assert {h.context for h in hits} == set(sections)
        assert all(len(h.text) <= 80 for h in hits)
        assert all(h.citation.metadata == {} for h in hits)
    assert len(rag.search("refund fee", k=1).chunks) == 1


def test_own_values_can_be_filtered_on(store: VectorStore) -> None:
    def by_speaker(document: IngestedDocument) -> list[Piece]:
        lines = [line.split(": ") for line in document.text.splitlines()]
        return [Piece(text=words, metadata={"speaker": name}) for name, words in lines]

    rag = _rag(store, chunker=by_speaker)
    rag.index_text("Ann: hello\nBob: hello", doc_id="call")
    (hit,) = rag.search("hello", where={"speaker": "Bob"}).chunks
    assert hit.citation.metadata == {"speaker": "Bob"}


def test_no_chunks_is_an_error_not_an_old_version(store: VectorStore, tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("text")
    (tmp_path / "b.md").write_text("text")
    options: dict[str, Any] = {"chunker": PageChunker(), "chunkers": {".txt": lambda document: []}}
    with pytest.raises(EmptyDocumentError, match=r"made no chunks from 'a\.txt'"):
        _rag(store, **options).index(tmp_path)
    result = _rag(store, **options).index(tmp_path, on_error="skip")
    assert result.documents == 1
    assert [s.file for s in result.skipped] == ["a.txt"]
