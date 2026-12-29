"""Indexing a folder again: what is skipped, updated and removed."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from fifty_rag import (
    ChunkConfig,
    EmbeddingBackendError,
    FakeEmbedder,
    IngestionError,
    RagPipeline,
    VectorStore,
)
from fifty_rag.embed import EmbeddingResult
from fifty_rag.store import EmbeddingRecord


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    for name in ("a.txt", "b.txt", "c.md"):
        (tmp_path / name).write_text(f"text of {name}")
    return tmp_path


def _rag(store: VectorStore, **options: Any) -> RagPipeline:
    return RagPipeline(**{"embedder": FakeEmbedder(), **options}, store=store)


def test_unchanged_files_are_not_embedded_again(store: VectorStore, docs: Path) -> None:
    assert _rag(store).index(docs, metadata={"x": 1}).documents == 3
    (docs / "b.txt").write_text("changed")
    embedder = FakeEmbedder()
    result = _rag(store, embedder=embedder).index(docs, metadata={"x": 1})
    assert (result.documents, result.unchanged) == (1, 2)
    assert embedder.document_calls == [["changed"]]
    assert _rag(store).index(docs, metadata={"x": 1}, force=True).documents == 3
    assert store.count() == 3


class _OtherModel(FakeEmbedder):
    def __repr__(self) -> str:
        return "OtherModel(model='b')"


@pytest.mark.parametrize(
    ("options", "arguments"),
    [
        ({"embedder": _OtherModel()}, {}),
        ({"chunk_config": ChunkConfig(target_chars=500)}, {}),
        ({}, {"metadata": {"team": "a"}}),
        ({}, {"source": "wiki"}),
    ],
)
def test_changed_settings_index_everything_again(
    store: VectorStore, docs: Path, options: dict[str, Any], arguments: dict[str, Any]
) -> None:
    _rag(store).index(docs)
    assert _rag(store, **options).index(docs, **arguments).documents == 3
    assert _rag(store, **options).index(docs, **arguments).unchanged == 3


def test_half_stored_document_is_indexed_again(store: VectorStore, tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("some words here. " * 40)
    config = ChunkConfig(target_chars=50, max_chars=60, overlap_chars=0)
    chunks = _rag(store, chunk_config=config).index(tmp_path).chunks
    store.delete(store.ids()[:1])
    assert _rag(store, chunk_config=config).index(tmp_path).documents == 1
    assert store.count() == chunks


def test_run_that_failed_halfway_continues(store: VectorStore, docs: Path) -> None:
    class FailsOnSecond(FakeEmbedder):
        def embed_documents(self, texts: Sequence[str]) -> EmbeddingResult:
            if self.document_calls:
                raise EmbeddingBackendError("quota")
            return super().embed_documents(texts)

    with pytest.raises(EmbeddingBackendError):
        _rag(store, embedder=FailsOnSecond(), batch_size=1).index(docs)
    result = _rag(store, embedder=FailsOnSecond(), batch_size=2).index(docs)
    assert (result.documents, result.unchanged) == (2, 1)


def test_remove_missing(store: VectorStore, docs: Path) -> None:
    rag = _rag(store)
    rag.index(docs)
    rag.index(docs, prefix="other/")
    rag.index(docs / "a.txt", prefix="single/")
    rag.index_text("kept", doc_id="faq")
    (docs / "a.txt").unlink()
    assert rag.index(docs).deleted == ()
    result = rag.index(docs, remove_missing=True)
    assert result.deleted == ("a.txt",)
    assert {str(c.metadata["doc_id"]) for c in store.get()} == {
        *("b.txt", "c.md", "other/a.txt", "other/b.txt", "other/c.md", "single/a.txt", "faq")
    }
    assert "indexed_prefix" not in rag.search("text").chunks[0].citation.metadata


def test_remove_missing_keeps_files_that_became_unreadable(store: VectorStore, docs: Path) -> None:
    rag = _rag(store)
    rag.index(docs)
    (docs / "a.txt").write_bytes(b"\xff\xff broken")
    result = rag.index(docs, remove_missing=True, on_error="skip")
    assert [s.file for s in result.skipped] == ["a.txt"]
    assert result.deleted == ()
    assert store.count() == 3


def test_remove_missing_refuses_an_empty_or_wrong_folder(store: VectorStore, docs: Path) -> None:
    rag = _rag(store)
    rag.index(docs)
    (docs / "empty").mkdir()
    for path in (docs / "empty", docs / "a.txt", docs / "nope"):
        with pytest.raises(IngestionError):
            rag.index(path, remove_missing=True)
    assert store.count() == 3


def test_a_crash_between_stores_is_noticed(store: VectorStore, docs: Path) -> None:
    """Old chunks left next to the new ones mean the last run did not finish."""
    rag = _rag(store)
    rag.index(docs)
    (record,) = store.get({"doc_id": "a.txt"})
    left_over = EmbeddingRecord(
        id="old", embedding=(1.0,) * 256, document="old", metadata={**record.metadata, "index": 1}
    )
    store.upsert([left_over])
    assert rag.index(docs).removed == 1


def test_own_loaders_and_ocr_reach_folder_indexing(store: VectorStore, docs: Path) -> None:
    (docs / "d.RTF").write_text("x")
    (docs / "e.png").write_bytes(b"x")
    rag = _rag(store, loaders={".RTF": lambda p: "rich text"}, ocr=lambda image: "from image")
    assert rag.index(docs).documents == 5
    assert rag.search("rich", mode="keyword").chunks[0].text == "rich text"
    with pytest.raises(ValueError, match="dot"):
        _rag(store, loaders={"rtf": lambda p: "x"})
