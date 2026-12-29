"""``index_chunks`` over both stores."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from fifty_rag.chunk.models import Chunk
from fifty_rag.embed.fake import FakeEmbedder
from fifty_rag.embed.models import EmbeddingResult
from fifty_rag.errors import EmbeddingBackendError
from fifty_rag.indexing import IndexResult, index_chunks
from fifty_rag.store import VectorStore


def _chunks(
    n: int, *, doc_id: str = "d", lang: str | None = "en", text: str = "chunk"
) -> list[Chunk]:
    return [
        Chunk(text=f"{text} {i}", doc_id=doc_id, lang=lang, pages=(0,), index=i) for i in range(n)
    ]


def _texts(store: VectorStore) -> set[str]:
    return {h.document for h in store.query(FakeEmbedder().embed_query("x").vectors[0], k=100)}


def test_counts(store: VectorStore, fake_embedder: FakeEmbedder) -> None:
    chunks = [*_chunks(2), *_chunks(1, lang="ar"), *_chunks(1, doc_id="e", lang=None)]
    result = index_chunks(chunks, embedder=fake_embedder, store=store)
    assert result == IndexResult(documents=3, chunks=4, removed=0)
    assert store.count() == 4


def test_empty_input_is_noop(store: VectorStore, fake_embedder: FakeEmbedder) -> None:
    assert index_chunks([], embedder=fake_embedder, store=store) == IndexResult()
    assert fake_embedder.document_calls == []


def test_same_chunks_again_change_nothing(store: VectorStore, fake_embedder: FakeEmbedder) -> None:
    index_chunks(_chunks(3), embedder=fake_embedder, store=store)
    again = index_chunks(_chunks(3), embedder=fake_embedder, store=store)
    assert again.removed == 0
    assert store.count() == 3


def test_edited_chunk_overwrites(store: VectorStore, fake_embedder: FakeEmbedder) -> None:
    index_chunks(_chunks(1, text="old"), embedder=fake_embedder, store=store)
    index_chunks(_chunks(1, text="new"), embedder=fake_embedder, store=store)
    assert _texts(store) == {"new 0"}


@pytest.mark.parametrize("lang", ["en", None])
def test_shorter_version_removes_leftovers_of_that_document_only(
    store: VectorStore, fake_embedder: FakeEmbedder, lang: str | None
) -> None:
    index_chunks(_chunks(3, lang=lang), embedder=fake_embedder, store=store)
    index_chunks(_chunks(3, lang="ar", text="arabic"), embedder=fake_embedder, store=store)
    index_chunks(_chunks(2, doc_id="e", text="other"), embedder=fake_embedder, store=store)
    result = index_chunks(_chunks(1, lang=lang, text="new"), embedder=fake_embedder, store=store)
    assert result.removed == 2
    assert _texts(store) == {
        "new 0",
        "arabic 0",
        "arabic 1",
        "arabic 2",
        "other 0",
        "other 1",
    }


class _FailsOnSecondBatch(FakeEmbedder):
    def embed_documents(self, texts: Sequence[str]) -> EmbeddingResult:
        if self.document_calls:
            raise EmbeddingBackendError("down")
        return super().embed_documents(texts)


def test_failed_embedding_leaves_the_old_version(
    store: VectorStore, fake_embedder: FakeEmbedder
) -> None:
    index_chunks(_chunks(3, text="old"), embedder=fake_embedder, store=store)
    with pytest.raises(EmbeddingBackendError):
        index_chunks(
            _chunks(2, text="new"), embedder=_FailsOnSecondBatch(), store=store, batch_size=1
        )
    assert _texts(store) == {"old 0", "old 1", "old 2"}


def test_batches_and_uses_document_embedding(
    store: VectorStore, fake_embedder: FakeEmbedder
) -> None:
    index_chunks(_chunks(5), embedder=fake_embedder, store=store, batch_size=2)
    assert [len(call) for call in fake_embedder.document_calls] == [2, 2, 1]
    assert fake_embedder.query_calls == []


def test_rejects_bad_batch_size_and_duplicate_positions(
    store: VectorStore, fake_embedder: FakeEmbedder
) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        index_chunks(_chunks(1), embedder=fake_embedder, store=store, batch_size=0)
    with pytest.raises(ValueError, match="same doc_id"):
        index_chunks([*_chunks(1), *_chunks(1)], embedder=fake_embedder, store=store)
    assert store.count() == 0


def test_wrong_vector_count_is_an_error(store: VectorStore) -> None:
    class Short(FakeEmbedder):
        def embed_documents(self, texts: Sequence[str]) -> EmbeddingResult:
            return super().embed_documents(texts[:-1])

    with pytest.raises(EmbeddingBackendError):
        index_chunks(_chunks(2), embedder=Short(), store=store)
    assert store.count() == 0
