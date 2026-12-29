"""``Retriever``: search, languages, filters, thresholds and reranking."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from fifty_rag.chunk.models import Chunk
from fifty_rag.embed.fake import FakeEmbedder
from fifty_rag.errors import RerankError
from fifty_rag.indexing import index_chunks
from fifty_rag.rerank.fake import FakeReranker
from fifty_rag.rerank.protocol import RerankClient
from fifty_rag.retrieve import Retriever, detect_lang
from fifty_rag.store import InMemoryStore, StoreHit, VectorStore, Where

EN_TEXT = "The finance guide covers annual budget approval."
EN_OTHER = "Procurement requests above the threshold need committee sign-off."
AR_TEXT = "يغطي دليل الإجازات أرصدة الإجازة السنوية للموظفين."
AR_OTHER = "يجب تقديم طلب الإجازة قبل أسبوعين من تاريخ بدايتها."


@pytest.fixture
def seeded(store: VectorStore, fake_embedder: FakeEmbedder) -> VectorStore:
    index_chunks(
        [
            Chunk(
                text=EN_TEXT,
                doc_id="finance",
                lang="en",
                file="finance.pdf",
                source="wiki",
                title="Finance",
                version="2",
                heading_path=("Article 1", "Scope > Limits"),
                pages=(0,),
                index=0,
                metadata={"team": "finance"},
            ),
            Chunk(text=EN_OTHER, doc_id="finance", lang="en", pages=(1, 2), index=1),
            Chunk(text=AR_TEXT, doc_id="leave", lang="ar", pages=(0,), index=0),
            Chunk(text=AR_OTHER, doc_id="leave", lang="ar", pages=(3,), index=1),
        ],
        embedder=fake_embedder,
        store=store,
    )
    return store


@pytest.fixture
def retriever(seeded: VectorStore, fake_embedder: FakeEmbedder) -> Retriever:
    return Retriever(store=seeded, embedder=fake_embedder)


def _langs(result: object) -> set[str | None]:
    return {c.citation.lang for c in result.chunks}  # type: ignore[attr-defined]


# --- language ----------------------------------------------------------------


def test_every_language_is_searched_by_default(retriever: Retriever) -> None:
    result = retriever.retrieve("annual budget")
    assert result.lang is None
    assert _langs(result) == {"en", "ar"}


def test_lang_limits_the_search(retriever: Retriever) -> None:
    result = retriever.retrieve("annual budget", lang="ar")
    assert result.lang == "ar"
    assert _langs(result) == {"ar"}


def test_unknown_language_finds_nothing(retriever: Retriever) -> None:
    assert retriever.retrieve("annual budget", lang="fr").chunks == ()


def test_detector_and_its_overrides(seeded: VectorStore, fake_embedder: FakeEmbedder) -> None:
    retriever = Retriever(store=seeded, embedder=fake_embedder, lang_detector=detect_lang)
    assert _langs(retriever.retrieve("annual budget")) == {"en"}
    assert _langs(retriever.retrieve("دليل الإجازات")) == {"ar"}
    assert _langs(retriever.retrieve("دليل الإجازات", lang="en")) == {"en"}
    assert _langs(retriever.retrieve("annual", where={"lang": ["en", "ar"]})) == {"en", "ar"}


def test_detector_may_return_none(seeded: VectorStore, fake_embedder: FakeEmbedder) -> None:
    retriever = Retriever(store=seeded, embedder=fake_embedder, lang_detector=lambda _: None)
    assert _langs(retriever.retrieve("annual budget")) == {"en", "ar"}


def test_language_given_twice_is_rejected(retriever: Retriever) -> None:
    with pytest.raises(ValueError, match="not both"):
        retriever.retrieve("q", lang="en", where={"lang": "ar"})


# --- results -----------------------------------------------------------------


@pytest.mark.parametrize("text", [EN_TEXT, AR_TEXT])
def test_exact_text_is_the_top_hit_with_score_one(retriever: Retriever, text: str) -> None:
    top = retriever.retrieve(text).chunks[0]
    assert top.text == text
    assert top.score >= 0.999


def test_scores_are_in_range_and_descending(retriever: Retriever) -> None:
    scores = [c.score for c in retriever.retrieve("annual budget approval").chunks]
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert scores == sorted(scores, reverse=True)


def test_k(retriever: Retriever) -> None:
    assert len(retriever.retrieve("annual budget", k=1).chunks) == 1
    assert len(retriever.retrieve("annual budget", k=50).chunks) == 4


def test_threshold_drops_weak_hits(retriever: Retriever) -> None:
    result = retriever.retrieve(EN_TEXT, threshold=0.7)
    assert [c.text for c in result.chunks] == [EN_TEXT]


def test_where(retriever: Retriever) -> None:
    result = retriever.retrieve("anything", where={"team": "finance"})
    assert [c.text for c in result.chunks] == [EN_TEXT]


def test_citation_is_complete(retriever: Retriever) -> None:
    citation = retriever.retrieve(EN_TEXT, k=1).chunks[0].citation
    assert citation.model_dump() == {
        "doc_id": "finance",
        "lang": "en",
        "file": "finance.pdf",
        "source": "wiki",
        "title": "Finance",
        "version": "2",
        "heading_path": ("Article 1", "Scope > Limits"),
        "pages": (0,),
        "index": 0,
        "metadata": {"team": "finance"},
    }


def test_empty_store(store: VectorStore, fake_embedder: FakeEmbedder) -> None:
    assert Retriever(store=store, embedder=fake_embedder).retrieve("a question").chunks == ()
    assert fake_embedder.query_calls == ["a question"]
    assert fake_embedder.document_calls == []


@pytest.mark.parametrize("k", [0, -1])
def test_bad_k(retriever: Retriever, k: int) -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        retriever.retrieve("q", k=k)


@pytest.mark.parametrize("threshold", [-0.1, 1.5])
def test_bad_threshold(retriever: Retriever, threshold: float) -> None:
    with pytest.raises(ValueError, match="threshold must be in"):
        retriever.retrieve("q", threshold=threshold)


# --- ties and reranking ------------------------------------------------------


class _TiedStore(InMemoryStore):
    """Returns ``n`` equally good hits in reverse order and records the ``k`` asked for."""

    def __init__(self, n: int) -> None:
        super().__init__()
        self.n = n
        self.k_seen: list[int] = []

    def query(
        self, vector: Sequence[float], *, k: int, where: Where | None = None
    ) -> list[StoreHit]:
        self.k_seen.append(k)
        return [
            StoreHit(
                id=str(i),
                document=f"passage {i}",
                metadata={"doc_id": f"doc-{i}", "lang": "en", "pages": "0", "index": i},
                score=0.75,
            )
            for i in reversed(range(self.n))
        ]


class _Reranker:
    """Returns a fixed order, or raises."""

    def __init__(self, result: tuple[int, ...] | Exception) -> None:
        self.result = result

    def rerank(self, query: str, passages: Sequence[str], *, top_n: int) -> tuple[int, ...]:
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _search(
    store: _TiedStore, reranker: RerankClient | None, *, k: int, top_n: int = 5
) -> list[str]:
    retriever = Retriever(
        store=store, embedder=FakeEmbedder(), reranker=reranker, rerank_top_n=top_n
    )
    chunks = retriever.retrieve("query", k=k, mode="vector").chunks
    assert all(c.score == 0.75 for c in chunks)  # reranking never changes scores
    return [c.citation.doc_id for c in chunks]


def test_ties_are_ordered_by_document() -> None:
    assert _search(_TiedStore(3), None, k=3) == ["doc-0", "doc-1", "doc-2"]


def test_reranker_reorders_and_result_is_trimmed() -> None:
    assert _search(_TiedStore(5), _Reranker((4, 3, 2, 1)), k=3) == ["doc-4", "doc-3", "doc-2"]


@pytest.mark.parametrize(
    ("reranker", "k", "top_n", "fetched"),
    [(None, 3, 10, 3), (FakeReranker(), 3, 10, 10), (FakeReranker(), 5, 2, 5)],
)
def test_how_many_candidates_are_fetched(
    reranker: RerankClient | None, k: int, top_n: int, fetched: int
) -> None:
    store = _TiedStore(5)
    _search(store, reranker, k=k, top_n=top_n)
    assert store.k_seen == [fetched]


@pytest.mark.parametrize(
    "result", [RerankError("down"), RuntimeError("unexpected"), (), (99, -1)], ids=repr
)
def test_rerank_failure_keeps_the_vector_ranking(result: tuple[int, ...] | Exception) -> None:
    assert _search(_TiedStore(5), _Reranker(result), k=2) == ["doc-0", "doc-1"]


def test_reranker_is_not_called_without_candidates() -> None:
    reranker = FakeReranker()
    assert _search(_TiedStore(0), reranker, k=3) == []
    assert reranker.calls == []


def test_bad_rerank_top_n() -> None:
    with pytest.raises(ValueError, match="rerank_top_n must be positive"):
        Retriever(store=InMemoryStore(), embedder=FakeEmbedder(), rerank_top_n=0)
