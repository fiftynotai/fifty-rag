"""The behaviour every vector store must have. Both built-in stores run through it."""

from __future__ import annotations

import pytest

from fifty_rag.errors import VectorStoreError
from fifty_rag.store import EmbeddingRecord, VectorStore, Where


def _record(
    record_id: str, vector: tuple[float, ...] = (1.0, 0.0), **metadata: str | int | float | bool
) -> EmbeddingRecord:
    return EmbeddingRecord(
        id=record_id, embedding=vector, document=f"text {record_id}", metadata={"k": 1, **metadata}
    )


def test_satisfies_protocol(store: VectorStore) -> None:
    assert isinstance(store, VectorStore)


def test_empty_store(store: VectorStore) -> None:
    assert store.count() == 0
    assert store.ids() == []
    assert store.query([1.0, 0.0], k=3) == []
    assert store.keyword_search("word", k=3) == []
    assert store.get() == []
    assert store.upsert([]) == 0
    store.delete([])


def test_query_orders_by_similarity_and_returns_everything_stored(store: VectorStore) -> None:
    records = [
        _record("far", (0.0, 1.0)),
        _record("same", (1.0, 0.0), team="support"),
        _record("near", (1.0, 1.0)),
    ]
    assert store.upsert(records) == 3
    hits = store.query([1.0, 0.0], k=3)
    assert [h.id for h in hits] == ["same", "near", "far"]
    assert [h.score for h in hits] == pytest.approx([1.0, 0.7071, 0.0], abs=1e-3)
    assert hits[0].document == "text same"
    assert hits[0].metadata == {"k": 1, "team": "support"}


def test_scores_do_not_depend_on_vector_length(store: VectorStore) -> None:
    store.upsert([_record("a", (10.0, 0.0))])
    assert store.query([0.5, 0.0], k=1)[0].score == pytest.approx(1.0)


def test_opposite_vector_scores_zero(store: VectorStore) -> None:
    store.upsert([_record("a", (-1.0, 0.0))])
    assert store.query([1.0, 0.0], k=1)[0].score == 0.0


def test_k_limits_results(store: VectorStore) -> None:
    store.upsert([_record(str(i), (1.0, i / 10)) for i in range(5)])
    assert len(store.query([1.0, 0.0], k=2)) == 2
    assert len(store.query([1.0, 0.0], k=50)) == 5


def test_upsert_replaces_by_id_including_dropped_metadata(store: VectorStore) -> None:
    store.upsert([_record("a", team="support")])
    store.upsert([EmbeddingRecord(id="a", embedding=(0.0, 1.0), document="new", metadata={"k": 2})])
    assert store.count() == 1
    hit = store.query([0.0, 1.0], k=1)[0]
    assert (hit.document, hit.metadata) == ("new", {"k": 2})
    assert hit.score == pytest.approx(1.0)
    assert store.ids({"team": "support"}) == []


def test_delete_ignores_unknown_ids(store: VectorStore) -> None:
    store.upsert([_record("a"), _record("b")])
    store.delete(["a", "nope"])
    assert store.ids() == ["b"]


def test_wrong_dimension_is_a_store_error(store: VectorStore) -> None:
    store.upsert([_record("a", (1.0, 0.0))])
    with pytest.raises(VectorStoreError):
        store.upsert([_record("b", (1.0, 0.0, 0.0))])
    with pytest.raises(VectorStoreError):
        store.query([1.0, 0.0, 0.0], k=1)
    assert store.ids() == ["a"]


@pytest.mark.parametrize(
    ("where", "expected"),
    [
        (None, {"a", "b", "c", "d"}),
        ({}, {"a", "b", "c", "d"}),
        ({"team": "support"}, {"a", "b"}),
        ({"team": ["support", "sales"]}, {"a", "b", "c"}),
        ({"team": ["support"]}, {"a", "b"}),
        ({"team": "support", "year": 2024}, {"a"}),
        ({"year": 2024.0}, {"a"}),
        ({"year": [2024.0, 2025]}, {"a", "b"}),
        ({"year": {"$gte": 2025}}, {"b", "c"}),
        ({"year": {"$gt": 2024, "$lt": 2026}}, {"b"}),
        ({"year": {"$lte": 2024.5}}, {"a"}),
        ({"public": True}, {"a"}),
        ({"public": False}, {"b"}),
        ({"public": 1}, set()),
        ({"year": "2024"}, set()),
        ({"missing": "x"}, set()),
    ],
)
def test_filters(store: VectorStore, where: dict[str, object] | None, expected: set[str]) -> None:
    store.upsert(
        [
            _record("a", team="support", year=2024, public=True),
            _record("b", team="support", year=2025, public=False),
            _record("c", team="sales", year=2026),
            _record("d"),
        ]
    )
    assert set(store.ids(where)) == expected  # type: ignore[arg-type]
    assert {h.id for h in store.query([1.0, 0.0], k=9, where=where)} == expected  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "where",
    [
        {"team": None},
        {"team": []},
        {"team": {}},
        {"team": {"$ne": 1}},
        {"year": {"$gte": "2024"}},
        {"year": {"$gte": True}},
        {"team": ["a", 1]},
        {"$or": "x"},
        {"": "x"},
        {"a.b": "x"},
        {'a"b': "x"},
    ],
)
def test_invalid_filter_raises_instead_of_matching(
    store: VectorStore, where: dict[str, object]
) -> None:
    store.upsert([_record("a", team="support")])
    with pytest.raises(ValueError):
        store.query([1.0, 0.0], k=1, where=where)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store.ids(where)  # type: ignore[arg-type]


def test_filter_on_unusual_keys(store: VectorStore) -> None:
    store.upsert([_record("a", **{"my key-é%s": "x"}), _record("b")])
    assert store.ids({"my key-é%s": "x"}) == ["a"]


def test_get(store: VectorStore) -> None:
    store.upsert([_record("a", team="x"), _record("b", team="x"), _record("c")])
    assert {c.id for c in store.get({"team": "x"})} == {"a", "b"}
    assert len(store.get(limit=2)) == 2
    (chunk,) = store.get({"team": "x", "k": 1}, limit=1)
    assert chunk.document == f"text {chunk.id}"
    assert chunk.metadata == {"k": 1, "team": "x"}


def _texts(store: VectorStore, *texts: str) -> None:
    store.upsert(
        [
            EmbeddingRecord(
                id=str(i), embedding=(1.0, 0.0), document=text, metadata={"n": i}, keywords="Guide"
            )
            for i, text in enumerate(texts)
        ]
    )


def _found(store: VectorStore, query: str, k: int = 9, where: Where | None = None) -> list[str]:
    hits = store.keyword_search(query, k=k, where=where)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    return [h.id for h in hits]


def test_keyword_search_ranks_rare_words_first(store: VectorStore) -> None:
    _texts(
        store,
        "the error is common and the text is long",
        "the code E-4012 is listed here",
        "the error is shown",
        "nothing shared",
    )
    assert _found(store, "what is the error E-4012?")[0] == "1"
    assert set(_found(store, "what is the error E-4012?")) == {"0", "1", "2"}
    assert len(_found(store, "the error", k=1)) == 1
    hit = store.keyword_search("4012", k=1)[0]
    assert (hit.document, hit.metadata) == ("the code E-4012 is listed here", {"n": 1})


def test_keyword_search_finds_whole_normalized_words(store: VectorStore) -> None:
    _texts(store, "Café MENU", "سِيَاسَةُ الإجازات", "東京都の天気", "caféteria")
    assert _found(store, "cafe") == ["0"]
    assert _found(store, "menu café") == ["0"]
    assert _found(store, "سياسه الاجازات") == ["1"]
    assert _found(store, "天気") == ["2"]
    assert _found(store, "teria") == []
    assert _found(store, "?!") == []


def test_keyword_search_uses_extra_keywords_and_filters(store: VectorStore) -> None:
    _texts(store, "one", "two")
    assert set(_found(store, "guide")) == {"0", "1"}
    assert _found(store, "guide", where={"n": 1}) == ["1"]
    with pytest.raises(ValueError):
        _found(store, "guide", where={"n": None})  # type: ignore[dict-item]


def test_keyword_search_follows_updates_and_deletes(store: VectorStore) -> None:
    _texts(store, "old words")
    _texts(store, "new words")
    assert _found(store, "old") == []
    store.delete(["0"])
    assert _found(store, "new") == []


def test_awkward_text_is_stored_unchanged(store: VectorStore) -> None:
    text = "tab\t 'quote' %s {x} \\ \x1e separator 😀\n end "
    _texts(store, text)
    assert store.get()[0].document == text
    assert store.keyword_search("separator", k=1)[0].document == text


def test_many_records(store: VectorStore) -> None:
    store.upsert([_record(str(i), (1.0, i / 2500), n=i) for i in range(2500)])
    assert store.count() == len(store.ids()) == len(store.get()) == 2500
    assert store.query([1.0, 0.0], k=3, where={"n": {"$gte": 2400}})[0].id == "2400"
    assert len(store.query([1.0, 0.0], k=300)) == 300
    store.delete(store.ids({"n": {"$lt": 2000}}))
    assert store.count() == 500


def test_common_words_do_not_hide_rare_ones(store: VectorStore) -> None:
    texts = [f"the item {i}" for i in range(1200)]
    texts[700] = "the zebra"
    store.upsert(
        [
            EmbeddingRecord(id=str(i), embedding=(1.0, 0.0), document=t, metadata={"n": i})
            for i, t in enumerate(texts)
        ]
    )
    assert store.keyword_search("where is the zebra", k=3)[0].id == "700"
    assert len(store.keyword_search("the", k=3)) == 3
