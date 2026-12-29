"""The behaviour every vector store must have. Both built-in stores run through it."""

from __future__ import annotations

import pytest

from fifty_rag.errors import VectorStoreError
from fifty_rag.store import EmbeddingRecord, VectorStore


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
