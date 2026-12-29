"""FakeReranker tests — determinism, meaningful reorder, trim, recording, edges."""

from __future__ import annotations

from fifty_rag.rerank.fake import FakeReranker


def test_fake_is_deterministic() -> None:
    query = "annual leave guide"
    passages = ["unrelated text", "annual leave entitlement rules", "leave request form"]
    a = FakeReranker().rerank(query, passages, top_n=3)
    b = FakeReranker().rerank(query, passages, top_n=3)
    assert a == b


def test_fake_reorders_by_query_overlap() -> None:
    """A later passage with MORE query-word overlap ranks first — proves non-no-op."""
    query = "annual leave guide"
    passages = [
        "general office hours information",  # index 0: 0 query words
        "the annual leave guide entitlement",  # index 1: 3 query words
        "leave request form",  # index 2: 1 query word
    ]
    order = FakeReranker().rerank(query, passages, top_n=3)
    # index 1 (3 overlaps) first, then index 2 (1 overlap), then index 0 (0).
    assert order == (1, 2, 0)
    # And the reorder is genuinely different from the input order.
    assert order != (0, 1, 2)


def test_fake_trims_to_top_n() -> None:
    query = "guide"
    passages = ["a guide", "b guide", "c guide", "d", "e"]
    order = FakeReranker().rerank(query, passages, top_n=2)
    assert len(order) == 2


def test_fake_ties_keep_original_order() -> None:
    """Passages with equal (zero) overlap fall back to ascending original index."""
    query = "zzz"  # matches nothing
    passages = ["alpha", "bravo", "charlie"]
    order = FakeReranker().rerank(query, passages, top_n=3)
    assert order == (0, 1, 2)


def test_fake_records_calls() -> None:
    fake = FakeReranker()
    fake.rerank("q one", ["p1", "p2"], top_n=5)
    fake.rerank("q two", ["p3"], top_n=1)
    assert fake.calls == [
        ("q one", ["p1", "p2"], 5),
        ("q two", ["p3"], 1),
    ]


def test_fake_empty_passages_returns_empty() -> None:
    fake = FakeReranker()
    assert fake.rerank("q", [], top_n=5) == ()
    # The call is still recorded (empty in → empty out, no error).
    assert fake.calls == [("q", [], 5)]


def test_fake_handles_arabic_overlap() -> None:
    """The Unicode \\w heuristic reorders Arabic passages too (bilingual wiring)."""
    query = "سياسة الإجازات"
    passages = [
        "نص غير متعلق",  # no overlap
        "سياسة الإجازات السنوية",  # both query words
    ]
    order = FakeReranker().rerank(query, passages, top_n=2)
    assert order == (1, 0)


def test_fake_returns_indices_in_range() -> None:
    query = "guide text here"
    passages = ["one guide", "two text", "three here", "four"]
    order = FakeReranker().rerank(query, passages, top_n=4)
    assert sorted(order) == [0, 1, 2, 3]  # all distinct, all in range
