"""FakeEmbedder tests — determinism, dimensionality, call recording, protocol."""

from __future__ import annotations

import math

import pytest

from fifty_rag.embed.fake import FakeEmbedder
from fifty_rag.embed.protocol import Embedder


def test_fake_satisfies_embedder_protocol() -> None:
    assert isinstance(FakeEmbedder(), Embedder)


def test_fake_is_deterministic() -> None:
    a = FakeEmbedder(dim=8).embed_documents(["hello", "world"])
    b = FakeEmbedder(dim=8).embed_documents(["hello", "world"])
    assert a.vectors == b.vectors


def test_fake_distinct_texts_distinct_vectors() -> None:
    res = FakeEmbedder(dim=8).embed_documents(["alpha", "beta"])
    assert res.vectors[0] != res.vectors[1]


def test_fake_respects_dim() -> None:
    for dim in (4, 8, 64):
        res = FakeEmbedder(dim=dim).embed_documents(["x"])
        assert res.dim == dim
        assert len(res.vectors[0]) == dim


def test_fake_vectors_are_unit_norm() -> None:
    res = FakeEmbedder(dim=16).embed_documents(["some text"])
    norm = math.sqrt(sum(x * x for x in res.vectors[0]))
    assert math.isclose(norm, 1.0, rel_tol=1e-9)


def test_fake_query_matches_document_for_same_text() -> None:
    fake = FakeEmbedder(dim=8)
    doc = fake.embed_documents(["same"]).vectors[0]
    query = fake.embed_query("same").vectors[0]
    assert doc == query


def test_fake_records_calls() -> None:
    fake = FakeEmbedder(dim=4)
    fake.embed_documents(["a", "b"])
    fake.embed_query("q")
    assert fake.document_calls == [["a", "b"]]
    assert fake.query_calls == ["q"]


def test_fake_empty_documents() -> None:
    res = FakeEmbedder(dim=8).embed_documents([])
    assert res.vectors == ()


def test_fake_rejects_nonpositive_dim() -> None:
    with pytest.raises(ValueError):
        FakeEmbedder(dim=0)
