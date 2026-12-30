"""``ApiReranker``: request shape, parsing and errors."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from fifty_rag import ApiReranker, ChatReranker, FakeReranker, RerankClient, RerankError
from tests.rerank.conftest import FAKE_API_KEY, make_mock_client


def _make(reply: httpx.Response, seen: list[httpx.Request] | None = None) -> ApiReranker:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return reply

    return ApiReranker(
        base_url="http://test/v1/",
        api_key=FAKE_API_KEY,
        model="m",
        max_retries=0,
        http_client=make_mock_client(handler),
    )


def _scores(key: str, *scores: tuple[int, float]) -> httpx.Response:
    items = [{"index": i, "relevance_score": s} for i, s in scores]
    return httpx.Response(200, json={key: items})


def test_all_rerankers_fit_the_protocol() -> None:
    assert isinstance(_make(httpx.Response(200)), RerankClient)
    assert issubclass(ChatReranker, RerankClient)
    assert issubclass(FakeReranker, RerankClient)


def test_request() -> None:
    seen: list[httpx.Request] = []
    _make(_scores("results", (0, 1.0)), seen).rerank("q", ["a", "b"], top_n=1)
    assert str(seen[0].url) == "http://test/v1/rerank"
    assert seen[0].headers["authorization"] == f"Bearer {FAKE_API_KEY}"
    assert json.loads(seen[0].content) == {"model": "m", "query": "q", "documents": ["a", "b"]}


@pytest.mark.parametrize("key", ["results", "data"])
def test_best_first_and_trimmed(key: str) -> None:
    reranker = _make(_scores(key, (0, 0.1), (1, 0.9), (2, 0.5), (9, 1.0)))
    assert reranker.rerank("q", ["a", "b", "c"], top_n=2) == (1, 2)


def test_no_passages_make_no_request() -> None:
    seen: list[httpx.Request] = []
    assert _make(httpx.Response(500), seen).rerank("q", [], top_n=3) == ()
    assert seen == []


@pytest.mark.parametrize(
    "body", [{}, [], {"results": []}, {"results": None}, {"results": [{"index": 0}]}]
)
def test_malformed_replies_raise(body: Any) -> None:
    with pytest.raises(RerankError):
        _make(httpx.Response(200, json=body)).rerank("q", ["a"], top_n=1)
