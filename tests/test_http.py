"""Retries of model API calls."""

from __future__ import annotations

import httpx
import pytest

from fifty_rag import EmbeddingBackendError, OpenAICompatibleEmbedder

_OK = {"data": [{"embedding": [1.0, 0.0], "index": 0}]}


def _embedder(*responses: httpx.Response | Exception, max_retries: int) -> OpenAICompatibleEmbedder:
    queue = list(responses)

    def handle(_: httpx.Request) -> httpx.Response:
        response = queue.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    return OpenAICompatibleEmbedder(
        api_key="k",
        base_url="http://test",
        model="m",
        max_retries=max_retries,
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    )


def test_busy_and_unreachable_servers_are_tried_again(waits: list[float]) -> None:
    embedder = _embedder(
        httpx.Response(503),
        httpx.ReadTimeout("slow"),
        httpx.Response(429, headers={"retry-after": "9999"}),
        httpx.Response(200, json=_OK),
        max_retries=3,
    )
    assert embedder.embed_query("x").vectors == ((1.0, 0.0),)
    assert 0.7 < waits[0] < 1.3 < waits[1] < 2.6
    assert waits[2] == 60


def test_gives_up_after_max_retries(waits: list[float]) -> None:
    with pytest.raises(EmbeddingBackendError, match="503"):
        _embedder(httpx.Response(503), httpx.Response(503), max_retries=1).embed_query("x")
    with pytest.raises(EmbeddingBackendError, match="ConnectError"):
        _embedder(httpx.ConnectError("down"), max_retries=0).embed_query("x")
    assert len(waits) == 1


def test_mistakes_are_not_tried_again(waits: list[float]) -> None:
    with pytest.raises(EmbeddingBackendError, match="401"):
        _embedder(httpx.Response(401), max_retries=3).embed_query("x")
    assert waits == []
