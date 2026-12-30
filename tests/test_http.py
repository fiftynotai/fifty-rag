"""Settings, retries and errors of every client of a model API."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from fifty_rag import (
    ApiChat,
    ApiEmbedder,
    ApiOCR,
    ApiReranker,
    EmbeddingBackendError,
    RagError,
)

_OK = {"data": [{"embedding": [1.0, 0.0], "index": 0}]}


def _embedder(*responses: httpx.Response | Exception, max_retries: int) -> ApiEmbedder:
    queue = list(responses)

    def handle(_: httpx.Request) -> httpx.Response:
        response = queue.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    return ApiEmbedder(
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


# --- the same for every client ----------------------------------------------------

_KEY = "sk-test-SECRET-do-not-leak"
_PNG = b"\x89PNG"
_CLIENTS: list[tuple[Any, Callable[[Any], object]]] = [
    (ApiEmbedder, lambda c: c.embed_documents(["x"])),
    (ApiReranker, lambda c: c.rerank("q", ["x"], top_n=1)),
    (ApiChat, lambda c: c.complete("s", "u")),
    (ApiOCR, lambda c: c(_PNG)),
]


@pytest.mark.parametrize("kind", [c[0] for c in _CLIENTS])
def test_address_key_and_model_are_required(kind: Any) -> None:
    given = {"base_url": "http://test", "api_key": _KEY, "model": "m"}
    for name in given:
        with pytest.raises(TypeError, match=name):
            kind(**{k: v for k, v in given.items() if k != name})
        for empty in ("", " ", None):
            with pytest.raises(ValueError, match=f"{kind.__name__} needs {name}$"):
                kind(**{**given, name: empty})
    with pytest.raises(ValueError, match="base_url and api_key"):
        kind(base_url="", api_key="", model="m")
    with pytest.raises(ValueError, match="http://"):
        kind(**{**given, "base_url": "api.example.com/v1"})
    with pytest.raises(ValueError, match="max_retries"):
        kind(**given, max_retries=-1)


@pytest.mark.parametrize(("kind", "call"), _CLIENTS)
@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(400), "HTTP 400, check the model and the options"),
        (httpx.Response(401, text=_KEY), "HTTP 401, check the api_key"),
        (httpx.Response(404), "HTTP 404, check the base_url and the model"),
        (httpx.Response(500), "HTTP 500"),
        (httpx.Response(200, text="<html>"), "not JSON"),
        (httpx.Response(200, json=[]), "malformed"),
        (httpx.ReadTimeout("slow"), "cannot reach 'm': ReadTimeout"),
    ],
)
def test_errors_name_the_model_and_never_the_key(
    kind: Any,
    call: Callable[[Any], object],
    response: httpx.Response | Exception,
    message: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("DEBUG")

    def handle(_: httpx.Request) -> httpx.Response:
        if isinstance(response, Exception):
            raise response
        return response

    client = kind(
        base_url="http://test",
        api_key=_KEY,
        model="m",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    )
    with pytest.raises(RagError, match=message) as error:
        call(client)
    assert error.value.context["model"] == "m"
    everything = f"{error.value!r}{json.dumps(error.value.context)}{client!r}{caplog.text}"
    assert _KEY not in everything
