"""GeminiEmbedder shape tests — request URL/payload/task_type + response parsing.

All HTTP is intercepted by ``httpx.MockTransport`` (in-box, no new dep). NEVER a
live call. Asserts the exact public-API wire contract and that every failure mode
maps to :class:`EmbeddingBackendError` without leaking the API key.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from fifty_rag.embed.gemini import GeminiEmbedder
from fifty_rag.embed.protocol import Embedder
from fifty_rag.errors import EmbeddingBackendError
from tests.embed.conftest import (
    FAKE_API_KEY,
    gemini_batch_response,
    gemini_single_response,
    make_mock_client,
)


def test_gemini_satisfies_embedder_protocol() -> None:
    emb = GeminiEmbedder(
        api_key=FAKE_API_KEY, http_client=make_mock_client(lambda r: httpx.Response(200, json={}))
    )
    assert isinstance(emb, Embedder)


def test_embed_documents_builds_batch_request_and_parses() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["method"] = request.method
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        n = len(seen["body"]["requests"])
        return httpx.Response(200, json=gemini_batch_response(dim=3, n=n))

    emb = GeminiEmbedder(api_key=FAKE_API_KEY, http_client=make_mock_client(handler))
    result = emb.embed_documents(["alpha", "beta"])

    assert seen["method"] == "POST"
    assert seen["url"].endswith("/v1beta/models/gemini-embedding-2:batchEmbedContents")
    # task_type is RETRIEVAL_DOCUMENT on every sub-request
    requests = seen["body"]["requests"]
    assert len(requests) == 2
    assert all(r["taskType"] == "RETRIEVAL_DOCUMENT" for r in requests)
    assert requests[0]["content"]["parts"][0]["text"] == "alpha"
    assert requests[0]["model"] == "models/gemini-embedding-2"
    # response parsed into dim-consistent vectors
    assert result.dim == 3
    assert len(result.vectors) == 2


def test_embed_documents_empty_makes_no_call() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not run
        raise AssertionError("no HTTP call should be made for empty input")

    emb = GeminiEmbedder(api_key=FAKE_API_KEY, http_client=make_mock_client(handler))
    result = emb.embed_documents([])
    assert result.vectors == ()
    # Documented empty-batch contract: no call, no vectors, and dim is a
    # non-meaningful placeholder (1) the caller must not rely on.
    assert result.dim == 1


def test_embed_query_uses_single_endpoint_and_query_task_type() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=gemini_single_response(dim=4))

    emb = GeminiEmbedder(api_key=FAKE_API_KEY, http_client=make_mock_client(handler))
    result = emb.embed_query("what is the leave guide?")

    assert seen["url"].endswith("/v1beta/models/gemini-embedding-2:embedContent")
    assert seen["body"]["taskType"] == "RETRIEVAL_QUERY"
    assert seen["body"]["content"]["parts"][0]["text"] == "what is the leave guide?"
    assert result.dim == 4
    assert len(result.vectors) == 1


def test_key_sent_in_header_not_url() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["headers"] = dict(request.headers)
        return httpx.Response(200, json=gemini_batch_response(dim=2, n=1))

    emb = GeminiEmbedder(api_key=FAKE_API_KEY, http_client=make_mock_client(handler))
    emb.embed_documents(["x"])

    assert seen["headers"]["x-goog-api-key"] == FAKE_API_KEY
    # The key must not appear in the URL (which might be logged).
    assert FAKE_API_KEY not in seen["url"]


def test_custom_base_url_and_model() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(200, json=gemini_single_response(dim=2))

    emb = GeminiEmbedder(
        api_key=FAKE_API_KEY,
        model="text-embedding-005",
        base_url="https://proxy.internal",
        http_client=make_mock_client(handler),
    )
    emb.embed_query("q")
    assert seen["url"].startswith("https://proxy.internal/v1beta/models/text-embedding-005:")


# --- error mapping -----------------------------------------------------------


def test_http_error_maps_to_backend_error_no_key_leak() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "rate limited"})

    emb = GeminiEmbedder(api_key=FAKE_API_KEY, http_client=make_mock_client(handler))
    with pytest.raises(EmbeddingBackendError) as exc_info:
        emb.embed_documents(["x"])
    err = exc_info.value
    assert err.context["status_code"] == 429
    assert FAKE_API_KEY not in repr(err)
    assert FAKE_API_KEY not in json.dumps(err.context)


def test_transport_error_maps_to_backend_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom")

    emb = GeminiEmbedder(api_key=FAKE_API_KEY, http_client=make_mock_client(handler))
    with pytest.raises(EmbeddingBackendError) as exc_info:
        emb.embed_documents(["x"])
    assert exc_info.value.context["wrapped"] == "ConnectError"


def test_malformed_response_missing_embeddings_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    emb = GeminiEmbedder(api_key=FAKE_API_KEY, http_client=make_mock_client(handler))
    with pytest.raises(EmbeddingBackendError):
        emb.embed_documents(["x"])


def test_embedding_count_mismatch_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        # Two inputs but only one embedding returned.
        return httpx.Response(200, json=gemini_batch_response(dim=2, n=1))

    emb = GeminiEmbedder(api_key=FAKE_API_KEY, http_client=make_mock_client(handler))
    with pytest.raises(EmbeddingBackendError) as exc_info:
        emb.embed_documents(["a", "b"])
    assert exc_info.value.context["n_embeddings"] == 1


def test_non_json_body_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not json")

    emb = GeminiEmbedder(api_key=FAKE_API_KEY, http_client=make_mock_client(handler))
    with pytest.raises(EmbeddingBackendError):
        emb.embed_documents(["x"])


def test_repr_does_not_leak_key() -> None:
    emb = GeminiEmbedder(
        api_key=FAKE_API_KEY, http_client=make_mock_client(lambda r: httpx.Response(200, json={}))
    )
    assert FAKE_API_KEY not in repr(emb)
