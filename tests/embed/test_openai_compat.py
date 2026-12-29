"""OpenAICompatibleEmbedder shape tests — /embeddings request + response parsing.

Mirrors the Gemini tests against the OpenAI ``/v1/embeddings`` wire shape, all via
``httpx.MockTransport``. Asserts the URL, payload, Bearer auth, index-aware
parsing, and error mapping — never a live call, never a key leak.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from fifty_rag.embed.openai_compat import OpenAICompatibleEmbedder
from fifty_rag.embed.protocol import Embedder
from fifty_rag.errors import EmbeddingBackendError
from tests.embed.conftest import FAKE_API_KEY, make_mock_client, openai_response

BASE_URL = "http://localhost:8000/v1"
MODEL = "bge-m3-local"


def _make(handler: Any) -> OpenAICompatibleEmbedder:
    return OpenAICompatibleEmbedder(
        api_key=FAKE_API_KEY, base_url=BASE_URL, model=MODEL, http_client=make_mock_client(handler)
    )


def _make_with_instruction(handler: Any, instruction: str) -> OpenAICompatibleEmbedder:
    return OpenAICompatibleEmbedder(
        api_key=FAKE_API_KEY,
        base_url=BASE_URL,
        model=MODEL,
        query_instruction=instruction,
        http_client=make_mock_client(handler),
    )


def test_satisfies_embedder_protocol() -> None:
    emb = _make(lambda r: httpx.Response(200, json=openai_response(2, 1)))
    assert isinstance(emb, Embedder)


def test_embed_documents_builds_request_and_parses() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["method"] = request.method
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        n = len(seen["body"]["input"])
        return httpx.Response(200, json=openai_response(dim=3, n=n))

    emb = _make(handler)
    result = emb.embed_documents(["one", "two", "three"])

    assert seen["method"] == "POST"
    assert seen["url"] == f"{BASE_URL}/embeddings"
    assert seen["body"]["model"] == MODEL
    assert seen["body"]["input"] == ["one", "two", "three"]
    assert result.dim == 3
    assert len(result.vectors) == 3


def test_bearer_auth_header() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json=openai_response(2, 1))

    emb = _make(handler)
    emb.embed_documents(["x"])
    assert seen["auth"] == f"Bearer {FAKE_API_KEY}"


def test_embed_query_uses_same_endpoint() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=openai_response(2, 1))

    emb = _make(handler)
    result = emb.embed_query("a query")
    assert seen["url"] == f"{BASE_URL}/embeddings"
    assert seen["body"]["input"] == ["a query"]
    assert len(result.vectors) == 1


def test_embed_query_applies_instruction_prefix() -> None:
    """A configured query_instruction is prepended to the query text (queries only)."""
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=openai_response(2, 1))

    emb = _make_with_instruction(handler, "Instruct: T\nQuery:")
    emb.embed_query("a query")
    assert seen["body"]["input"] == ["Instruct: T\nQuery:a query"]


def test_embed_documents_ignores_instruction_prefix() -> None:
    """Documents are never prefixed, even when a query_instruction is configured."""
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=openai_response(dim=2, n=len(seen["body"]["input"])))

    emb = _make_with_instruction(handler, "Instruct: T\nQuery:")
    emb.embed_documents(["doc one", "doc two"])
    assert seen["body"]["input"] == ["doc one", "doc two"]


def test_empty_documents_makes_no_call() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not run
        raise AssertionError("no HTTP call for empty input")

    emb = _make(handler)
    result = emb.embed_documents([])
    assert result.vectors == ()
    # Documented empty-batch contract: no call, no vectors, and dim is a
    # non-meaningful placeholder (1) the caller must not rely on.
    assert result.dim == 1


def test_out_of_order_data_reordered_by_index() -> None:
    """OpenAI does not guarantee response order; the parser honors the index field."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"embedding": [9.0, 9.0], "index": 1},
                    {"embedding": [1.0, 1.0], "index": 0},
                ]
            },
        )

    emb = _make(handler)
    result = emb.embed_documents(["first", "second"])
    # index 0 -> [1,1], index 1 -> [9,9], regardless of arrival order
    assert result.vectors[0] == (1.0, 1.0)
    assert result.vectors[1] == (9.0, 9.0)


def test_data_without_index_falls_back_to_order() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=openai_response(dim=2, n=2, with_index=False))

    emb = _make(handler)
    result = emb.embed_documents(["a", "b"])
    assert len(result.vectors) == 2


# --- error mapping -----------------------------------------------------------


def test_http_error_maps_to_backend_error() -> None:
    emb = _make(lambda r: httpx.Response(500, json={"error": "down"}))
    with pytest.raises(EmbeddingBackendError) as exc_info:
        emb.embed_documents(["x"])
    assert exc_info.value.context["status_code"] == 500


def test_transport_error_maps_to_backend_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    emb = _make(handler)
    with pytest.raises(EmbeddingBackendError) as exc_info:
        emb.embed_documents(["x"])
    assert exc_info.value.context["wrapped"] == "ReadTimeout"


def test_count_mismatch_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=openai_response(dim=2, n=1))

    emb = _make(handler)
    with pytest.raises(EmbeddingBackendError):
        emb.embed_documents(["a", "b"])


def test_missing_data_raises() -> None:
    emb = _make(lambda r: httpx.Response(200, json={"object": "list"}))
    with pytest.raises(EmbeddingBackendError):
        emb.embed_documents(["x"])


def test_error_context_no_key_leak() -> None:
    emb = _make(lambda r: httpx.Response(401, json={"error": "unauthorized"}))
    with pytest.raises(EmbeddingBackendError) as exc_info:
        emb.embed_documents(["x"])
    err = exc_info.value
    assert FAKE_API_KEY not in repr(err)
    assert FAKE_API_KEY not in json.dumps(err.context)


def test_repr_does_not_leak_key() -> None:
    emb = _make(lambda r: httpx.Response(200, json=openai_response(2, 1)))
    assert FAKE_API_KEY not in repr(emb)
