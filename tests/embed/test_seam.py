"""Any backend that satisfies the ``Embedder`` protocol works; ``build_embedder`` picks one."""

from __future__ import annotations

import json
from typing import Any

import httpx
from pydantic import SecretStr

from fifty_rag.chunk.models import Chunk
from fifty_rag.embed import (
    EmbedderConfig,
    FakeEmbedder,
    GeminiEmbedder,
    OpenAICompatibleEmbedder,
    build_embedder,
)
from fifty_rag.embed.models import EmbeddingResult
from fifty_rag.embed.protocol import Embedder
from fifty_rag.indexing import index_chunks
from fifty_rag.store import InMemoryStore
from tests.embed.conftest import (
    FAKE_API_KEY,
    make_mock_client,
    openai_response,
)


def test_openai_backend_flows_through_index_chunks() -> None:
    """The OpenAI-compatible backend indexes identically — config-only cutover."""
    requested_inputs: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requested_inputs.append(body["input"])
        return httpx.Response(200, json=openai_response(dim=4, n=len(body["input"])))

    embedder = OpenAICompatibleEmbedder(
        api_key=FAKE_API_KEY,
        base_url="http://local/v1",
        model="local-embed",
        http_client=make_mock_client(handler),
    )
    store = InMemoryStore()
    chunks = [
        Chunk(text="en a", doc_id="pol", lang="en", pages=(0,), index=0),
        Chunk(text="en b", doc_id="pol", lang="en", pages=(1,), index=1),
    ]
    result = index_chunks(chunks, embedder=embedder, store=store)

    assert result.chunks == 2
    # the backend actually received the chunk texts (no live call, MockTransport)
    assert requested_inputs == [["en a", "en b"]]


class _AdHocBackend:
    """A hand-rolled Embedder with NO Gemini/OpenAI/Fake lineage at all."""

    def embed_documents(self, texts: list[str]) -> EmbeddingResult:
        return EmbeddingResult(vectors=tuple((float(len(t)),) for t in texts), dim=1)

    def embed_query(self, text: str) -> EmbeddingResult:
        return EmbeddingResult(vectors=((float(len(text)),),), dim=1)


def test_adhoc_backend_satisfies_protocol_and_indexes() -> None:
    backend = _AdHocBackend()
    assert isinstance(backend, Embedder)  # structural, no inheritance

    store = InMemoryStore()
    chunks = [Chunk(text="hello", doc_id="s", lang="en", pages=(0,), index=0)]
    result = index_chunks(chunks, embedder=backend, store=store)
    assert result.chunks == 1


def test_all_real_backends_satisfy_protocol() -> None:
    gemini = GeminiEmbedder(
        api_key=FAKE_API_KEY,
        http_client=make_mock_client(lambda r: httpx.Response(200, json={})),
    )
    openai = OpenAICompatibleEmbedder(
        api_key=FAKE_API_KEY,
        base_url="http://x/v1",
        model="m",
        http_client=make_mock_client(lambda r: httpx.Response(200, json={})),
    )
    fake = FakeEmbedder()
    assert isinstance(gemini, Embedder)
    assert isinstance(openai, Embedder)
    assert isinstance(fake, Embedder)


def test_factory_selects_backend_by_config() -> None:
    client = make_mock_client(lambda r: httpx.Response(200, json={}))
    gemini_cfg = EmbedderConfig(api_key=SecretStr(FAKE_API_KEY), backend="gemini")
    openai_cfg = EmbedderConfig(
        api_key=SecretStr(FAKE_API_KEY),
        backend="openai",
        base_url="http://local/v1",
        model="local",
    )
    assert isinstance(build_embedder(gemini_cfg, http_client=client), GeminiEmbedder)
    assert isinstance(build_embedder(openai_cfg, http_client=client), OpenAICompatibleEmbedder)


def test_factory_passes_query_instruction_to_openai() -> None:
    """The factory wires EmbedderConfig.query_instruction through to the openai backend."""
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=openai_response(dim=2, n=1))

    cfg = EmbedderConfig(
        api_key=SecretStr(FAKE_API_KEY),
        backend="openai",
        base_url="http://local/v1",
        model="local",
        query_instruction="Instruct: T\nQuery:",
    )
    embedder = build_embedder(cfg, http_client=make_mock_client(handler))
    embedder.embed_query("q")
    assert seen["body"]["input"] == ["Instruct: T\nQuery:q"]


def test_factory_openai_requires_base_url() -> None:
    cfg = EmbedderConfig(api_key=SecretStr(FAKE_API_KEY), backend="openai")
    try:
        build_embedder(cfg)
    except ValueError as exc:
        assert "base_url" in str(exc)
    else:  # pragma: no cover - must raise
        raise AssertionError("expected ValueError for openai backend without base_url")


def test_factory_built_backend_does_not_leak_key() -> None:
    cfg = EmbedderConfig(api_key=SecretStr(FAKE_API_KEY), backend="gemini")
    backend = build_embedder(cfg)
    assert FAKE_API_KEY not in repr(backend)
