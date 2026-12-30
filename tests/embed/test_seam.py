"""Any class that satisfies the ``Embedder`` protocol can index."""

from __future__ import annotations

import json

import httpx

from fifty_rag.chunk.models import Chunk
from fifty_rag.embed import (
    ApiEmbedder,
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


def test_api_embedder_flows_through_index_chunks() -> None:
    """Chunk texts reach the provider as they are."""
    requested_inputs: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requested_inputs.append(body["input"])
        return httpx.Response(200, json=openai_response(dim=4, n=len(body["input"])))

    embedder = ApiEmbedder(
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
    """A hand-rolled Embedder without a base class."""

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
