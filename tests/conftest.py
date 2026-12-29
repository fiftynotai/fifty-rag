"""Fixtures shared by the whole suite. Everything runs offline."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pytest

from fifty_rag.embed.fake import FakeEmbedder
from fifty_rag.store import ChromaStore, InMemoryStore, PostgresStore, QdrantStore, VectorStore

POSTGRES_URL = os.environ.get("FIFTY_RAG_TEST_POSTGRES_URL")
QDRANT_URL = os.environ.get("FIFTY_RAG_TEST_QDRANT_URL")


@pytest.fixture(params=["memory", "chroma", "qdrant", "qdrant-server", "postgres"])
def store(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[VectorStore]:
    """Every test using this runs once per store.

    The two that need a server are skipped unless their ``FIFTY_RAG_TEST_*`` variable is set.
    """
    name = f"test_{uuid.uuid4().hex[:12]}"
    if request.param == "memory":
        yield InMemoryStore()
    elif request.param == "chroma":
        # Not Chroma's in-memory client: that one shares its state process-wide.
        yield ChromaStore(tmp_path_factory.mktemp("chroma"))
    elif request.param == "postgres":
        if not POSTGRES_URL:
            pytest.skip("FIFTY_RAG_TEST_POSTGRES_URL is not set")
        postgres = PostgresStore(POSTGRES_URL, table=name)
        yield postgres
        with postgres._pool.connection() as conn:
            conn.execute(f"DROP TABLE IF EXISTS {name}")  # type: ignore[call-overload]
        postgres.close()
    else:
        server = request.param == "qdrant-server"
        if server and not QDRANT_URL:
            pytest.skip("FIFTY_RAG_TEST_QDRANT_URL is not set")
        qdrant = (
            QdrantStore(QDRANT_URL, collection=name)
            if server
            else QdrantStore(path=tmp_path_factory.mktemp("qdrant"), collection=name)
        )
        yield qdrant
        qdrant._client.delete_collection(name)
        qdrant.close()


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record the waits between retries instead of sleeping."""
    waited: list[float] = []
    monkeypatch.setattr("fifty_rag._http.time.sleep", waited.append)
    return waited
