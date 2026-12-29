"""Fixtures shared by the whole suite. Everything runs offline."""

from __future__ import annotations

from pathlib import Path

import pytest

from fifty_rag.embed.fake import FakeEmbedder
from fifty_rag.store import ChromaStore, InMemoryStore, VectorStore


@pytest.fixture(params=["memory", "chroma"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> VectorStore:
    """Every test using this runs once per built-in store.

    Chroma gets its own folder per test: its in-memory client shares state process-wide.
    """
    if request.param == "memory":
        return InMemoryStore()
    return ChromaStore(tmp_path / "chroma")


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()
