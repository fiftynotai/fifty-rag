"""Embedding models: the interface, a client for model APIs and an offline fake."""

from __future__ import annotations

from fifty_rag.embed.api import ApiEmbedder
from fifty_rag.embed.fake import FakeEmbedder
from fifty_rag.embed.models import EmbeddingResult
from fifty_rag.embed.protocol import Embedder

__all__ = ["ApiEmbedder", "Embedder", "EmbeddingResult", "FakeEmbedder"]
