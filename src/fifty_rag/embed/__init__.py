"""Embedding models: the interface, two HTTP backends and an offline fake."""

from __future__ import annotations

import httpx

from fifty_rag.embed.fake import FakeEmbedder
from fifty_rag.embed.gemini import GeminiEmbedder
from fifty_rag.embed.models import (
    QWEN3_QUERY_INSTRUCTION,
    Backend,
    EmbedderConfig,
    EmbeddingResult,
)
from fifty_rag.embed.openai_compat import OpenAICompatibleEmbedder
from fifty_rag.embed.protocol import Embedder, TaskType


def build_embedder(config: EmbedderConfig, *, http_client: httpx.Client | None = None) -> Embedder:
    """Build the embedder that ``config`` describes.

    Args:
        config: Backend, key, model and endpoint.
        http_client: Your own ``httpx.Client``, e.g. for proxies, retries or tests.

    Raises:
        ValueError: If the ``openai`` backend is chosen without a ``base_url``.
    """
    key = config.api_key.get_secret_value()
    if config.backend == "gemini":
        return GeminiEmbedder(
            api_key=key,
            model=config.model,
            base_url=config.base_url,
            timeout=config.timeout,
            http_client=http_client,
        )
    if config.base_url is None:
        raise ValueError("The 'openai' backend requires base_url to be set.")
    return OpenAICompatibleEmbedder(
        api_key=key,
        base_url=config.base_url,
        model=config.model,
        query_instruction=config.query_instruction,
        timeout=config.timeout,
        http_client=http_client,
    )


__all__ = [
    "QWEN3_QUERY_INSTRUCTION",
    "Backend",
    "Embedder",
    "EmbedderConfig",
    "EmbeddingResult",
    "FakeEmbedder",
    "GeminiEmbedder",
    "OpenAICompatibleEmbedder",
    "TaskType",
    "build_embedder",
]
