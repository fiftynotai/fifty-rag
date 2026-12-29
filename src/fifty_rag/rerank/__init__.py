"""Optional reranking of search results by a chat model."""

from __future__ import annotations

import httpx

from fifty_rag.rerank.fake import FakeReranker
from fifty_rag.rerank.models import RerankBackend, RerankerConfig
from fifty_rag.rerank.openai_compat import OpenAICompatibleReranker
from fifty_rag.rerank.prompt import DEFAULT_RERANK_SYSTEM_PROMPT, build_user_message
from fifty_rag.rerank.protocol import RerankClient


def build_reranker(
    config: RerankerConfig, *, http_client: httpx.Client | None = None
) -> RerankClient:
    """Build the reranker that ``config`` describes.

    Args:
        config: Key, model and endpoint.
        http_client: Your own ``httpx.Client``, e.g. for proxies, retries or tests.

    Raises:
        ValueError: If ``base_url`` or ``model`` is not set.
    """
    if config.base_url is None:
        raise ValueError("The rerank backend requires base_url to be set.")
    if not config.model:
        raise ValueError("RerankerConfig.model must be a non-empty model id.")
    key = config.api_key.get_secret_value()
    system_prompt = (
        config.prompt_override if config.prompt_override else DEFAULT_RERANK_SYSTEM_PROMPT
    )
    return OpenAICompatibleReranker(
        api_key=key,
        base_url=config.base_url,
        model=config.model,
        timeout=config.timeout,
        http_client=http_client,
        system_prompt=system_prompt,
    )


__all__ = [
    "DEFAULT_RERANK_SYSTEM_PROMPT",
    "FakeReranker",
    "OpenAICompatibleReranker",
    "RerankBackend",
    "RerankClient",
    "RerankerConfig",
    "build_reranker",
    "build_user_message",
]
