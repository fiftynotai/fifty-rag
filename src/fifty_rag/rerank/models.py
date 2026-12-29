"""Configuration for :func:`~fifty_rag.rerank.build_reranker`."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr

RerankBackend = Literal["openai"]
"""Which reranker :func:`~fifty_rag.rerank.build_reranker` builds."""


class RerankerConfig(BaseModel):
    """Settings for :func:`~fifty_rag.rerank.build_reranker`.

    ``base_url`` and ``model`` have no default and must be set. How many passages are
    reranked is set on the retriever or pipeline (``rerank_top_n``).
    """

    model_config = ConfigDict(extra="forbid")

    backend: RerankBackend = Field(default="openai", description="Which rerank backend to build.")
    api_key: SecretStr = Field(description="Provider API key (redacted in repr/logs).")
    base_url: str | None = Field(
        default=None,
        description="OpenAI-compatible base URL; the backend appends /chat/completions. Required.",
    )
    model: str = Field(default="", description="Chat model id. Required.")
    timeout: float = Field(default=60.0, gt=0, description="Per-request HTTP timeout (seconds).")
    prompt_override: str | None = Field(
        default=None,
        description="Optional replacement for the built-in rerank system prompt; None = default.",
    )


__all__ = ["RerankBackend", "RerankerConfig"]
