"""Optional reranking of search results, by a rerank model or a chat model."""

from __future__ import annotations

from fifty_rag.rerank.api import ApiReranker
from fifty_rag.rerank.chat import ChatReranker
from fifty_rag.rerank.fake import FakeReranker
from fifty_rag.rerank.prompt import DEFAULT_RERANK_SYSTEM_PROMPT, build_user_message
from fifty_rag.rerank.protocol import RerankClient

__all__ = [
    "DEFAULT_RERANK_SYSTEM_PROMPT",
    "ApiReranker",
    "ChatReranker",
    "FakeReranker",
    "RerankClient",
    "build_user_message",
]
