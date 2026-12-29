"""RerankClient protocol conformance — both impls satisfy the structural contract."""

from __future__ import annotations

import httpx

from fifty_rag.rerank.fake import FakeReranker
from fifty_rag.rerank.openai_compat import OpenAICompatibleReranker
from fifty_rag.rerank.protocol import RerankClient
from tests.rerank.conftest import FAKE_API_KEY, chat_completion_response, make_mock_client


def test_fake_satisfies_rerank_client_protocol() -> None:
    assert isinstance(FakeReranker(), RerankClient)


def test_openai_compatible_satisfies_rerank_client_protocol() -> None:
    reranker = OpenAICompatibleReranker(
        api_key=FAKE_API_KEY,
        base_url="https://openrouter.ai/api/v1",
        model="some-model",
        http_client=make_mock_client(
            lambda r: httpx.Response(200, json=chat_completion_response("[0]"))
        ),
    )
    assert isinstance(reranker, RerankClient)
