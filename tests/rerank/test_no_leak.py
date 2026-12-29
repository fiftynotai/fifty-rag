"""The API key never appears in repr, logs or error context."""

from __future__ import annotations

import json

import httpx
import pytest

from fifty_rag.errors import RerankError
from fifty_rag.rerank.openai_compat import OpenAICompatibleReranker
from tests.rerank.conftest import FAKE_API_KEY, chat_completion_response, make_mock_client

BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "test/rerank-model"
_PASSAGES = ["first", "second"]


def _make(handler: object) -> OpenAICompatibleReranker:
    return OpenAICompatibleReranker(
        api_key=FAKE_API_KEY,
        base_url=BASE_URL,
        model=MODEL,
        http_client=make_mock_client(handler),  # type: ignore[arg-type]
    )


def test_repr_does_not_leak_key() -> None:
    reranker = _make(lambda r: httpx.Response(200, json=chat_completion_response("[0, 1]")))
    assert FAKE_API_KEY not in repr(reranker)


def test_success_path_no_key_in_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("DEBUG")
    reranker = _make(lambda r: httpx.Response(200, json=chat_completion_response("[0, 1]")))
    reranker.rerank("q", _PASSAGES, top_n=2)
    assert FAKE_API_KEY not in caplog.text


def test_failure_path_no_key_in_logs_or_error(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("DEBUG")
    reranker = _make(lambda r: httpx.Response(500, text="boom"))
    with pytest.raises(RerankError) as exc_info:
        reranker.rerank("q", _PASSAGES, top_n=2)
    assert caplog.text
    assert FAKE_API_KEY not in caplog.text
    assert FAKE_API_KEY not in repr(exc_info.value)
    assert FAKE_API_KEY not in json.dumps(exc_info.value.context, default=str)
