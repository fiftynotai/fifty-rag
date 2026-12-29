"""The API key never appears in repr, logs or error context."""

from __future__ import annotations

import json

import httpx
import pytest

from fifty_rag.embed.gemini import GeminiEmbedder
from fifty_rag.embed.openai_compat import OpenAICompatibleEmbedder
from fifty_rag.errors import EmbeddingBackendError
from tests.embed.conftest import (
    FAKE_API_KEY,
    gemini_batch_response,
    make_mock_client,
    openai_response,
)


def test_gemini_success_path_no_key_in_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("DEBUG")
    emb = GeminiEmbedder(
        api_key=FAKE_API_KEY,
        http_client=make_mock_client(
            lambda r: httpx.Response(200, json=gemini_batch_response(dim=2, n=1))
        ),
    )
    emb.embed_documents(["doc"])
    assert FAKE_API_KEY not in caplog.text


def test_gemini_failure_path_no_key_in_logs_or_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("DEBUG")
    emb = GeminiEmbedder(
        api_key=FAKE_API_KEY,
        http_client=make_mock_client(lambda r: httpx.Response(503, text="down")),
    )
    with pytest.raises(EmbeddingBackendError) as exc_info:
        emb.embed_documents(["doc"])
    assert caplog.text
    assert FAKE_API_KEY not in caplog.text
    assert FAKE_API_KEY not in repr(exc_info.value)
    assert FAKE_API_KEY not in json.dumps(exc_info.value.context, default=str)


def test_openai_success_path_no_key_in_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("DEBUG")
    emb = OpenAICompatibleEmbedder(
        api_key=FAKE_API_KEY,
        base_url="http://local/v1",
        model="m",
        http_client=make_mock_client(lambda r: httpx.Response(200, json=openai_response(2, 1))),
    )
    emb.embed_documents(["doc"])
    assert FAKE_API_KEY not in caplog.text


def test_openai_failure_path_no_key_in_logs_or_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("DEBUG")
    emb = OpenAICompatibleEmbedder(
        api_key=FAKE_API_KEY,
        base_url="http://local/v1",
        model="m",
        http_client=make_mock_client(lambda r: httpx.Response(500, text="boom")),
    )
    with pytest.raises(EmbeddingBackendError) as exc_info:
        emb.embed_documents(["doc"])
    assert caplog.text
    assert FAKE_API_KEY not in caplog.text
    assert FAKE_API_KEY not in repr(exc_info.value)
    assert FAKE_API_KEY not in json.dumps(exc_info.value.context, default=str)
