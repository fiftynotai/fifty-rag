"""``OpenAICompatibleReranker``: request shape, parsing and errors."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from fifty_rag.errors import RerankError
from fifty_rag.rerank.openai_compat import OpenAICompatibleReranker
from fifty_rag.rerank.prompt import DEFAULT_RERANK_SYSTEM_PROMPT
from tests.rerank.conftest import FAKE_API_KEY, chat_completion_response, make_mock_client

BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "test/rerank-model"

_PASSAGES = ["first passage", "second passage", "third passage"]


def _make(handler: Any, *, system_prompt: str | None = None) -> OpenAICompatibleReranker:
    kwargs: dict[str, Any] = {
        "api_key": FAKE_API_KEY,
        "base_url": BASE_URL,
        "model": MODEL,
        "http_client": make_mock_client(handler),
    }
    if system_prompt is not None:
        kwargs["system_prompt"] = system_prompt
    return OpenAICompatibleReranker(**kwargs)


# --- request shape ---


def test_request_targets_chat_completions_with_model_and_messages() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["method"] = request.method
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=chat_completion_response("[0, 1, 2]"))

    reranker = _make(handler)
    reranker.rerank("a guide question", _PASSAGES, top_n=3)

    assert seen["method"] == "POST"
    assert seen["url"] == f"{BASE_URL}/chat/completions"
    body = seen["body"]
    assert body["model"] == MODEL
    # The messages carry a system instruction + a user turn with the passages.
    roles = [m["role"] for m in body["messages"]]
    assert roles == ["system", "user"]
    assert body["messages"][0]["content"] == DEFAULT_RERANK_SYSTEM_PROMPT
    user_content = body["messages"][1]["content"]
    assert "a guide question" in user_content
    for i, passage in enumerate(_PASSAGES):
        assert f"[{i}] {passage}" in user_content


def test_bearer_auth_header() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json=chat_completion_response("[0]"))

    _make(handler).rerank("q", ["only"], top_n=1)
    assert seen["auth"] == f"Bearer {FAKE_API_KEY}"


def test_prompt_override_is_used_as_system_message() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=chat_completion_response("[0]"))

    _make(handler, system_prompt="CUSTOM RANKER PROMPT").rerank("q", ["only"], top_n=1)
    assert seen["body"]["messages"][0]["content"] == "CUSTOM RANKER PROMPT"


def test_empty_passages_makes_no_call() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not run
        raise AssertionError("no HTTP call for empty passages")

    assert _make(handler).rerank("q", [], top_n=5) == ()


# --- happy parse -------------------------------------------------------------


def test_happy_path_returns_reordered_indices() -> None:
    reranker = _make(lambda r: httpx.Response(200, json=chat_completion_response("[2, 0, 1]")))
    order = reranker.rerank("q", _PASSAGES, top_n=3)
    assert order == (2, 0, 1)


def test_result_is_capped_at_top_n() -> None:
    reranker = _make(lambda r: httpx.Response(200, json=chat_completion_response("[2, 0, 1]")))
    order = reranker.rerank("q", _PASSAGES, top_n=2)
    assert order == (2, 0)


# --- parse robustness --------------------------------------------------------


def test_parse_handles_code_fenced_json() -> None:
    content = "```json\n[1, 0, 2]\n```"
    reranker = _make(lambda r: httpx.Response(200, json=chat_completion_response(content)))
    assert reranker.rerank("q", _PASSAGES, top_n=3) == (1, 0, 2)


def test_parse_handles_prose_around_json() -> None:
    content = "Sure! The best-first order is [2, 1, 0] based on relevance."
    reranker = _make(lambda r: httpx.Response(200, json=chat_completion_response(content)))
    assert reranker.rerank("q", _PASSAGES, top_n=3) == (2, 1, 0)


def test_parse_handles_string_indices() -> None:
    content = '["2", "0", "1"]'
    reranker = _make(lambda r: httpx.Response(200, json=chat_completion_response(content)))
    assert reranker.rerank("q", _PASSAGES, top_n=3) == (2, 0, 1)


def test_parse_dedupes_indices() -> None:
    content = "[1, 1, 0, 0, 2]"
    reranker = _make(lambda r: httpx.Response(200, json=chat_completion_response(content)))
    assert reranker.rerank("q", _PASSAGES, top_n=3) == (1, 0, 2)


def test_parse_drops_out_of_range_indices() -> None:
    content = "[5, 1, 99, 0]"  # 5 and 99 are out of range for 3 passages
    reranker = _make(lambda r: httpx.Response(200, json=chat_completion_response(content)))
    assert reranker.rerank("q", _PASSAGES, top_n=3) == (1, 0)


def test_parse_short_list_returns_only_listed_indices() -> None:
    """Fewer indices than passages: the remaining ones are simply dropped here.

    (The retriever's trim-to-k still applies; this asserts the backend returns
    exactly and only the indices the model ranked, in order.)
    """
    content = "[2]"
    reranker = _make(lambda r: httpx.Response(200, json=chat_completion_response(content)))
    assert reranker.rerank("q", _PASSAGES, top_n=3) == (2,)


def test_parse_ignores_stray_booleans() -> None:
    """A bool is an int subclass — it must not be treated as index 0/1."""
    content = "[true, 2, 0, 1]"
    reranker = _make(lambda r: httpx.Response(200, json=chat_completion_response(content)))
    assert reranker.rerank("q", _PASSAGES, top_n=3) == (2, 0, 1)


def test_garbage_content_raises_rerank_error() -> None:
    reranker = _make(lambda r: httpx.Response(200, json=chat_completion_response("no array here")))
    with pytest.raises(RerankError):
        reranker.rerank("q", _PASSAGES, top_n=3)


def test_only_out_of_range_indices_raises() -> None:
    content = "[9, 10, 11]"  # none valid for 3 passages
    reranker = _make(lambda r: httpx.Response(200, json=chat_completion_response(content)))
    with pytest.raises(RerankError):
        reranker.rerank("q", _PASSAGES, top_n=3)


# --- error mapping (never leak httpx) ----------------------------------------


def test_http_error_maps_to_rerank_error() -> None:
    reranker = _make(lambda r: httpx.Response(500, json={"error": "down"}))
    with pytest.raises(RerankError) as exc_info:
        reranker.rerank("q", _PASSAGES, top_n=3)
    assert exc_info.value.context["status_code"] == 500


def test_transport_error_maps_to_rerank_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    with pytest.raises(RerankError) as exc_info:
        _make(handler).rerank("q", _PASSAGES, top_n=3)
    assert exc_info.value.context["wrapped"] == "ReadTimeout"


def test_non_json_body_maps_to_rerank_error() -> None:
    reranker = _make(lambda r: httpx.Response(200, text="not json at all"))
    with pytest.raises(RerankError):
        reranker.rerank("q", _PASSAGES, top_n=3)


def test_missing_choices_maps_to_rerank_error() -> None:
    reranker = _make(lambda r: httpx.Response(200, json={"object": "chat.completion"}))
    with pytest.raises(RerankError):
        reranker.rerank("q", _PASSAGES, top_n=3)


def test_empty_content_maps_to_rerank_error() -> None:
    reranker = _make(lambda r: httpx.Response(200, json=chat_completion_response("   ")))
    with pytest.raises(RerankError):
        reranker.rerank("q", _PASSAGES, top_n=3)
