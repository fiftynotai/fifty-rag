"""Helpers for the rerank tests: a mock HTTP client and a chat response body."""

from __future__ import annotations

from collections.abc import Callable

import httpx

# A constant fake secret used across the no-leak assertions; deliberately
# distinctive so a substring search for it in repr/logs/context is unambiguous.
FAKE_API_KEY = "sk-test-RERANK-SECRET-do-not-leak-0123456789"


def make_mock_client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    """Build an :class:`httpx.Client` wired to a ``MockTransport`` over ``handler``.

    The returned client makes no network calls — every request is answered by
    ``handler``. This is the in-box (zero new dependency) seam for the backend
    shape tests.
    """
    return httpx.Client(transport=httpx.MockTransport(handler))


def chat_completion_response(content: str) -> dict[str, object]:
    """Build a well-formed OpenAI ``/chat/completions`` response carrying ``content``.

    Args:
        content: The assistant message content (the reranker expects a JSON index
            array, possibly fenced/prose-wrapped).

    Returns:
        A minimal but well-formed chat-completions response body.
    """
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "test-rerank-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }
